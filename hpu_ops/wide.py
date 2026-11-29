"""Checks for the 8-byte dtypes at the copy to the card, eager mode (Gaudi2, bridge 1.21.4; README, "float64").

Both bridge defects can give wrong values without an error. The first host-to-card copy warns
(``repro/float64_storage_offset_eager.py``, ``repro/probe_offset8.py``, ``repro/probe_f64_int64.py``).

- float64. The card holds float32 values in an 8-byte-per-element allocation. Some eager kernels read or write a
  contiguous float64 view at twice its storage offset. On the bare bridge, ``h[1:] + 0`` on ``[1, ..., 6]`` gives
  ``[3, 4, 5, 6, 0]``, and a copy into ``h[1:4]`` writes positions 2 to 4. Noncontiguous views and copies to CPU
  read the selected values correctly. The eager copy hook scatters independent same-device float64 sources into
  offset destinations. This places slice, select, and as_strided gradients in the parent tensor.
- int64. Eager kernels compute in 32 bits: arithmetic, ``sum`` / ``cumsum`` / ``max``, ``sort``, ``where``,
  ``index_select``, shifts, ``>`` read the low 32 bits of each value (``(2**40 + 1) + 1`` gives 2). Copies, ``clone``,
  views, ``cat``, ``==`` and ``.float()`` keep all 64 bits. Lazy mode raises at the copy instead ("Error when
  trying to cast Long to Int"). In both modes a result past the int32 range from in-range inputs wraps or saturates
  (``2**31 - 1 + 1`` gives ``2**31 - 1``, ``2**20 * 2**20`` gives 0) and float32 to int64 saturates at the int32
  bounds: no copy-time check can see that. Here a CPU int64 tensor copied into an int64 card tensor is scanned on
  the host (one ``aminmax``) until the first out-of-range one is found; ``HPU_OPS_INT64_CHECK=raise`` raises instead
  of warning, ``=0`` skips the scan.

Registered at the ``HPU`` key of ``copy_``, where eager Habana has no kernel (``copy_`` resolves to ATen's
composite there, which the kernel calls); lazy mode registers its own ``copy_``, so nothing is installed there.
"""
import os
import threading
import warnings

import torch
from torch._C import DispatchKey

from ._dispatch import register_kernels

aten = torch.ops.aten
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1
_WARNED = set()
_SCAN = threading.local()  # per thread: another thread's scan is not this thread's own nested copy

FLOAT64_WARNING = (
    "A float64 tensor was copied to the HPU. On Gaudi2 (bridge 1.21.4) it holds float32 values, and some eager kernels "
    "access a contiguous float64 view with a storage offset (x[1:], x[i], narrow, split, unbind) at "
    "twice the offset, which can give wrong values and gradients. Keep float64 work on the CPU, or use float32 "
    "(lazy mode reads such views right). See hpu-ops' README, \"float64\".")
INT64_WARNING = (
    "An int64 tensor with values in [{lo}, {hi}], outside the int32 range, was copied to the HPU. Gaudi2 (bridge "
    "1.21.4) computes int64 in 32 bits: in eager mode arithmetic, reductions, comparisons other than ==, sort and "
    "indexing read the low 32 bits of each value (copies, views, cat, == and .float() keep all 64). Lazy mode "
    "raises on such values. In both modes results past the int32 range wrap or saturate. Set "
    "HPU_OPS_INT64_CHECK=raise to raise here, HPU_OPS_INT64_CHECK=0 to skip this check. See hpu-ops' README, "
    "\"float64\".")


def _warn_once(key, message):
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(message, stacklevel=3)


def _report(lo, hi, setting):
    if lo < INT32_MIN or hi > INT32_MAX:
        message = INT64_WARNING.format(lo=lo, hi=hi)
        if setting == "raise":
            raise RuntimeError(message)
        _warn_once("int64", message)


def check_int64_source(src):
    """Warn once (or raise, ``HPU_OPS_INT64_CHECK=raise``) when ``src``, a CPU int64 tensor (or a Python int) about to
    be copied to the card, holds a value outside the int32 range. After the first warning no tensor is scanned."""
    setting = os.environ.get("HPU_OPS_INT64_CHECK", "warn")
    if setting == "0" or (setting != "raise" and "int64" in _WARNED):
        return
    if isinstance(src, int):  # copy_(<Python int>): ATen wraps it as a number
        _report(src, src, setting)
        return
    if src.numel() == 0 or getattr(_SCAN, "active", False):  # the scan's own copies are not checked
        return
    _SCAN.active = True
    try:
        if src.is_floating_point():  # cast to int64 on the way: truncated toward zero; NaN / inf are not checked
            values = src[torch.isfinite(src)]
            if values.numel() == 0:
                return
            lo, hi = (int(v) for v in torch.aminmax(values.double().trunc()))
        else:
            lo, hi = (int(v) for v in torch.aminmax(src))
    finally:
        _SCAN.active = False
    _report(lo, hi, setting)


def _plain(t):
    from torch._subclasses.fake_tensor import is_fake

    return not is_fake(t) and not torch._is_functional_tensor(t) and t.layout == torch.strided


def copy_checks(self, src, device_type):
    """The checks of a ``self.copy_(src)`` whose ``self`` is on ``device_type``."""
    if self.numel() == 0:  # nothing reaches the card (an empty broadcast)
        return
    if self.dtype == torch.int64 and (
            (isinstance(src, int) and not isinstance(src, bool))
            or (isinstance(src, torch.Tensor) and (src.dtype == torch.int64 or src.is_floating_point())
                and src.device.type == "cpu" and _plain(src))):
        check_int64_source(src)
    if self.dtype == torch.float64:
        _warn_once("float64", FLOAT64_WARNING)


def readable_offset_view(t):
    """Read a contiguous float64 view through a strided copy bounded by twice its size."""
    if t is None or not t.is_contiguous() or t.storage_offset() == 0 or t.numel() == 0:
        return t
    # Flatten first so an eight-dimensional tensor never requires a ninth device dimension.
    return t.view(1, -1).expand(2, -1).contiguous()[0].view_as(t)


def _copy_offset_view(dst, src):
    """Write a contiguous float64 slice through its offset-free parent without touching neighboring values."""
    offset = dst.storage_offset()
    values = src.expand_as(dst).reshape(-1)
    second = torch.ones(1, device=dst.device, dtype=torch.long)
    start = 0
    while start < dst.numel():
        # The first row begins at storage index zero. The disjoint second row is the requested
        # write, even when the view starts far into its allocation. Each pass can double in size.
        width = min(dst.numel() - start, offset + start)
        rows = dst.as_strided((2, width), (offset + start, 1), 0)
        part = readable_offset_view(values.narrow(0, start, width)).unsqueeze(0)
        rows.index_copy_(0, second, part)
        start += width
    return dst


def _copy_to_host_view(dst, src, non_blocking):
    native = torch.ops.aten.copy_.default._op_dk
    key = DispatchKey.CompositeExplicitAutograd
    if dst.storage_offset() == 0:
        # A dense permutation can receive one DMA in its physical order.
        order = sorted(range(dst.ndim), key=dst.stride().__getitem__, reverse=True)
        target = dst.permute(order)
        if target.is_contiguous():
            native(key, target, src.expand_as(dst).permute(order), non_blocking)
            return dst
    # The bridge writes a flat span and can reset the destination offset.
    # Complete the D2H before the CPU scatter reads the packed values.
    packed = src.to(device="cpu", memory_format=torch.contiguous_format)
    return native(key, dst, packed, False)


def install_copy_checks(device_type):
    """The int64 and float64 checks at ``copy_`` to ``device_type`` where the device has no ``copy_`` kernel of its
    own (Habana's eager mode). Returns an undo. A Python kernel cannot take named tensors (torch raises "Named tensors
    are currently unsupported in TorchScript" before the kernel runs), so a named tensor copied to the card fails
    while the checks are installed: ``HPU_OPS_COPY_CHECKS=0`` before ``enable()`` leaves ``copy_`` alone."""
    op = aten.copy_.default
    if os.environ.get("HPU_OPS_COPY_CHECKS", "1") == "0":
        return lambda: None

    def kernel(self, src, non_blocking=False):
        if (self.device.type == "cpu" and isinstance(src, torch.Tensor)
                and src.device.type == device_type and src.device != self.device
                and _plain(self) and _plain(src)
                and (self.shape != src.shape or not self.is_contiguous() or self.storage_offset() != 0)):
            return _copy_to_host_view(self, src, non_blocking)
        if self.device.type == device_type and (self.dtype is torch.int64 or self.dtype is torch.float64):
            copy_checks(self, src, device_type)
            if (self.dtype == torch.float64 and isinstance(src, torch.Tensor) and src.dtype == self.dtype
                    and src.device == self.device and _plain(self) and _plain(src)
                    and self.is_contiguous() and self.storage_offset() != 0 and self.numel() != 0
                    and not torch._C._overlaps(self, src)):
                return _copy_offset_view(self, src)
        return op._op_dk(DispatchKey.CompositeExplicitAutograd, self, src, non_blocking)

    return register_kernels(device_type, [(op, "{}", kernel)])
