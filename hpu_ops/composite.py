"""HPU composites for ops whose Gaudi kernel fails under ``torch.compile`` (``glu``), is missing (``renorm``,
``Tensor.unfold`` in lazy mode, ``unfold_backward``), is wrong (``embedding_dense_backward`` of a 0-d index, ``roll`` of
a strided input by a multiple of the size), rejects an inferred argument (``one_hot`` with ``num_classes=-1``) or
fails its graph compile for a kernel wider than the input (``max_pool1d``, ceil_mode).

Each is registered at ``AutogradHPU``, so eager calls and traced graphs both use it and autograd differentiates the
composite; ``renorm`` and ``one_hot`` are also registered at ``HPU`` for calls below autograd (inference mode),
and ``glu`` is as well in lazy mode. ``unfold`` and
``unfold_backward`` are registered at ``HPU`` only, below torch's own autograd kernels, which keep their formulas. Cases a composite does
not take (odd ``glu`` halves, invalid ``renorm`` arguments) go to the op's own kernel, which raises its usual error;
so do embedding gradients of indices with dimensions, which Gaudi gets right. The composites run with autocast off and
return the input dtype, as the native ops do.
"""
import math
import threading

import torch
import torch.nn.functional as F
from torch._C import DispatchKey

from . import _strict
from ._dispatch import (REDUCED, chain, count, override_kernels, register_kernels, replace_py_kernels,
                        static, tracing)

aten = torch.ops.aten
# the most elements of any tensor unfold_backward's rewrite makes or takes on the card: a pad of 1.1e9 x 2 elements
# stopped Gaudi2 ("Synapse detected a device critical error", 3 of 3 runs; 1.0e9 x 2 was right); larger calls run
# ATen's kernel on a CPU copy
UNFOLD_BACKWARD_MAX_ELEMENTS = 2**31 - 1
_ROUTE = threading.local()


def _opmath(dtype):
    return torch.float32 if dtype in REDUCED else dtype


def glu(input, dim=-1):
    """``a * sigmoid(b)`` for the two halves ``a, b`` of ``input`` along ``dim``; float32 math for 16-bit inputs."""
    half = input.shape[dim] // 2
    a, b = input.narrow(dim, 0, half), input.narrow(dim, half, half)
    dtype = _opmath(input.dtype)
    with torch.autocast(input.device.type, enabled=False):
        return (a.to(dtype) * torch.sigmoid(b.to(dtype))).to(input.dtype)


def _glu_takes(input, dim=-1):
    return input.is_floating_point() and input.dim() > 0 and input.shape[dim] % 2 == 0


def renorm(input, p, dim, maxnorm):
    """Each slice of ``input`` along ``dim`` scaled to a ``p``-norm of at most ``maxnorm``, as ``aten.renorm`` does
    it: by ``maxnorm / (norm + 1e-7)`` where ``norm > maxnorm``, else 1, with the norm in float32 for 16-bit inputs."""
    dim = dim % input.dim()
    others = [d for d in range(input.dim()) if d != dim]
    with torch.autocast(input.device.type, enabled=False):
        norm = torch.linalg.vector_norm(input, p, others, keepdim=True, dtype=_opmath(input.dtype))
        limit = torch.full_like(norm, maxnorm)
        factor = torch.where(norm > limit, limit / (norm + 1e-7), 1.0)
        return input * factor.to(input.dtype)


def _renorm_takes(input, p, dim, maxnorm):
    real = not isinstance(p, complex) and not isinstance(maxnorm, complex)
    shape = input.is_floating_point() and input.dim() > 1 and -input.dim() <= dim < input.dim()
    return real and shape and p > 0 and maxnorm >= 0


def embedding_dense_backward_one(grad_output, indices, num_weights, padding_idx, scale_grad_by_freq):
    """The weight gradient of a 0-d index's embedding as that of the one-element index, the shapes ATen's own kernels
    flatten to. Gaudi's kernel sends a 0-d index's gradient to row 0 (BIOT's channel tokens: every channel's gradient
    to the first token)."""
    return aten.embedding_dense_backward.default._op_dk(DispatchKey.Autograd, grad_output.reshape(1, -1),
                                                        indices.reshape(1), num_weights, padding_idx,
                                                        scale_grad_by_freq)


def _embedding_backward_takes(grad_output, indices, *args, **kwargs):
    return indices.dim() == 0


def roll_unshifted(input, shifts, dims=()):
    """A roll whose every shift is a multiple of its dim's size, as the copy it is: contiguous, as roll's result.
    Gaudi's eager kernel reads a strided input of such a roll wrongly (EMG2QwertyNet: a stack's gradient slice rolled
    back by 0)."""
    return input.clone(memory_format=torch.contiguous_format)


def _roll_takes(input, shifts, dims=()):
    if len(shifts) == 0 or len(shifts) != max(len(dims), 1) or not all(-input.dim() <= d < max(input.dim(), 1)
                                                                       for d in dims):
        return False  # what ATen rejects reaches it
    if all(isinstance(shift, int) and shift == 0 for shift in shifts):
        return True  # a copy at any size, symbolic too
    sizes = [input.numel()] if len(dims) == 0 else [input.shape[d] if input.dim() else 1 for d in dims]
    return static(*sizes, *shifts) and all(size == 0 or shift % size == 0 for size, shift in zip(sizes, shifts))


def unfold(input, dimension, size, step):
    """``Tensor.unfold`` as the view ATen makes of it: ``as_strided`` with the sizes and strides that ATen's own kernel
    computes, read from it on a meta tensor of ``input``'s sizes and strides (which also raises ATen's errors). The
    result is a view of ``input`` at its storage offset, as ``unfold``'s. Habana's lazy stack has no ``unfold``
    kernel: the bridge ran it on the CPU and returned a copy, not a view (``repro/tensor_unfold_lazy.py``)."""
    meta = torch.empty_strided(input.shape, input.stride(), dtype=input.dtype, device="meta")
    view = meta.unfold(dimension, size, step)
    return input.as_strided(view.shape, view.stride(), input.storage_offset())


def _pad_dims(t, pads):
    """``t`` with ``pads[d]`` zeros after its end along each dim ``d`` (one ``constant_pad_nd``). The copy keeps a
    permuted input's layout (CPU and Gaudi alike), so a reshape after it may copy again; building it from zeros instead
    was within noise on Gaudi2 (eager and lazy, #43's shapes)."""
    first = min(pads)
    pad = []
    for d in range(t.dim() - 1, first - 1, -1):
        pad += [0, pads.get(d, 0)]
    return aten.constant_pad_nd.default(t, pad, 0)


def _unfold_backward_plan(n, input_sizes, dim, size, step):
    """How ``unfold_backward`` sums ``n`` windows of ``size`` at ``step`` along ``input_sizes[dim]`` (``dim`` >= 0,
    ``size`` > 0): ``(branch, step, blocks, rows, elements)``, with ``branch`` "pad" (no overlap), "blocks" or
    "windows" (the two skews, the smaller buffer), the step it uses, the zero blocks of an uncovered tail, the rows of
    the block skew, and the most elements of any tensor the branch makes (the gradient and the result included)."""
    length = input_sizes[dim]
    outer, inner = math.prod(input_sizes[:dim]), math.prod(input_sizes[dim + 1:])
    k = -(-size // step)
    blocks = max(-(-length // step) - (n + k - 1), 0)  # e: zero blocks up to the input's end
    base = max(outer * n * size * inner, outer * length * inner)
    if k == 1:
        step = min(step, length)  # step > length: one window (n == 1), padded to the input's end only
        return "pad", step, blocks, 0, max(base, outer * (n + blocks) * step * inner)
    rows = n + k - 1 + blocks
    by_blocks, by_windows = k * (rows + 1) * step, n * (length + step)
    if by_blocks <= by_windows:
        return "blocks", step, blocks, rows, max(base, outer * by_blocks * inner)
    return "windows", step, blocks, rows, max(base, outer * by_windows * inner)


def unfold_backward_elements(grad, input_sizes, dim, size, step):
    """The most elements of any tensor ``unfold_backward`` makes or takes for these arguments (0 where it makes none
    beyond the gradient and result: 0-d inputs, size 0, empty gradients, invalid arguments, which it handles or
    raises itself)."""
    ndim = len(input_sizes)
    if ndim == 0 or size <= 0 or step <= 0 or grad.numel() == 0 or not -ndim <= dim < ndim:
        return 0
    return _unfold_backward_plan(grad.shape[dim % ndim], input_sizes, dim % ndim, size, step)[-1]


def unfold_backward(grad, input_sizes, dim, size, step):
    """The gradient of ``Tensor.unfold`` (``aten.unfold_backward``) as one or two pads and one sum, no index ops.

    Window ``i``, offset ``j`` goes to position ``i * step + j``. Overlaps are added by a skew: a padded buffer,
    flattened and read again with rows one shift shorter, so each row lands shifted, then one sum over the rows. Two
    skews, whichever buffer is smaller (both about the gradient's size at #43's shapes):

    - over the ``k = ceil(size / step)`` blocks of ``step`` offsets in a window (``j = q * step + r`` goes to block
      ``i + q``): the windows padded to ``k * step`` offsets, moved next to their blocks, padded from ``n`` to ``n +
      k + e`` blocks (``e`` reaches an uncovered tail); buffer ``k * (n + k + e) * step``, large when ``n << k``;
    - over the ``n`` windows: each padded to ``L + step`` and read again in rows of ``L``, so window ``i`` lands
      shifted by ``i * step``; buffer ``n * (L + step)``, large when ``L >> size``.

    Non-overlapping windows (``step >= size``) need no sum: one pad of each window to ``step`` and of the tail. The
    dims before and after ``dim`` are merged, so every pad, copy and sum sees at most 5 dims (Gaudi's lazy
    ``constant_pad_nd`` falls back above 5); a non-contiguous gradient is copied at its own rank first. The result is
    a new contiguous tensor, as ATen's; booleans add as ``or``, as ATen's CPU kernel. ``dim`` is checked as ATen
    does; ``step`` must be positive (``Tensor.unfold`` rejects 0, so autograd never passes it). The derivative stays
    torch's autograd formula (``unfold``)."""
    ndim = len(input_sizes)
    dim = torch._prims_common.canonicalize_dim(ndim, dim)  # ATen's IndexError
    if step <= 0:
        raise RuntimeError(f"unfold_backward: step is {step} but must be > 0")
    if ndim == 0:  # a 0-d input unfolds to (size,) with size 0 or 1
        return grad.any().reshape(()) if grad.dtype == torch.bool else grad.sum(dtype=grad.dtype).reshape(())
    length = input_sizes[dim]
    if size == 0 or grad.numel() == 0:
        return grad.new_zeros(input_sizes)
    n = grad.shape[dim]
    branch, step, blocks, rows, _ = _unfold_backward_plan(n, input_sizes, dim, size, step)
    k = -(-size // step)
    outer, inner = math.prod(input_sizes[:dim]), math.prod(input_sizes[dim + 1:])
    g = grad.reshape(outer, n, inner, size).transpose(2, 3)  # (outer, n, size, inner), a view of a contiguous grad
    if branch == "pad":
        if blocks or step > size:
            g = _pad_dims(g, {1: blocks, 2: step - size})
        else:  # step == size and no tail: only a copy, never a view of ``grad``
            g = g.clone(memory_format=torch.contiguous_format)
        g = g.reshape(outer, (n + blocks) * step, inner).narrow(1, 0, length).contiguous()
        return g.reshape(input_sizes)
    if branch == "blocks":  # skew over the blocks
        if size < k * step:
            g = _pad_dims(g, {2: k * step - size})
        g = g.reshape(outer, n, k, step, inner).transpose(1, 2)  # (outer, k, n, step, inner), a view
        g = _pad_dims(g, {2: k + blocks})  # (outer, k, rows + 1, step, inner)
        g = g.reshape(outer, k * (rows + 1) * step * inner).narrow(1, 0, k * rows * step * inner)
        g = g.reshape(outer, k, rows * step, inner).narrow(2, 0, length)  # row q shifted by q blocks
    else:  # skew over the windows
        g = _pad_dims(g, {2: length + step - size})  # (outer, n, length + step, inner)
        g = g.reshape(outer, n * (length + step) * inner).narrow(1, 0, n * length * inner)
        g = g.reshape(outer, n, length, inner)  # window i shifted by i * step
    g = g.any(1) if g.dtype == torch.bool else g.sum(1, dtype=g.dtype)
    return g.reshape(input_sizes)


def _kernel(op, name, composite, takes, fallback):
    """``composite`` for the arguments ``takes`` accepts, else ``op``'s kernel at the ``fallback`` key."""

    def kernel(*args, **kwargs):
        if takes(*args, **kwargs):
            count(name)
            return composite(*args, **kwargs)
        return op._op_dk(fallback, *args, **kwargs)

    return kernel


def install_glu(device_type):
    """``glu`` on ``device_type`` as ``a * sigmoid(b)``, at the autograd and backend keys. Returns an undo.

    The backend registration replaces Habana's lazy kernel, whose graph for a permuted intermediate is
    rejected in inference mode (BrainModule's (32, 640, 1000) GLU along dim 1); cases the composite
    declines go to the structured kernel below it. It is registered only in lazy mode: the eager kernel
    computes the same call, so eager inference keeps Habana's path."""
    from . import tpc

    op = aten.glu.default
    below = DispatchKey.CompositeExplicitAutogradNonFunctional
    undos = [register_kernels(device_type, [
        (op, "Autograd{}", _kernel(op, "glu", glu, _glu_takes, DispatchKey.Autograd))])]
    if tpc.lazy_mode():
        undos.append(override_kernels(device_type, [
            (op, _kernel(op, "glu", glu, _glu_takes, below))]))
    return chain(undos)


def install_renorm(device_type):
    """``renorm`` on ``device_type`` as norm, scale factor and multiply. Returns an undo."""
    op = aten.renorm.default
    below = DispatchKey.CompositeExplicitAutogradNonFunctional  # what the HPU key resolved to: renorm.out, on the CPU
    return register_kernels(device_type, [
        (op, "Autograd{}", _kernel(op, "renorm", renorm, _renorm_takes, DispatchKey.Autograd)),
        (op, "{}", _kernel(op, "renorm", renorm, _renorm_takes, below)),
    ])


def install_embedding(device_type):
    """The embedding gradient of a 0-d index on ``device_type`` through the one-element index. Returns an undo."""
    op = aten.embedding_dense_backward.default
    return register_kernels(device_type, [(op, "Autograd{}", _kernel(
        op, "embedding_0d", embedding_dense_backward_one, _embedding_backward_takes, DispatchKey.Autograd))])


def install_roll(device_type):
    """Rolls by a multiple of the size on ``device_type`` as copies. Returns an undo. Below autograd (inference mode)
    they keep Habana's kernel, which hpu-ops does not override."""
    op = aten.roll.default
    return register_kernels(device_type, [(op, "Autograd{}", _kernel(
        op, "roll_zero", roll_unshifted, _roll_takes, DispatchKey.Autograd))])


def _circular_height_takes(self, pad):
    if (self.ndim != 4 or self.layout != torch.strided or self.dtype != torch.float32
            or not self.requires_grad or not torch.is_grad_enabled() or len(pad) != 4 or tracing(self)):
        return False
    left, right, top, bottom = pad
    height = self.shape[-2]
    return (static(left, right, top, bottom, height) and left == right == 0
            and 0 <= top <= height and 0 <= bottom <= height and top + bottom > 0)


def _circular_height(self, pad):
    top, bottom = pad[2:]
    before = self.narrow(-2, self.shape[-2] - top, top)
    after = self.narrow(-2, 0, bottom)
    # ATen creates a contiguous result even for channels-last or strided input.
    return torch.cat((before, self, after), dim=-2).contiguous()


def install_circular_height(device_type):
    """Wrap the height of a differentiable FP32 input with slice gradients in eager mode."""
    from . import tpc

    if tpc.lazy_mode():
        return lambda: None

    def takes(input, pad):
        # Reading the device generation can initialize the bridge. Do it on the first real pad.
        return _circular_height_takes(input, pad) and (device_type != "hpu" or tpc._gaudi2())

    op = aten._pad_circular.default
    return register_kernels(device_type, [(op, "Autograd{}", _kernel(
        op, "circular_pad_height", _circular_height, takes, DispatchKey.CompositeImplicitAutograd))])


_SDPA_SOFTMAX_BRIDGE = torch.__version__.partition("+hpu_")[2].partition("-")[0] == "1.21.4"


def _sdpa_softmax(scores):
    if _SDPA_SOFTMAX_BRIDGE:
        from . import tpc

        if tpc._gaudi2() and (torch.compiler.is_compiling() or tpc.lazy_mode() or tracing(scores)):
            # This bridge can return NaNs for an all-minus-infinity row while compiling or in lazy mode.
            # A finite softmax input keeps backward finite. Only all-masked rows become zero.
            masked_rows = scores.isneginf().all(-1, keepdim=True)
            weights = torch.softmax(torch.where(masked_rows, 0.0, scores), -1)
            return torch.where(masked_rows, 0.0, weights)
    return aten._safe_softmax.default(scores, -1)



def _sdpa_scores(q, k, query_scale, root_scale):
    if _SDPA_SOFTMAX_BRIDGE and q.dtype in (torch.float32, torch.float16, torch.bfloat16) and q.ndim == k.ndim == 4:
        from . import tpc

        if tpc._gaudi2() and (torch.compiler.is_compiling() or tracing(q, k)):
            from ._attention_scores import attention_scores

            # AOT's ordinary matmul backward can return a nonzero dK on a zero cotangent.
            return attention_scores(q * query_scale, k * root_scale)
    return (q * query_scale) @ (k.transpose(-2, -1) * root_scale)


def sdpa_math(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
              enable_gqa=False):
    """``scaled_dot_product_attention`` as matmul/softmax/matmul (torch's math decomposition),
    with ATen's math precision setting for 16-bit inputs and safe softmax for fully masked rows."""
    if enable_gqa:
        key = key.repeat_interleave(query.size(-3) // key.size(-3), dim=-3)
        value = value.repeat_interleave(query.size(-3) // value.size(-3), dim=-3)
    dtype = query.dtype
    if dtype in REDUCED and not torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed():
        dtype = torch.float32
    with torch.autocast(query.device.type, enabled=False):
        q, k, v = query.to(dtype), key.to(dtype), value.to(dtype)
        # As in ATen's math SDPA, scale both operands before their products can overflow or underflow.
        root_scale = query.size(-1) ** -0.25 if scale is None else math.sqrt(abs(scale))
        query_scale = -root_scale if scale is not None and scale < 0 else root_scale
        scores = _sdpa_scores(q, k, query_scale, root_scale)
        if is_causal:
            attn_mask = torch.ones(query.shape[-2], key.shape[-2], dtype=torch.bool,
                                   device=query.device).tril()
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_mask = torch.zeros_like(attn_mask, dtype=dtype).masked_fill(~attn_mask, float("-inf"))
            # Eager ATen adds into an existing score tensor. Its add_ checks the
            # broadcast shape and casts the result to the original dtype. Tensor
            # transforms use an out-of-place add that may promote or enlarge it.
            if (not torch.compiler.is_compiling() and not torch._C._dispatch_isTensorSubclassLike(scores)
                    and not torch._C._dispatch_isTensorSubclassLike(attn_mask)):
                broadcast_shape = torch._C._infer_size(scores.shape, attn_mask.shape)
                if broadcast_shape != scores.shape:
                    raise RuntimeError(f"output with shape {list(scores.shape)} doesn't match the broadcast shape "
                                       f"{list(broadcast_shape)}")
                scores.add_(attn_mask)
            else:
                scores = scores + attn_mask
        weights = _sdpa_softmax(scores)
        if dropout_p:
            # Habana's lazy SDPA segfaults with dropout (TransformerEncoderLayer in train
            # mode); the math path drops on the softmax weights, as ATen does
            weights = F.dropout(weights, dropout_p, training=True)
        if weights.device.type == "hpu" and weights.dtype != v.dtype:
            # The bridge accepts some mixed matmuls that ATen rejects.
            raise RuntimeError(f"expected the same dtype for attention weights and values, got "
                               f"{weights.dtype} and {v.dtype}")
        return (weights @ v).to(query.dtype)


def _sdpa_takes(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                enable_gqa=False):
    tensors = (query, key, value)
    if (not query.is_floating_point() or any(t.dim() < 2 or t.dtype != query.dtype
                                              or t.device != query.device for t in tensors)
            or query.size(-1) == 0):
        return False
    if attn_mask is not None and (attn_mask.device != query.device
                                  or attn_mask.dtype not in (torch.bool, torch.float32, query.dtype) or is_causal):
        return False
    if enable_gqa:
        if any(t.dim() < 3 for t in tensors):
            return False
        return all(t.size(-3) > 0 and query.size(-3) % t.size(-3) == 0 for t in (key, value))
    # Ordinary attention broadcasts head dimensions, including a missing head axis on rank-2 tensors.
    heads = [t.size(-3) for t in tensors if t.dim() > 2 and t.size(-3) != 1]
    return all(h == heads[0] for h in heads[1:])


def _learned_sdpa_mask(mask, device_type):
    return isinstance(mask, torch.Tensor) and mask.device.type == device_type and mask.requires_grad


def _patch_sdpa_mask_grad(op, device_type):
    """Use ATen's math implementation while tracing masks that the vendor's fused backward cannot differentiate."""
    key = getattr(DispatchKey, f"Autograd{device_type.upper()}")

    def wrap(original):
        def kernel(query, key, value, attn_mask=None, *args, **kwargs):
            if torch.is_grad_enabled() and _learned_sdpa_mask(attn_mask, device_type):
                count("sdpa_mask_grad")
                return op._op_dk(DispatchKey.CompositeImplicitAutograd, query, key, value, attn_mask, *args, **kwargs)
            return original(query, key, value, attn_mask, *args, **kwargs)
        return kernel

    return replace_py_kernels(op, (key,), wrap)


def install_sdpa(device_type):
    """``scaled_dot_product_attention`` on ``device_type`` as ``sdpa_math`` where Habana has no
    fused kernel to register (bridge 1.21 without the override setting: attention then runs
    through the bridge's slower decomposition, and its fused kernel is wrong for some view
    layouts). Registrations fill keys Habana left empty. On 1.21.4 the fused backward drops
    gradients of a learned mask; AOTAutograd traces that case through ATen's math backend. Returns an undo."""
    op = aten.scaled_dot_product_attention.default
    # ATen registers SDPA's native implementation at CompositeImplicitAutograd.
    kernel = _kernel(op, "sdpa", sdpa_math, _sdpa_takes, DispatchKey.CompositeImplicitAutograd)
    has_vendor_override = torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), f"Autograd{device_type.upper()}")
    undo = register_kernels(device_type, [(op, "Autograd{}", kernel), (op, "{}", kernel)])
    if has_vendor_override and torch.__version__.partition("+hpu_")[2].partition("-")[0] == "1.21.4":
        try:
            return chain([undo, _patch_sdpa_mask_grad(op, device_type)])
        except Exception:
            undo()
            raise
    return undo


_PAIRED_UNIQUE_BRIDGE = torch.__version__.partition("+hpu_")[2].partition("-")[0] == "1.21.4"
_PAIRED_UNIQUE_MAX_CELLS = 1 << 20  # bound the batched rank and int64 permutation buffers


def _paired_unique_takes(rows):
    """The measured eager Gaudi2 range. Beyond 4096 rows, the packed pair key can exceed exact float32 integers."""
    n, width = rows.shape
    if not (_PAIRED_UNIQUE_BRIDGE and 256 <= n <= 4096 and width >= 8 and rows.numel() <= _PAIRED_UNIQUE_MAX_CELLS
            and rows.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        return False
    from . import extrema, tpc
    return extrema._SELECT.get(rows.device.type, False) and tpc._gaudi2() and not tpc.lazy_mode()


def _column_ranks(values, order, has_nan=False):
    """Rank each column's sorted values, then scatter the dense ranks back to input row order."""
    previous = values[..., :-1]
    different = values[..., 1:] != previous
    if has_nan:
        # Consecutive NaNs have the same sorting key. Their original rows still compare unequal in _unique_rows.
        different = different & ~previous.isnan()
    first = torch.zeros_like(values[..., :1], dtype=torch.bool)
    ranks = torch.cat((first, different), dim=-1).cumsum(dim=-1, dtype=torch.float32)
    return torch.empty_like(ranks).scatter_(-1, order, ranks)


@torch.no_grad()
def _paired_row_order(rows):
    """Lexicographic permutation from adjacent column pairs, keeping the per-column sort's order among tied rows."""
    from .extrema import internal_sort

    n = rows.shape[0]
    # The per-column algorithm first sorts the last column unstably. Its tie order chooses the signed-zero
    # representative of equal rows and the individual inverse IDs of otherwise identical rows with NaNs.
    base = rows[:, -1].contiguous().argsort()
    values, order = rows.mT.contiguous().sort(dim=-1)
    ranks = _column_ranks(values, order, has_nan=True)
    while True:
        pairs = ranks.shape[0] // 2
        # Dense ranks are in [0, n-1]. The largest pair code is n*n-1 <= 2**24-1, exact in float32.
        keys = ranks[:2 * pairs:2] * n + ranks[1::2]
        if ranks.shape[0] == 2:
            return base[keys[0, base].argsort(stable=True)]
        values, order = internal_sort(keys, keys=True)  # finite nonnegative codes, no NaN or infinity padding
        next_ranks = _column_ranks(values, order)
        ranks = torch.cat((next_ranks, ranks[-1:])) if ranks.shape[0] % 2 else next_ranks


def _unique_rows(rows, return_inverse, return_counts):
    """Unique rows of a (N, D) tensor, sorted lexicographically, with ATen's inverse (unique id
    per input row) and counts. NaN rows stay
    distinct, as in ATen. Row selection is a bool-mask index: Habana executes it on the card,
    where its own ``unique`` copies to the CPU."""
    n = rows.shape[0]
    empty_i = torch.empty(0, dtype=torch.int64, device=rows.device)
    if n == 0:
        return rows, empty_i, empty_i
    if _paired_unique_takes(rows):
        order = _paired_row_order(rows)
    else:
        order = torch.arange(n, device=rows.device)
        for col in range(rows.shape[1] - 1, -1, -1):
            order = order[torch.argsort(rows[order, col], stable=(col < rows.shape[1] - 1))]
    sorted_rows = rows[order]
    first = torch.ones(n, dtype=torch.bool, device=rows.device)
    if n > 1:
        first[1:] = (sorted_rows[1:] != sorted_rows[:-1]).any(-1)
    unique = sorted_rows[first]
    inverse = counts = None
    if return_inverse or return_counts:
        ids = torch.cumsum(first.to(torch.int64), 0) - 1  # unique id of each sorted row
        inverse = torch.empty(n, dtype=torch.int64, device=rows.device)
        inverse[order] = ids
        if return_counts:
            full = torch.bincount(ids, minlength=n)
            counts = full[full > 0]  # ids are 0..U-1, all present
    return unique, inverse if return_inverse else empty_i, counts if return_counts else empty_i


def unique_dim(input, dim=0, sorted=True, return_inverse=False, return_counts=False):  # noqa: A002
    """``aten.unique_dim``: unique slices along ``dim`` via lexicographic row sort."""
    moved = input.movedim(dim, 0)
    unique, inverse, counts = _unique_rows(moved.reshape(moved.shape[0], -1),
                                           return_inverse, return_counts)
    return (unique.reshape(-1, *moved.shape[1:]).movedim(0, dim), inverse, counts)


def unique(input, sorted=True, return_inverse=False, return_counts=False):  # noqa: A002
    """``aten.unique`` (flattened): unique elements via the row sort on (numel, 1)."""
    unique, inverse, counts = _unique_rows(input.reshape(-1, 1), return_inverse, return_counts)
    return (
        unique.reshape(-1),
        inverse.reshape(input.shape) if return_inverse else inverse,
        counts,
    )


def _unique_takes(input, *args, **kwargs):
    sorted_flag = kwargs.get("sorted", args[1] if len(args) > 1 else True)
    return (input.dim() >= 1 and not input.is_complex() and sorted_flag and not tracing(input))


def install_unique(device_type):
    """``unique`` / ``unique_dim`` on ``device_type`` via row sort and bool-mask selection, instead
    of Habana's CPU fallback. Data-dependent output shapes cannot be traced, so traced calls
    decline. Returns an undo."""
    undos = []
    for op, fn in ((aten.unique_dim.default, unique_dim), (aten._unique2.default, unique)):
        undos.append(register_kernels(device_type, [
            (op, "Autograd{}", _kernel(op, "unique", fn, _unique_takes, DispatchKey.Autograd)),
            (op, "{}", _kernel(op, "unique", fn, _unique_takes,
                               DispatchKey.CompositeExplicitAutograd)),
        ]))
    return chain(undos)


def _matrix_opmath(op, first, *others, **kwargs):
    dtype = _opmath(first.dtype)
    with torch.autocast(first.device.type, enabled=False):
        return op(first.to(dtype), *(t.to(dtype) for t in others), **kwargs).to(first.dtype)


_HALF_MIN_FLOAT32 = 2.0**-150  # halfway between zero and the smallest float32 subnormal


def _reduced_addmm(op, bias, left, right, beta=1, alpha=1):
    if (bias.dtype in REDUCED and isinstance(beta, float) and 0 < abs(beta) <= _HALF_MIN_FLOAT32
            and left.ndim in (2, 3) and left.shape[-1] == 0):
        # With an empty contraction, reduced ATen scales even a nonfinite bias
        # when beta is nonzero. A float32 GEMM can round beta to zero and skip it.
        bias, beta = bias * beta, 1
    # A nonzero alpha that rounds to float32 zero still multiplies the product in
    # reduced ATen, including 0 * inf. FP32 GEMM may return only the bias instead.
    if (isinstance(alpha, float) and 0 < abs(alpha) <= _HALF_MIN_FLOAT32
            and bias.dtype in REDUCED and not isinstance(beta, complex)):
        with torch.autocast(bias.device.type, enabled=False):
            wide_bias = bias.float()
            ignore_bias = abs(beta) <= _HALF_MIN_FLOAT32
            # Keep one gradient path to the bias. An additional zero derivative
            # from the neutral GEMM would turn an infinite incoming gradient into NaN.
            neutral_bias = wide_bias if ignore_bias else wide_bias.detach()
            product = op(neutral_bias, left.float(), right.float(), beta=0) * alpha
            if ignore_bias:
                return product.to(bias.dtype)
            return (wide_bias * beta + product).to(bias.dtype)
    return _matrix_opmath(op, bias, left, right, beta=beta, alpha=alpha)


def addmm_reduced(input, mat1, mat2, beta=1, alpha=1):
    """Compute addmm or batched addmm in float32 for 16-bit inputs, rounding once after the add."""
    op = aten.baddbmm.default if mat1.ndim == 3 else aten.addmm.default
    return _reduced_addmm(op, input, mat1, mat2, beta=beta, alpha=alpha)


def mm_reduced(mat1, mat2):
    """Compute a matrix or batched matrix product in float32 for 16-bit inputs, rounding once."""
    return _matrix_opmath(torch.matmul, mat1, mat2)


def _addmm_takes(input, mat1, mat2, beta=1, alpha=1):
    return (input.dtype in REDUCED and mat1.dtype == input.dtype and mat2.dtype == input.dtype
            and beta != 0 and alpha != 0)


def _mm_takes(mat1, mat2):
    return mat1.dtype in REDUCED and mat2.dtype == mat1.dtype


def _baddbmm_backend(fallback):
    def backend(bias, left, right, beta=1, alpha=1):
        dtype = bias.dtype
        if (torch.is_inference_mode_enabled() and dtype == left.dtype == right.dtype
                and (dtype == torch.float32 or (dtype in REDUCED and abs(beta) > _HALF_MIN_FLOAT32 and abs(alpha) > _HALF_MIN_FLOAT32))
                and bias.layout == left.layout == right.layout == torch.strided
                and bias.device == left.device == right.device and bias.ndim == left.ndim == right.ndim == 3
                and bias.shape[:2] == left.shape[:2] and right.shape == (left.size(0), left.size(2), bias.size(2))):
            # With a full bias the output shape is known. The structured kernel would copy
            # the bias into the result before the device's out kernel reads it again.
            if dtype in REDUCED:
                count("addmm")
                bias, left, right = bias.float(), left.float(), right.float()
            with torch._C._AutoDispatchBelowADInplaceOrView():
                out = torch.empty_like(bias, memory_format=torch.contiguous_format)
                return aten.baddbmm.out(bias, left, right, beta=beta, alpha=alpha, out=out).to(dtype)
        return fallback(bias, left, right, beta=beta, alpha=alpha)

    return backend


def _install_matrix_op(device_type, op, name, takes):
    compute = _reduced_addmm if name == "addmm" else _matrix_opmath

    def reduced(*tensors, **kwargs):
        return compute(op, *tensors, **kwargs)

    # The structured backend validates the inputs and sizes the output before calling the device's .out kernel.
    backend = _kernel(op, name, reduced, takes, DispatchKey.CompositeExplicitAutogradNonFunctional)
    if op is aten.baddbmm.default:
        backend = _baddbmm_backend(backend)
    # AOT decomposes through Autograd. A traced addmm kernel would redispatch into itself (#112).
    return chain([
        register_kernels(device_type, [(op, "Autograd{}", _kernel(op, name, reduced, takes, DispatchKey.Autograd))]),
        override_kernels(device_type, [(op, backend)]),
    ])


def install_addmm(device_type):
    """Accumulate 16-bit addmm and baddbmm in float32 when both coefficients are nonzero."""
    return chain([_install_matrix_op(device_type, op, "addmm", _addmm_takes)
                  for op in (aten.addmm.default, aten.baddbmm.default)])


def install_mm(device_type):
    """Accumulate 16-bit mm and bmm in float32 using the requested operation's shape rules."""
    return chain([_install_matrix_op(device_type, op, "mm", _mm_takes)
                  for op in (aten.mm.default, aten.bmm.default)])


def one_hot(input, num_classes=-1):
    """``aten.one_hot`` as an equality against ``arange``: Habana's HPU kernel rejects an inferred count
    ("Number of classes cannot be -1", GCNsNet's graph coarsening, eager, lazy and inference), and ATen's
    composite — which infers it — reaches that kernel, so delegating to it recurses once the backend kernel
    is replaced. Inferring or validating the count reads the input's min/max on the host, as ATen's composite
    does on CPU, with its errors (Habana's explicit-count kernel silently zero-fills out-of-range classes)."""
    if input.dtype != torch.int64:
        raise RuntimeError("one_hot is only applicable to index tensor of type LongTensor.")
    if input.numel():
        lo, hi = torch.stack([input.min(), input.max()]).tolist()
        if lo < 0:
            raise RuntimeError("Class values must be non-negative.")
        if num_classes < 0:
            num_classes = hi + 1
        elif hi >= num_classes:
            raise RuntimeError("Class values must be smaller than num_classes.")
    elif num_classes < 0:
        raise RuntimeError("Can not infer total number of classes from empty tensor.")
    return (torch.arange(num_classes, device=input.device) == input.unsqueeze(-1)).to(torch.int64)


def _one_hot_takes(input, num_classes=-1):
    return num_classes < 0 and not tracing(input)  # traced: the inferred count is data-dependent either way


def install_one_hot(device_type):
    """``one_hot`` with an inferred class count on ``device_type`` as an equality against ``arange``. Returns
    an undo. The backend kernel computes the equality for explicit counts too (Habana's kernel there is
    replaced, as in ``extrema``, and cannot be called any more); at the autograd key explicit counts go to
    ATen's composite, which computes them without reaching the replaced kernel."""
    op = aten.one_hot.default

    def backend(input, num_classes=-1):
        count("one_hot")
        return one_hot(input, num_classes)

    return chain([
        register_kernels(device_type, [
            # no Autograd kernel exists to decline to (the output is integral): explicit counts go to
            # ATen's composite, which computes them without reaching the replaced backend kernel
            (op, "Autograd{}", _kernel(op, "one_hot", one_hot, _one_hot_takes,
                                        DispatchKey.CompositeImplicitAutograd))]),
        override_kernels(device_type, [(op, backend)]),
    ])


_STANDARD_GAMMA_CANDIDATES = 24


def standard_gamma(input, generator=None):  # noqa: A002
    """``aten::_standard_gamma`` via vectorized Marsaglia-Tsang (24 candidates/element).

    The first accepted candidate is the exact rejection-sampling draw (candidates are iid);
    the chance none of 24 is accepted is <~1e-30 (per-candidate acceptance >=~0.95), so the
    argmax fallback to candidate 0 in that case is below float precision. ``alpha < 1`` uses
    the standard boost Gamma(a) = Gamma(a+1) * U**(1/a). Non-positive/NaN alpha gives
    ``finfo.tiny`` and ``+inf`` gives ``inf``, matching ATen's CPU kernel."""
    dtype = _opmath(input.dtype)
    tiny = torch.finfo(dtype).tiny
    with torch.autocast(input.device.type, enabled=False):
        a = input.to(dtype)
        finite_pos = (a > 0.0) & torch.isfinite(a)
        boost_mask = finite_pos & (a < 1.0)
        a_eff = torch.where(boost_mask, a + 1.0, torch.where(finite_pos, a, 1.0))
        d = a_eff - (1.0 / 3.0)
        c = 1.0 / torch.sqrt(9.0 * d)
        cand_shape = (*a.shape, _STANDARD_GAMMA_CANDIDATES)
        z = torch.randn(cand_shape, device=a.device, dtype=dtype, generator=generator)
        u = (
            1.0 - torch.rand(cand_shape, device=a.device, dtype=dtype, generator=generator)
        ).clamp_min(tiny)
        v_base = 1.0 + c.unsqueeze(-1) * z
        v_pos = v_base > 0.0
        v = v_base * v_base * v_base
        v_safe = torch.where(v_pos, v, 1.0)
        rhs = 0.5 * (z * z) + d.unsqueeze(-1) * (1.0 - v_safe + torch.log(v_safe))
        accepted = v_pos & (torch.log(u) < rhs)
        first_idx = accepted.to(torch.int64).argmax(dim=-1, keepdim=True)
        sample = (d.unsqueeze(-1) * v_safe).gather(-1, first_idx).squeeze(-1)
        u_boost = (
            1.0 - torch.rand(a.shape, device=a.device, dtype=dtype, generator=generator)
        ).clamp_min(tiny)
        boosted = sample * torch.pow(u_boost, 1.0 / torch.where(boost_mask, a, 1.0))
        out = torch.where(boost_mask, boosted, sample)
        out = torch.where(finite_pos, out.clamp_min(tiny), tiny)
        out = torch.where(torch.isinf(a) & (a > 0.0), float("inf"), out)
        return out.to(input.dtype)


def _standard_gamma_takes(input, generator=None):  # noqa: A002
    # ATen's backward is an implicit-reparameterization gradient, not the pathwise
    # derivative of the rejection sampler, so grad-tracking calls keep ATen's kernel.
    return input.is_floating_point() and not (
        torch.is_grad_enabled() and isinstance(input, torch.Tensor) and input.requires_grad)


def install_standard_gamma(device_type):
    """``aten::_standard_gamma`` on ``device_type`` via vectorized Marsaglia-Tsang, avoiding CPU fallback.

    Non-floating and grad-tracking calls decline to ATen's own kernel (and its usual
    errors/backward). Returns an undo."""
    op = aten._standard_gamma.default
    return register_kernels(device_type, [
        (op, "Autograd{}", _kernel(op, "standard_gamma", standard_gamma, _standard_gamma_takes,
                                   DispatchKey.Autograd)),
        (op, "{}", _kernel(op, "standard_gamma", standard_gamma, _standard_gamma_takes,
                           DispatchKey.CompositeExplicitAutograd)),
    ])


def install_unfold(device_type):
    """``Tensor.unfold`` on ``device_type`` as ``as_strided``, at the backend key, below torch's own autograd kernel
    (whose backward is ``unfold_backward``). Habana's eager stack has its own kernel there, which is left alone, so
    only lazy mode takes it. Returns an undo."""
    op = aten.unfold.default

    def kernel(input, dimension, size, step):
        count("unfold")
        return unfold(input, dimension, size, step)

    return register_kernels(device_type, [(op, "{}", kernel)])


def gather_int64(self, dim, index, sparse_grad=False):
    """``aten::gather`` on ``int64`` data decomposed into two ``int32`` halves via ``view(torch.int32)``.

    Gaudi2's native ``gather`` (bridge 1.21.4) fails Synapse graph compilation on ``int64`` inputs
    (``synStatus 26``), whereas ``int32`` ``gather.out`` compiles and runs on card without CPU fallback.
    """
    norm_dim = dim if dim >= 0 else dim + max(self.ndim, 1)
    if (
        self.dtype != torch.int64
        or index.ndim != self.ndim
        or norm_dim < 0
        or norm_dim >= max(self.ndim, 1)
    ):
        out = torch.empty(index.shape, dtype=self.dtype, device=self.device)
        return aten.gather.out(self, dim, index, sparse_grad=sparse_grad, out=out)
    count("gather_int64")
    x_in = self.unsqueeze(0) if self.ndim == 0 else self
    idx_in = index.unsqueeze(0) if self.ndim == 0 else index
    x32 = x_in.unsqueeze(-1).contiguous().view(torch.int32)
    idx32 = idx_in.unsqueeze(-1).expand(*idx_in.shape, 2).contiguous()  # Habana gather wants a dense index
    out32 = torch.empty(idx32.shape, dtype=torch.int32, device=self.device)
    aten.gather.out(x32, norm_dim, idx32, sparse_grad=sparse_grad, out=out32)
    out64 = out32.contiguous().view(torch.int64).squeeze(-1)
    return out64.squeeze(0) if self.ndim == 0 else out64


def install_gather(device_type):
    """``aten::gather`` on ``device_type``: keep native ``.out`` for non-int64, bitcast int64 via int32."""
    return override_kernels(device_type, [(aten.gather.default, gather_int64)])


def _unfold_backward_on_cpu(op, grad, input_sizes, dim, size, step):
    """ATen's kernel on a CPU copy of ``grad``, the result moved back (a named hpu-ops CPU route). On the CPU stand-in
    the CPU key is the rewrite itself: inside the route it computes instead of routing again."""
    with _strict.route(op, grad, detail="unfold_backward above 2^31 - 1 elements on a CPU copy"):
        _ROUTE.depth = getattr(_ROUTE, "depth", 0) + 1
        try:
            return op(grad.cpu(), input_sizes, dim, size, step).to(grad.device)
        finally:
            _ROUTE.depth -= 1


def install_unfold_backward(device_type):
    """``aten.unfold_backward`` (the gradient of ``Tensor.unfold``) on ``device_type`` as pads, reshapes and one sum
    (``unfold_backward`` above), at the backend key, below torch's autograd kernel (whose derivative is ``unfold``).
    No Habana stack registers a kernel there: every call ran on the CPU, eager and lazy (#43). Calls whose gradient,
    result or buffer would pass ``UNFOLD_BACKWARD_MAX_ELEMENTS`` run ATen's kernel on a CPU copy instead (a named CPU
    route, reported by strict mode). Returns an undo."""
    op = aten.unfold_backward.default

    def kernel(grad_in, input_sizes, dim, size, step):
        if getattr(_ROUTE, "depth", 0) == 0 and unfold_backward_elements(
                grad_in, input_sizes, dim, size, step) > UNFOLD_BACKWARD_MAX_ELEMENTS:
            count("unfold_backward_cpu")
            return _unfold_backward_on_cpu(op, grad_in, input_sizes, dim, size, step)
        count("unfold_backward")
        return unfold_backward(grad_in, input_sizes, dim, size, step)

    return register_kernels(device_type, [(op, "{}", kernel)])


def _pool_params(kernel_size, stride, padding, dilation):
    """max_pool1d's int-or-list arguments as plain lists (stride defaults to kernel_size)."""
    k = [kernel_size] if isinstance(kernel_size, int) else list(kernel_size)
    s = k[:] if not stride else ([stride] if isinstance(stride, int) else list(stride))
    p = [padding] if isinstance(padding, int) else list(padding)
    d = [dilation] if isinstance(dilation, int) else list(dilation)
    return k, s, p, d


def max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False):
    """``aten.max_pool1d`` with a kernel wider than the input as window maxima: each output is the
    max of its (unpadded) window slice, which for the first window of a length-1 input is the input
    itself. Habana's kernel fails its graph compile there (ceil_mode, kernel 2 over length 1:
    GCNsNet's last pooling); ATen returns the window max."""
    k, s, p, _ = _pool_params(kernel_size, stride, padding, dilation)
    meta = torch.empty(input.shape, device="meta", dtype=input.dtype)
    out_len = torch.nn.functional.max_pool1d(meta, kernel_size, stride, padding, dilation,
                                             ceil_mode).shape[-1]
    cols = []
    for i in range(int(out_len)):
        start = i * s[0] - p[0]
        window = input[..., max(start, 0):start + k[0]]
        if window.shape[-1]:
            cols.append(window.max(dim=-1, keepdim=True).values)
    return cols[0] if len(cols) == 1 else torch.cat(cols, dim=-1)


def _max_pool1d_takes(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False):
    if input.dim() != 3 or not input.is_floating_point() or not ceil_mode:
        return False
    k, s, p, d = _pool_params(kernel_size, stride, padding, dilation)
    return (len(k) == 1 and d == [1] and 0 <= p[0] and 2 * p[0] <= k[0] and s[0] > 0
            and 0 < input.shape[-1] < k[0])


def install_max_pool1d(device_type):
    """``max_pool1d`` whose kernel is wider than the input on ``device_type`` as window maxima.
    Returns an undo. At the autograd key narrower kernels decline to torch's composite (the
    ``Autograd`` key itself redispatches to this kernel, and the backend keys crash ``_op_dk``
    for this op); at the backend key (inference) they decline to the same composite."""
    op = aten.max_pool1d.default
    below = DispatchKey.CompositeImplicitAutograd

    def traced(original):
        def kernel(input, kernel_size, stride=(), padding=0, dilation=1, ceil_mode=False):
            if input.device.type == device_type and _max_pool1d_takes(
                    input, kernel_size, stride, padding, dilation, ceil_mode):
                count("max_pool1d_wide")
                return max_pool1d(input, kernel_size, stride, padding, dilation, ceil_mode)
            return original(input, kernel_size, stride, padding, dilation, ceil_mode)

        return kernel

    return chain([
        register_kernels(device_type, [(op, "Autograd{}", _kernel(
            op, "max_pool1d_wide", max_pool1d, _max_pool1d_takes,
            DispatchKey.CompositeImplicitAutograd))]),
        override_kernels(device_type, [(op, _kernel(
            op, "max_pool1d_wide", max_pool1d, _max_pool1d_takes, below))]),
        replace_py_kernels(op, (DispatchKey.CompositeImplicitAutograd,), traced),
    ])


def scatter_value_bool(self, dim, index, value):
    """``aten::scatter.value`` on ``bool`` tensors via ``aten::scatter.src`` with a bool tensor source.

    Gaudi2 (bridge 1.21.4) rejects ``aten::scatter.value`` on ``bool`` (``Schema not found for node``),
    whereas ``aten::scatter.src`` on ``bool`` compiles and runs on card without CPU fallback.
    This overload has no ``reduce`` argument: ``reduce='add'/'multiply'`` calls dispatch to the
    separate ``scatter.value_reduce`` overload, which is deliberately not rewritten (plain
    ``scatter.src`` overwrites, whereas add is OR-with-self and multiply is AND-with-self on bool).
    """
    if self.dtype == torch.bool:
        count("scatter_bool")
        src = torch.full(index.shape, bool(value), dtype=torch.bool, device=self.device)
        return aten.scatter.src(self, dim, index, src)
    out = torch.empty_like(self)
    return aten.scatter.value_out(self, dim, index, value, out=out)


def scatter_value_inplace_bool(self, dim, index, value):
    """In-place ``aten::scatter_.value`` on ``bool`` tensors via ``aten::scatter_.src``."""
    if self.dtype == torch.bool:
        count("scatter_bool")
        src = torch.full(index.shape, bool(value), dtype=torch.bool, device=self.device)
        return aten.scatter_.src(self, dim, index, src)
    return aten.scatter.value_out(self, dim, index, value, out=self)


def install_scatter_bool(device_type):
    """``aten::scatter.value`` / ``scatter_.value`` on ``device_type``: rewrite bool via ``.src`` at the
    backend key only (``override_kernels``). The ``.value_out``/``.value_reduce``/``.value_reduce_out``
    overloads are not registered, so bool ``out=`` and bool ``reduce=`` calls keep the native path.
    Returns an undo."""
    return override_kernels(device_type, [
        (aten.scatter.value, scatter_value_bool),
        (aten.scatter_.value, scatter_value_inplace_bool),
    ])
