"""Correctly rounded reduced-precision tensor quotients on Gaudi bridge 1.21.4."""
import functools
import os
import time
from pathlib import Path

import torch
from torch._C import DispatchKey

from . import tpc
from ._dispatch import _once, chain, override_kernels

_FLAG = "HPU_OPS_PRECISE_DIVISION"
_KERNEL = Path(tpc.__file__).parent / "libdiv_tpc.so"
_DIV = torch.ops.aten.div.Tensor


@functools.lru_cache(None)
def _load(lazy):
    from habana_frameworks.torch.utils.lib_utils import get_include_dir, get_lib_dir
    from torch.utils.cpp_extension import _get_build_directory, load

    name = "hpu_ops_reduced_division_lazy" if lazy else "hpu_ops_reduced_division_eager"
    build = _get_build_directory(name, verbose=False)
    deadline = time.monotonic() + float(os.environ.get(tpc.BUILD_TIMEOUT) or 600)
    with tpc._exclusive(os.path.join(build, tpc.BUILD_LOCK), deadline) as previous:
        tpc._clear_baton(os.path.join(build, "lock"), deadline, previous)
        load(name=name, sources=[str(_KERNEL.with_name("reduced_division_op.cpp"))],
             build_directory=build, is_python_module=False,
             extra_include_paths=[get_include_dir(), "/usr/include/habanalabs"],
             extra_cflags=["-DHPU_OPS_LAZY_DIVISION"] if lazy else [],
             extra_ldflags=[f"-L{get_lib_dir()}", "-lhabana_pytorch_plugin" if lazy else "-lhabana_pytorch2_plugin"])


def _call(op, a, b, lazy):
    def prepare(t):
        t = t.contiguous()
        if lazy:
            return tpc._fresh(t)
        return t.clone() if t.storage_offset() else t

    packed_shape = None
    if max(a.ndim, b.ndim) > 5:
        a, b = torch.broadcast_tensors(a, b)
        packed_shape = a.shape
        a, b = a.reshape(-1), b.reshape(-1)
    a, b = prepare(a), prepare(b)
    out = tpc._call(op, a, b) if lazy else op(a, b)
    return out.reshape(packed_shape) if packed_shape is not None else out


def _output_strides(a, b, shape):
    from torch import _prims_common as prims

    # Match TensorIteratorBase's fast setup when every input already has the output shape.
    if a.shape == b.shape:
        if a.is_contiguous() and b.is_contiguous():
            return prims.make_contiguous_strides_for(shape)
        if a.is_contiguous(memory_format=torch.channels_last) and b.is_contiguous(memory_format=torch.channels_last):
            return prims.make_channels_last_2d_strides_for(shape)
        if a.stride() == b.stride():
            is_dense = getattr(prims, "is_non_overlapping_and_dense", None) or prims.is_non_overlapping_and_dense_or_false
            if is_dense(a):
                return a.stride()

    def aligned(t):
        pad = len(shape) - t.ndim
        return (0,) * pad + tuple(
            stride if n == shape[pad + i] else 0 for i, (n, stride) in enumerate(zip(t.shape, t.stride()))
        )

    # TensorIterator orders dimensions from the fastest stride to the slowest, ignoring
    # broadcast dimensions and consulting the second operand when the first is ambiguous.
    inputs = (aligned(a), aligned(b))

    def compare(i, j):
        for strides in inputs:
            x, y = strides[i], strides[j]
            if x and y:
                if x < y:
                    return -1
                if x > y or shape[i] > shape[j]:
                    return 1
        return 0

    axes = list(reversed(range(len(shape))))
    for end in range(1, len(axes)):
        current = end
        for prior in range(end - 1, -1, -1):
            order = compare(axes[prior], axes[current])
            if order < 0:
                break
            if order > 0:
                axes[prior], axes[current] = axes[current], axes[prior]
                current = prior
    if axes == list(reversed(range(len(shape)))):
        return prims.make_contiguous_strides_for(shape)
    strides = [0] * len(shape)
    step = 1
    for axis in axes:
        strides[axis] = step
        step *= shape[axis]
    return tuple(strides)


def _quotient(op, a, b, shape, lazy):
    if shape.numel() == 0:
        return a.new_empty((0,)).as_strided(shape, _output_strides(a, b, shape))
    if a.is_contiguous() and b.is_contiguous() and (a.shape == b.shape or all(n > 1 for n in shape)):
        return _call(op, a, b, lazy)

    strides = _output_strides(a, b, shape)
    perm = sorted(range(len(shape)), key=strides.__getitem__, reverse=True)

    def permute(t):
        return t.reshape((1,) * (len(perm) - t.ndim) + t.shape).permute(perm)

    out = _call(op, permute(a), permute(b), lazy)
    # The custom op returns contiguous storage in physical order. A view also preserves
    # strides of size-one dimensions that a permute or reshape can canonicalize.
    return out.as_strided(shape, strides)


def _install(device_type, operators, table, lazy):
    def route(a, b, lazy_mode):
        if (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and a.device.type == device_type and a.device == b.device and a.dtype == b.dtype
                and a.dtype in operators and a.layout == b.layout == torch.strided
                and not a.is_neg() and not b.is_neg()):
            shape = torch.broadcast_shapes(a.shape, b.shape)
            # This TPC library uses signed 32-bit coordinates, including the packed high-rank path.
            if shape.numel() <= 2**31 - 1 and all(n <= 2**31 - 1 for n in shape):
                return _quotient(operators[a.dtype], a, b, shape, lazy_mode)
        return NotImplemented

    def backend(a, b):
        result = route(a, b, lazy)
        if result is not NotImplemented:
            return result
        # PyTorch's structured functional delegate invokes the original div.out kernel.
        return _DIV._op_dk(DispatchKey.CompositeExplicitAutogradNonFunctional, a, b)

    def decompose(a, b):
        return route(a, b, False)

    if table is not None and _DIV in table:
        raise RuntimeError("This bridge already provides a div.Tensor decomposition")
    undo_backend = override_kernels(device_type, [(_DIV, backend)])
    if table is None:
        return undo_backend
    table[_DIV] = decompose

    def undo_table():
        if table.get(_DIV) is decompose:
            del table[_DIV]

    return chain([undo_backend, undo_table])


def _specialize_recipes(recipe, operators):
    # Synapse 1.21.4 rejects this TPC kernel on the second shape in a dynamic recipe.
    # The bridge keeps its symbolic graph and caches concrete recipes for these partitions.
    targets = {*operators, *(op.overloadpacket for op in operators)}
    original = recipe.__init__

    @functools.wraps(original)
    def init(self, jit_ir, graph_module, *args, **kwargs):
        if kwargs.get("dynamic") and any(node.target in targets for node in graph_module.graph.nodes):
            kwargs["force_static_compile"] = True
        original(self, jit_ir, graph_module, *args, **kwargs)

    recipe.__init__ = init

    def undo():
        if recipe.__init__ is init:
            recipe.__init__ = original

    return _once(undo)


def install():
    """Install the optional tensor/tensor overload while preserving PyTorch's autograd rule."""
    if (os.environ.get(_FLAG) != "1" or os.environ.get(tpc.OPT_OUT) == "0"
            or torch.__version__.partition("+hpu_")[2].partition("-")[0] != "1.21.4"):
        return _once(lambda: None)

    from habana_frameworks.torch.utils import _experimental_C
    chip = _experimental_C.get_device_type()
    kind = _experimental_C.synDeviceType
    first_gen = chip == int(kind.synDeviceGaudi)
    lazy = tpc.lazy_mode()
    if not (chip == int(kind.synDeviceGaudi2) or (first_gen and lazy)):
        return _once(lambda: None)
    if not _KERNEL.is_file():
        raise RuntimeError(f"The division kernel library is missing at {_KERNEL}")
    entries = (os.environ.get("GC_KERNEL_PATH") or tpc.DEFAULT_KERNELS).split(os.pathsep)
    if str(_KERNEL) not in entries:
        if tpc._initialized():
            raise RuntimeError("Set HPU_OPS_PRECISE_DIVISION=1 and call hpu_ops.enable() before the first HPU operation")
        os.environ["GC_KERNEL_PATH"] = os.pathsep.join([str(_KERNEL), *entries])
    _load(lazy)
    group = torch.ops.custom_op
    if first_gen:
        operators = {torch.bfloat16: group.hpu_ops_div_bf16_gaudi.default}
    else:
        operators = {torch.bfloat16: group.hpu_ops_div_bf16_gaudi2.default,
                     torch.float16: group.hpu_ops_div_f16_gaudi2.default}
    if lazy:
        return _install("hpu", operators, None, True)
    from .habana_patch import _backend_decompositions
    table = _backend_decompositions()
    if table is None:
        raise RuntimeError("The requested division fix requires Habana's 1.21.4 decomposition table")
    from habana_frameworks.torch.dynamo.compile_backend.recipe_compiler import HabanaGraphModule
    undo = _install("hpu", operators, table, False)
    try:
        return chain([undo, _specialize_recipes(HabanaGraphModule, tuple(operators.values()))])
    except Exception:
        undo()
        raise
