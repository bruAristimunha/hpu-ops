"""Patches for Habana backend bugs that cannot be reached from the dispatcher.

- ``recipe_compiler.get_input_symbolic`` (#63, dynamic compile only) indexes
  ``input_node.meta["output_strides"]`` on every placeholder, but
  ``fill_propagated_tensor_metadata_to_node`` returns early on ``get_attr`` nodes without
  setting it, and ``fuse_partitions`` promotes such a node (a lifted ``_tensor_constant``)
  to a partition placeholder: dynamic-compiled inference then dies with
  ``KeyError: 'output_strides'`` (TensorCSPNet/GyroAtt, repro/habana_inference_output_strides.py).
  The wrapper below fills the missing entries from the placeholder's fake value - exactly
  what the helper would have written for a non-``get_attr`` node - before the vendor
  function reads them. It changes no strides the vendor computed itself.
- ``hpu_backend_decompositions_common`` (#121): Habana's ``hpu_backend`` decomposes
  ``aten.unfold.default`` (via PyTorch's builtin decomp) and ``aten.diagonal.default``
  (custom decomp) into ``self.as_strided(...)`` using PyTorch's storage strides/offset.
  Inside Synapse, upstream view ops (``transpose``, ``permute``, ``slice``, ``narrow``,
  a prior ``unfold``) materialize dense logical buffers, so Synapse's ``strided_view``
  reads the dense buffer with PyTorch's pre-materialization strides/offset: non-contiguous
  inputs silently scramble output elements (``rel_l2 = 1.414, cos ~ 0``) or crash with
  ``synNodeCreateWithId failed for node: strided_view with synStatus 1`` (slice/narrow/offset).
  Cloning non-contiguous or non-zero-offset HPU inputs to a contiguous zero-offset base
  inside those decompositions fixes compiled forward, backward, in-place functionalization,
  ``no_grad``, ``inference_mode``, and dynamic shapes while leaving contiguous zero-offset
  inputs zero-overhead.
- Compiled inference on BrainModule retains ``aten.glu.default`` after Conv1d. Synapse rejects
  the recipe for a channel-axis split. The compiler table uses the same channel gate as the
  autograd and lazy paths for supported three-dimensional tensors.
"""
import functools
import operator
from collections import defaultdict

import torch
import torch.utils._pytree as pytree

from . import composite, tpc, wide
from ._dispatch import _STATE, _once, count, static

_PATCHED = False
_AS_STRIDED_DECOMP_OPS = (
    (torch.ops.aten.unfold.default, "unfold_decomp"),
    (torch.ops.aten.diagonal.default, "diagonal_decomp"),
)

_CONV2D = (torch.conv2d, torch.ops.aten.conv2d, torch.ops.aten.conv2d.default, torch.ops.aten.conv2d.padding)
_CONVOLUTION = (torch.convolution, torch._convolution, torch.ops.aten.convolution,
                torch.ops.aten.convolution.default, torch.ops.aten._convolution,
                torch.ops.aten._convolution.default, torch.ops.aten._convolution.deprecated)


_SDPA = (torch.nn.functional.scaled_dot_product_attention, torch.ops.aten.scaled_dot_product_attention,
         torch.ops.aten.scaled_dot_product_attention.default)


def _example_value(node):
    if isinstance(node, torch.fx.Node):
        return node.meta.get("example_value", node.meta.get("val"))
    return None


def _has_dynamic_conv2d(graph, device_type):
    """Whether a batched, non-transposed 2-D convolution has a symbolic batch size."""
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        if node.target in _CONVOLUTION:
            transposed = node.args[6] if len(node.args) > 6 else node.kwargs.get("transposed")
            if transposed is not False:
                continue
        elif node.target not in _CONV2D:
            continue
        input_node = node.args[0] if node.args else node.kwargs.get("input")
        value = _example_value(input_node)
        if (isinstance(value, torch.Tensor) and value.device.type == device_type and value.ndim == 4
                and isinstance(value.shape[0], torch.SymInt)):
            return True
    return False


def _attention_nodes(graph):
    """AOTAutograd inlines activation-checkpoint bodies into the surrounding training graph."""
    checkpoint = getattr(torch.ops.higher_order, "tag_activation_checkpoint", None)
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        if node.target in _SDPA:
            yield node
        elif node.target is checkpoint:
            body = node.args[0]
            if isinstance(body, torch.fx.Node) and body.op == "get_attr":
                module = graph.owning_module.get_submodule(body.target)
                if isinstance(module, torch.fx.GraphModule):
                    yield from _attention_nodes(module.graph)


def _needs_static_sdpa_recipes(graph, device_type, *, include_stacked):
    """Gaudi2 1.21.4 miscompiles mixed math/fused backward and stacked fused backward at a symbolic batch."""
    if not _STATE.get("vendor_fused_attention"):
        return False
    learned = fused = False
    fused_backwards = 0
    for node in _attention_nodes(graph):
        query = _example_value(node.args[0] if node.args else node.kwargs.get("query"))
        result = _example_value(node)
        if (not isinstance(query, torch.Tensor) or query.device.type != device_type or query.ndim < 3
                or not isinstance(query.shape[0], torch.SymInt) or not isinstance(result, torch.Tensor)):
            continue
        mask = _example_value(node.args[3] if len(node.args) > 3 else node.kwargs.get("attn_mask"))
        if result.requires_grad and composite._learned_sdpa_mask(mask, device_type):
            learned = True  # AOTAutograd traces this call through ATen's math implementation.
        else:
            fused = True  # Still fused when the learned mask is the graph's only differentiable input.
            fused_backwards += int(result.requires_grad)
        if (learned and fused) or (include_stacked and fused_backwards >= 2):
            return True
    return False


def patch_mixed_sdpa_recipes(name="hpu_backend", device_type="hpu"):
    """Protect the registered backend when the learned-mask tracing shim introduces mixed attention paths."""
    if torch.__version__.partition("+hpu_")[2].partition("-")[0] != "1.21.4":
        return _once(lambda: None)
    from torch._dynamo.backends import registry

    original = registry.lookup_backend(name)

    @functools.wraps(original)
    def backend(graph_module, example_inputs, **kwargs):
        options = kwargs.get("options") or {}
        if (not options.get("force_static_compile") and any(
                _needs_static_sdpa_recipes(module.graph, device_type, include_stacked=False)
                for module in graph_module.modules() if isinstance(module, torch.fx.GraphModule)) and tpc._gaudi2()):
            kwargs["options"] = {**options, "force_static_compile": True}
        return original(graph_module, example_inputs, **kwargs)

    registry._COMPILER_FNS[name] = backend

    def undo():
        if registry._COMPILER_FNS.get(name) is backend:
            registry._COMPILER_FNS[name] = original

    return _once(undo)


def _compile_dynamic_graph(graph_module, example_inputs, *, device_type="hpu"):
    from torch._dynamo.backends.registry import lookup_backend

    backend = lookup_backend("hpu_backend")
    # Dynamo stores higher-order op bodies (e.g. activation checkpointing) as FX submodules.
    if any(_has_dynamic_conv2d(module.graph, device_type)
           or _needs_static_sdpa_recipes(module.graph, device_type, include_stacked=True)
           for module in graph_module.modules() if isinstance(module, torch.fx.GraphModule)):
        return backend(graph_module, example_inputs, options={"force_static_compile": True})
    return backend(graph_module, example_inputs)


def dynamic_compile_backend():
    """On Gaudi2 bridge 1.21.4, specialize recipes for symbolic-batch Conv2d and affected SDPA backward graphs (#42).

    Dynamo keeps its symbolic graph. The bridge captures the option in each recipe module
    and caches its static recipes by input shape. Other graphs keep the bridge defaults.
    """
    from . import tpc

    bridge_version = torch.__version__.partition("+hpu_")[2].partition("-")[0]
    if bridge_version == "1.21.4" and not tpc.lazy_mode() and tpc._gaudi2():
        return _compile_dynamic_graph
    return "hpu_backend"


def fill_missing_output_strides(graph_module):
    """Fill ``meta["output_strides"]`` on placeholders that lack it, from ``meta["val"]``.
    Returns the number filled."""
    filled = 0
    for node in graph_module.graph.nodes:
        if node.op == "placeholder" and "output_strides" not in node.meta:
            leaves = [t for t in pytree.tree_leaves(node.meta.get("val"))
                      if isinstance(t, torch.Tensor)]
            if leaves:
                node.meta["output_strides"] = [tuple(t.stride()) for t in leaves]
                filled += 1
    return filled


def patch_recipe_compiler():
    """Wrap Habana's ``get_input_symbolic`` with ``fill_missing_output_strides``.
    Idempotent; a no-op off a Habana stack. Returns True when the wrapper is in place."""
    global _PATCHED
    if _PATCHED:
        return True
    try:
        from habana_frameworks.torch.dynamo.compile_backend import recipe_compiler
    except ImportError:
        return False
    original = recipe_compiler.get_input_symbolic
    if getattr(original, "_hpu_ops_strides_patch", False):
        _PATCHED = True
        return True

    def get_input_symbolic(graph_module, inputs):
        fill_missing_output_strides(graph_module)
        return original(graph_module, inputs)

    get_input_symbolic._hpu_ops_strides_patch = True
    recipe_compiler.get_input_symbolic = get_input_symbolic
    _PATCHED = True
    return True


def _needs_contiguous_base(tensor):
    try:
        return not tensor.is_contiguous() or tensor.storage_offset() != 0
    except Exception:  # noqa: BLE001  (unbacked SymInt guard: materialize conservatively)
        return True


def wrap_as_strided_decomp(original, name, device_type="hpu"):
    """Wrap an ``as_strided``-based decomposition so non-contiguous or non-zero-offset tensors
    on ``device_type`` are cloned to a contiguous, zero-offset base before ``as_strided``."""

    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        if (isinstance(self, torch.Tensor) and self.device.type == device_type
                and _needs_contiguous_base(self)):
            count(name)
            self = self.clone(memory_format=torch.contiguous_format)
        return original(self, *args, **kwargs)

    wrapped._hpu_ops_as_strided_patch = True
    return wrapped


def _pad_overlapping_unfold(original, device_type):
    """Keep an equal-element leading-axis window distinct from a dense reshape in the Gaudi2 compiler."""

    @functools.wraps(original)
    def unfold(self, dimension, size, step):
        ndim = self.ndim
        if (self.device.type == device_type and self.layout == torch.strided and ndim
                and dimension in (0, -ndim) and 0 < step < size <= self.shape[0]
                and self.dtype in (torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64)
                and tpc._gaudi2()):
            windows = (self.shape[0] - size) // step + 1
            if windows > 1 and windows * size == self.shape[0]:
                # The compiler can replace this overlapping view by a dense reshape when the sizes match.
                # One spare leading slice gives the view a distinct element count. Retain the original windows.
                count("unfold_equal_size_compile")
                padded = torch.cat((self, self[:1]), dim=0)
                return original(padded, dimension, size, step).narrow(0, 0, windows)
        return original(self, dimension, size, step)

    return unfold


def _backend_decompositions():
    try:
        from habana_frameworks.torch.dynamo.compile_backend import decomposition
    except ImportError:
        return None
    table = getattr(decomposition, "hpu_backend_decompositions_common", None)
    return table if isinstance(table, dict) else None


def patch_as_strided_decompositions(table=None, device_type="hpu"):
    """Patch Habana's ``as_strided``-based compile decompositions (``aten.unfold.default`` and
    ``aten.diagonal.default``) in place so non-contiguous or offset inputs are materialized
    before ``as_strided`` (#121).

    Returns an idempotent undo callable. When ``table`` is omitted, patches Habana's
    ``hpu_backend_decompositions_common`` in place (a no-op off a Habana stack).
    """
    if table is None:
        table = _backend_decompositions()
        if table is None:
            return _once(lambda: None)

    originals = {}
    installed = {}
    for op, name in _AS_STRIDED_DECOMP_OPS:
        fn = table.get(op)
        if fn is None or getattr(fn, "_hpu_ops_as_strided_patch", False):
            continue
        wrapped = wrap_as_strided_decomp(fn, name, device_type=device_type)
        if (op == torch.ops.aten.unfold.default
                and torch.__version__.partition("+hpu_")[2].partition("-")[0] == "1.21.4"):
            wrapped = _pad_overlapping_unfold(wrapped, device_type)
        originals[op] = fn
        installed[op] = wrapped
        table[op] = wrapped

    def undo():
        for op, fn in originals.items():
            if table.get(op) is installed[op]:
                table[op] = fn

    return _once(undo)


def patch_unfold_backward(table=None, device_type="hpu"):
    """Repair Gaudi2 1.21.4 compiled unfold gradients with first-axis or equal-size overlapping windows."""
    if torch.__version__.partition("+hpu_")[2].partition("-")[0] != "1.21.4":
        return _once(lambda: None)
    if table is None:
        table = _backend_decompositions()
    op = torch.ops.aten.unfold_backward.default
    original = table.get(op) if table is not None else None
    if original is None or getattr(original, "_hpu_ops_unfold_backward", False):
        return _once(lambda: None)

    @functools.wraps(original)
    def unfold_backward(grad, input_size, dimension, size, step):
        ndim = len(input_size)
        if (grad.device.type == device_type and grad.layout == torch.strided
                and grad.dtype in (torch.float32, torch.float16, torch.bfloat16) and tpc._gaudi2()
                and -ndim <= dimension < ndim and grad.ndim == ndim + 1 and step > 0 and size > 0):
            axis = dimension % ndim
            length = input_size[axis]
            windows = (length - size) // step + 1
            if (size <= length <= torch.iinfo(torch.int32).max
                    and (axis == 0 or (step < size and windows > 1 and windows * size == length))):
                # Flattening an unfolded arange can erase overlap when its element count equals the base's.
                # The bridge's accumulating _unsafe_index_put also fails to compile on the leading axis.
                starts = torch.arange(windows, dtype=torch.int32, device=grad.device) * step
                offsets = torch.arange(size, dtype=torch.int32, device=grad.device)
                indices = (starts[:, None] + offsets).reshape(-1).long()
                values = grad.movedim(-1, axis + 1).flatten(axis, axis + 1)
                count("unfold_backward_compile")
                return grad.new_zeros(input_size).index_add(axis, indices, values)
        return original(grad, input_size, dimension, size, step)

    unfold_backward._hpu_ops_unfold_backward = True
    table[op] = unfold_backward

    def undo():
        if table.get(op) is unfold_backward:
            table[op] = original

    return _once(undo)


def patch_diagonal_backward(table=None, device_type="hpu"):
    """Materialize the adjoint of a trailing square diagonal on Gaudi2 bridge 1.21.4."""
    if torch.__version__.partition("+hpu_")[2].partition("-")[0] != "1.21.4":
        return _once(lambda: None)
    if table is None:
        table = _backend_decompositions()
    op = torch.ops.aten.diagonal_backward.default
    if table is None or op in table:
        return _once(lambda: None)

    def diagonal_backward(grad_output, input_sizes, offset, dim1, dim2):
        rank = len(input_sizes)
        if (grad_output.device.type != device_type or grad_output.layout != torch.strided
                or grad_output.dtype not in (torch.float32, torch.bfloat16, torch.float16)
                or rank < 2 or dim1 not in (-2, rank - 2) or dim2 not in (-1, rank - 1)
                or not static(offset, *input_sizes, *grad_output.shape) or offset != 0
                or input_sizes[-2] != input_sizes[-1] or tuple(grad_output.shape) != tuple(input_sizes[:-1])
                or not tpc._gaudi2()):
            return NotImplemented
        # Native diagonal_backward can corrupt the preceding layers' gradients during
        # compiled covariance normalization. Selection keeps off-diagonal elements zero.
        count("diagonal_backward_compile")
        mask = torch.eye(input_sizes[-1], dtype=torch.bool, device=grad_output.device)
        return torch.where(mask, grad_output.unsqueeze(-1), 0)

    table[op] = diagonal_backward

    def undo():
        if table.get(op) is diagonal_backward:
            del table[op]

    return _once(undo)


def patch_channel_glu_decomposition(table=None, device_type="hpu"):
    """Fill Habana's missing channel GLU decomposition for compiled inference on Conv1d outputs."""
    from .composite import glu

    if table is None:
        table = _backend_decompositions()
    op = torch.ops.aten.glu.default
    if table is None or op in table:
        return _once(lambda: None)

    def channel_glu(self, dim=-1):
        if (self.device.type == device_type and self.layout == torch.strided and self.ndim == 3
                and dim in (1, -2) and self.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and static(self.shape[1]) and self.shape[1] % 2 == 0):
            count("glu_compile")
            return glu(self, dim)
        return NotImplemented  # let the tracer retain the native op and its argument checks

    table[op] = channel_glu

    def undo():
        if table.get(op) is channel_glu:
            del table[op]

    return _once(undo)


def patch_tanh_gelu(table=None, device_type="hpu", dtypes=(torch.float16, torch.bfloat16)):
    """Trace 16-bit tanh GELU and its backward into float32 device recipes on Gaudi2 1.21.4."""
    if torch.__version__.partition("+hpu_")[2].partition("-")[0] != "1.21.4":
        return _once(lambda: None)
    if table is None:
        table = _backend_decompositions()
    forward = torch.ops.aten.gelu.default
    backward = torch.ops.aten.gelu_backward.default
    if table is None or forward in table or backward in table:
        return _once(lambda: None)

    def takes(input, approximate):
        return (approximate == "tanh" and input.dtype in dtypes and input.device.type == device_type
                and input.layout == torch.strided and tpc._gaudi2())

    def gelu(input, *, approximate="none"):
        if not takes(input, approximate):
            return NotImplemented
        count("gelu_tanh_fp16" if input.dtype == torch.float16 else "gelu_tanh_bf16")
        return forward(input.float(), approximate=approximate).to(input.dtype)

    def gelu_backward(grad_output, input, *, approximate="none"):
        if grad_output.dtype != input.dtype or grad_output.layout != torch.strided or not takes(input, approximate):
            return NotImplemented
        count("gelu_tanh_fp16_backward" if input.dtype == torch.float16 else "gelu_tanh_bf16_backward")
        return backward(grad_output.float(), input.float(), approximate=approximate).to(input.dtype)

    replacements = {forward: gelu, backward: gelu_backward}
    table.update(replacements)

    def undo():
        for op, fn in replacements.items():
            if table.get(op) is fn:
                del table[op]

    return _once(undo)


def patch_bf16_tanh_gelu(table=None, device_type="hpu"):
    """Install only the compiled bfloat16 tanh GELU path."""
    return patch_tanh_gelu(table, device_type, dtypes=(torch.bfloat16,))


def _interpolated_flip_axes(node, tensor, device_type):
    """Return the validated PyTorch axes of a dense rank-three flip, or an empty tuple."""
    dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dims")
    value = _example_value(tensor)
    result = _example_value(node)
    if (not isinstance(value, torch.Tensor) or value.device.type != device_type or value.ndim != 3
            or value.dtype not in (torch.float32, torch.bfloat16)
            or not isinstance(result, torch.Tensor) or not result.is_contiguous()
            or not isinstance(dims, (tuple, list)) or not all(isinstance(d, int) and -3 <= d < 3 for d in dims)):
        return ()
    axes = tuple(d % 3 for d in dims)
    # Linear resize can exchange the channel and time axes. Keep batch-only reversals native.
    if not any(axes) or len(set(axes)) != len(axes):
        return ()
    sizes = tuple(value.shape[d] for d in axes)
    return axes if static(*sizes) and all(0 < n < 2**31 for n in sizes) else ()


def rewrite_interpolated_flips(module, propagate, device_type="hpu"):
    """Keep logical channel and time reversals in a static native linear-resize recipe."""
    aten = torch.ops.aten
    graph = module.graph
    if not any(n.target in (aten.upsample_linear1d.default, aten.upsample_linear1d_backward.default) for n in graph.nodes):
        return 0
    indices = {}
    changed = 0
    for node in list(graph.nodes):
        if node.target != aten.flip.default:
            continue
        source = node.args[0] if node.args else node.kwargs.get("self")
        axes = _interpolated_flip_axes(node, source, device_type)
        if not axes:
            continue
        value = _example_value(source)
        with graph.inserting_before(node):
            for axis in axes:
                width = value.shape[axis]
                key = (value.device, width)
                if key not in indices:
                    index = graph.call_function(aten.arange.start_step, (width - 1, -1, -1),
                                                {"device": value.device, "dtype": torch.int64})
                    propagate(value.new_empty((width,), dtype=torch.int64), index)
                    indices[key] = index
                args = (source, axis, indices[key])
                if axis == axes[-1]:
                    node.target = aten.index_select.default
                    node.args = args
                    node.kwargs = {}
                else:
                    source = graph.call_function(aten.index_select.default, args)
                    propagate(value.new_empty(value.shape), source)
        changed += 1
        count("interpolated_flip")
    if changed:
        graph.lint()
        module.recompile()
    return changed


def patch_interpolated_flips():
    """Gaudi2 bridge 1.21.4 can reverse the wrong logical axis in a fused linear-resize recipe."""
    torch_version, _, bridge = torch.__version__.partition("+hpu_")
    if torch_version != "2.6.0" or bridge.partition("-")[0] != "1.21.4" or tpc.lazy_mode():
        return _once(lambda: None)
    from habana_frameworks.torch.dynamo.compile_backend import passes
    from habana_frameworks.torch.dynamo.compile_backend._helpers.helpers import fill_propagated_tensor_metadata_to_node

    original = passes.pass_compile_clusters
    if getattr(original, "_hpu_ops_interpolated_flip", False):
        return _once(lambda: None)

    @functools.wraps(original)
    def compile_clusters(ctx):
        if not ctx.is_dynamic and tpc._gaudi2():
            for node in ctx.graph_module.graph.nodes:
                if node.op == "call_module":
                    module = ctx.graph_module.get_submodule(node.target)
                    if isinstance(module, torch.fx.GraphModule):
                        rewrite_interpolated_flips(module, fill_propagated_tensor_metadata_to_node)
        return original(ctx)

    compile_clusters._hpu_ops_interpolated_flip = True
    passes.pass_compile_clusters = compile_clusters

    def undo():
        if passes.pass_compile_clusters is compile_clusters:
            passes.pass_compile_clusters = original

    return _once(undo)


def _activated_pad_grad(node):
    """The derivative of the ELU or scale before SEANet's reflection-padded convolution."""
    aten = torch.ops.aten
    if node.target == aten.where.self:  # 1.21.4 decomposes ELU backward to where(negative, ..., grad * 1).
        node = node.args[2]
        if not isinstance(node, torch.fx.Node):
            return False
        if node.target == aten.reflection_pad1d_backward.default:
            return True
    return (node.target in (aten.elu_backward.default, aten.mul.Tensor, aten.mul.Scalar)
            and isinstance(node.args[0], torch.fx.Node)
            and node.args[0].target == aten.reflection_pad1d_backward.default)


def _seanet_shortcuts(partition):
    aten = torch.ops.aten
    siblings = defaultdict(list)
    for node in partition.nodes:
        if node.target != aten.convolution_backward.default:
            continue
        origin = node.meta.get("fwd_nn_module_stack", {}).values()
        if any(isinstance(cls, type) and cls.__name__ == "SEANetConv1d"
               and cls.__module__ == "braindecode.modules.seanet" for _, cls in origin):
            siblings[node.args[0]].append(node)
    for pair in siblings.values():
        if len(pair) != 2:
            continue
        for conv in pair:
            weight = conv.args[2].meta.get("val")
            # SEANet uses an ungrouped, stride-one pointwise convolution for this shortcut.
            if (not isinstance(weight, torch.Tensor) or weight.ndim != 3 or weight.shape[-1] != 1 or weight.shape[0] != weight.shape[1]
                    or conv.args[4:10] != ([1], [0], [1], False, [0], 1)):
                continue
            # The shortcut has only external inputs, so extracting it cannot introduce a partition cycle.
            outputs = list(conv.users)
            if (any(n in partition.nodes for n in conv.all_input_nodes)
                    or any(n.target is not operator.getitem or n not in partition.nodes for n in outputs)):
                continue
            dx = next((n for n in outputs if n.args[1] == 0), None)
            if dx is not None and any(add.target in (aten.add.Tensor, aten.add_.Tensor)
                                      and any(_activated_pad_grad(peer) for peer in add.all_input_nodes if peer is not dx)
                                      for add in dx.users if add in partition.nodes):
                yield [conv, *outputs]


def split_seanet_backward(ctx):
    """Give each matched shortcut its own compiled recipe after Habana has merged parallel paths."""
    from torch.fx.passes.infra.partitioner import Partition

    extra = []
    for part in ctx.current_partitions:
        for group in list(_seanet_shortcuts(part)):
            for node in group:
                part.remove_node(node)
            extra.append(group)
            count("seanet_backward_partition")
    if extra:
        next_id = 1 + max(p.id for p in ctx.current_partitions + ctx.current_partitions_non_mergeable)
        ctx.current_partitions.extend(Partition(next_id + i, nodes) for i, nodes in enumerate(extra))


def patch_seanet_backward():
    """Bridge 1.21.4 rejects the joined SEANet Conv1d backward on Gaudi2 (synStatus 26)."""
    if torch.__version__.partition("+hpu_")[2].partition("-")[0] != "1.21.4":
        return _once(lambda: None)
    from habana_frameworks.torch.dynamo.compile_backend import passes

    original = passes.pass_fuse_partitions
    if getattr(original, "_hpu_ops_seanet_patch", False):
        return _once(lambda: None)

    @functools.wraps(original)
    def fuse(ctx):
        if ctx.is_backward and not ctx.is_dynamic and tpc._gaudi2():
            split_seanet_backward(ctx)
        return original(ctx)

    fuse._hpu_ops_seanet_patch = True
    passes.pass_fuse_partitions = fuse

    def undo():
        if passes.pass_fuse_partitions is fuse:
            passes.pass_fuse_partitions = original

    return _once(undo)


def patch_float64_tangents(compilers=None, device_type="hpu"):
    """Materialize offset float64 tangents before bridge 1.21.4 runs the backward graph on Gaudi2."""
    if compilers is None:
        if torch.__version__.partition("+hpu_")[2].partition("-")[0] != "1.21.4" or tpc.lazy_mode():
            return _once(lambda: None)
        from habana_frameworks.torch.dynamo.compile_backend import compilers

    original = compilers.hpu_compiler_inner
    if getattr(original, "_hpu_ops_tangent_patch", False):
        return _once(lambda: None)

    @functools.wraps(original)
    def compile_inner(graph_module, example_inputs, is_training, is_backward):
        indices = []
        aliases = {}
        if is_backward and (device_type != "hpu" or tpc._gaudi2()):
            # AOT traces tangents with fresh storage. The same backward graph can receive a view
            # at a different offset on each call. Saved tensors and RNG state keep their storage.
            placeholders = (n for n in graph_module.graph.nodes if n.op == "placeholder")
            indices = [i for i, (node, value) in enumerate(zip(placeholders, example_inputs))
                       if node.name.startswith("tangents_") and isinstance(value, torch.Tensor)
                       and value.device.type == device_type and value.dtype == torch.float64
                       and any(user.op != "output" for user in node.users)]
            if indices:
                outputs = next(node for node in graph_module.graph.nodes if node.op == "output").args[0]
                for j, out in enumerate(outputs):
                    value = out.meta.get("val") if isinstance(out, torch.fx.Node) else None
                    if isinstance(value, torch.Tensor) and value.dtype == torch.float64:
                        for i in indices:
                            if torch._C._is_alias_of(value, example_inputs[i]):
                                aliases[j] = i
                                break
        compiled = original(graph_module, example_inputs, is_training, is_backward)
        if not indices:
            return compiled

        @functools.wraps(compiled)
        def run(args):
            # The boxed callable can clear args. Keep the original views for gradient outputs
            # that alias these inputs, including a gradient that is both returned and multiplied.
            originals = {i: args[i] for i in aliases.values()}
            for i in indices:
                args[i] = wide.readable_offset_view(args[i])
            changed = {i: (t, args[i]) for i, t in originals.items() if args[i] is not t}
            results = compiled(args)
            if not changed:
                return results
            restored = list(results)
            for j, i in aliases.items():
                if i not in changed:
                    continue
                source, materialized = changed[i]
                view = results[j]
                if view is materialized:
                    restored[j] = source
                elif torch._C._is_alias_of(view, materialized):
                    offset = source.storage_offset() + view.storage_offset() - materialized.storage_offset()
                    restored[j] = source.as_strided(view.shape, view.stride(), offset)
            return type(results)(restored)

        return run

    compile_inner._hpu_ops_tangent_patch = True
    compilers.hpu_compiler_inner = compile_inner

    def undo():
        if compilers.hpu_compiler_inner is compile_inner:
            compilers.hpu_compiler_inner = original

    return _once(undo)
