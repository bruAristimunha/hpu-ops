"""Exercise the ATen graphs seen by the Gaudi2 recipe compiler, including its independent backward graph."""
import pytest
import torch
from torch.fx import Graph, GraphModule, Interpreter

from hpu_ops.habana_patch import rewrite_interpolated_flips


def propagate(value, node):
    node.meta["val"] = value


class RecordValues(Interpreter):
    def run_node(self, node):
        result = super().run_node(node)
        propagate(result, node)
        return result


def recipe(backward, axes, active=True):
    aten = torch.ops.aten
    graph = Graph()
    x = graph.placeholder("x")
    if backward:
        left = graph.call_function(aten.slice.Tensor, (x, 2, 0, 30))
        right = graph.call_function(aten.slice.Tensor, (x, 2, 30, 60))
        reverse = graph.call_function(aten.flip.default, (right, axes))
        joined = graph.call_function(aten.cat.default, ([left, reverse], 0))
        result = graph.call_function(aten.upsample_linear1d_backward.default,
                                     (joined, [30], [8, 5, 15], False, 2.0)) if active else joined
        shape = (4, 5, 60)
    else:
        source = graph.call_function(aten.upsample_linear1d.default, (x, [30], False, 2.0)) if active else x
        left = graph.call_function(aten.slice.Tensor, (source, 0, 0, 4))
        right = graph.call_function(aten.slice.Tensor, (source, 0, 4, 8))
        reverse = graph.call_function(aten.flip.default, (right, axes))
        result = graph.call_function(aten.cat.default, ([left, reverse], -1))
        shape = (8, 5, 15)
    graph.output(result)
    return GraphModule({}, graph), shape


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("axes", [[-1], [1], [-2, -1], [0, 2], [0], []])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_preserves_values_in_forward_and_backward_recipes(backward, axes, dtype):
    module, shape = recipe(backward, axes)
    x = torch.randn(shape, dtype=dtype)
    expected = RecordValues(module).run(x)
    needs_fix = any(axis % 3 in (1, 2) for axis in axes)
    assert rewrite_interpolated_flips(module, propagate, "cpu") == int(needs_fix)
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
    assert rewrite_interpolated_flips(module, propagate, "cpu") == 0


@pytest.mark.parametrize("absent", ["resize", "supported_dtype", "matching_device", "contiguous_output"])
def test_preserves_unaffected_native_flip(absent):
    module, shape = recipe(False, [-1], active=absent != "resize")
    x = torch.randn(shape, dtype=torch.float64 if absent == "supported_dtype" else torch.float32)
    RecordValues(module).run(x)
    flip = next(n for n in module.graph.nodes if n.target == torch.ops.aten.flip.default)
    if absent == "contiguous_output":
        value = flip.meta["val"]
        flip.meta["val"] = value.transpose(1, 2).contiguous().transpose(1, 2)
    assert rewrite_interpolated_flips(module, propagate, "hpu" if absent == "matching_device" else "cpu") == 0
    assert flip.target == torch.ops.aten.flip.default


def test_keyword_arguments_keep_the_operator_schema():
    module, shape = recipe(False, [-1])
    flip = next(n for n in module.graph.nodes if n.target == torch.ops.aten.flip.default)
    source, dims = flip.args
    flip.args = ()
    flip.kwargs = {"self": source, "dims": dims}
    module.recompile()
    x = torch.randn(shape)
    expected = RecordValues(module).run(x)
    assert rewrite_interpolated_flips(module, propagate, "cpu") == 1
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
