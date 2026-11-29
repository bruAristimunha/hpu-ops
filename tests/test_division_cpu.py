import pytest
import torch

from hpu_ops import division

DIV = torch.ops.aten.div.Tensor
DIV_MODE = torch.ops.aten.div.Tensor_mode


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_division_tensor_dispatch_and_undo(dtype):
    calls = []
    def exact(a, b):
        calls.append((a.shape, b.shape))
        assert a.is_contiguous() and b.is_contiguous()
        return DIV_MODE(a.double(), b.double(), rounding_mode=None).to(dtype)

    gen = torch.Generator().manual_seed(2243)
    x = torch.randn(3, 4, 7, generator=gen).to(dtype)
    y = torch.randn(3, 4, 7, generator=gen).to(dtype)
    cases = (
        (x, y), (x, y[:, :1]), (x.transpose(1, 2), y.transpose(1, 2)),
        (x[:, 1:, 1:], y[:, 1:, 1:]), (x[:, :0], y[:, :1]),
        (x.reshape(1, 3, 1, 4, 1, 7), y.reshape(1, 3, 1, 4, 1, 7)),
        (x.as_strided((2, 1, 2), (2, 8, 1)), y.as_strided((2, 1, 1), (2, 4, 1))),
        (x.as_strided((2, 5), (5, 1)), y.as_strided((1, 2, 5), (10, 10, 1))),
        (x.as_strided((1, 3, 0), (1, 1, 24)), y.as_strided((0, 3, 0), (4, 4, 48))),
    )
    expected = [a / b for a, b in cases]
    table = {}
    undo = division._install("cpu", {dtype: exact}, table, False)
    try:
        for (a, b), ref in zip(cases, expected):
            result = a / b
            assert torch.equal(result, ref)
            assert result.stride() == ref.stride()
            assert table[DIV](a, b).stride() == ref.stride()
        # Empty layouts can be constructed directly from their metadata.
        assert len(calls) == 2 * sum(ref.numel() != 0 for ref in expected)
        before_fallback = len(calls)
        assert table[DIV](x.float(), y.float()) is NotImplemented
        assert table[DIV](x, y.double()) is NotImplemented
        assert torch.equal(x.float() / y.float(), DIV_MODE(x.float(), y.float(), rounding_mode=None))
        assert len(calls) == before_fallback
        with pytest.raises(RuntimeError):
            x / y[:, :2]
    finally:
        undo()
        undo()
    assert DIV not in table
    n = len(calls)
    torch.div(x, y)
    assert len(calls) == n


def test_existing_decomposition_keeps_ownership():
    sentinel = object()
    table = {DIV: sentinel}
    with pytest.raises(RuntimeError, match="already provides"):
        division._install("cpu", {}, table, False)
    assert table[DIV] is sentinel


def test_reduced_division_preserves_autograd():
    x = torch.tensor([[1.5, 2.0], [0.75, 1.25]], dtype=torch.float16, requires_grad=True)
    y = torch.tensor([[1.25], [3.0]], dtype=torch.float16, requires_grad=True)
    dy = torch.tensor([[1.0, 3.0], [-2.0, 0.3]], dtype=torch.float16)
    fresh = lambda: torch.autograd.grad(x / y, (x, y), dy)
    expected = fresh()
    undo = division._install("cpu", {torch.float16: lambda a, b: DIV_MODE(a.float(), b.float(), rounding_mode=None).half()}, None, False)
    try:
        for actual, ref in zip(fresh(), expected):
            assert torch.equal(actual, ref)
    finally:
        undo()


def test_division_preserves_other_recipe_partitions():
    op = torch.ops.aten.div.Tensor

    class Recipe:
        def __init__(self, jit_ir, module, *, dynamic, force_static_compile=False):
            self.force_static = force_static_compile

    def graph(target):
        nodes = torch.fx.Graph()
        a, b = (nodes.placeholder(name) for name in ("a", "b"))
        nodes.output(nodes.call_function(target, (a, b)))
        return torch.fx.GraphModule({}, nodes)

    div_graph = graph(op)
    unrelated = graph(torch.ops.aten.mul.Tensor)
    original = Recipe.__init__
    undo = division._specialize_recipes(Recipe, (op,))
    try:
        assert Recipe(None, div_graph, dynamic=True).force_static
        assert not Recipe(None, div_graph, dynamic=False).force_static
        assert not Recipe(None, unrelated, dynamic=True).force_static
    finally:
        undo()
    assert Recipe.__init__ is original
