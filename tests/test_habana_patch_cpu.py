"""The vendor backend patches (#63 output_strides, #121 as_strided decompositions) on CPU."""
import pytest
import torch
from functorch.compile import make_boxed_func
from torch._decomp import get_decompositions
from torch._dynamo.backends.common import aot_autograd

import hpu_ops
from hpu_ops import habana_patch


class _M(torch.nn.Module):
    def forward(self, x, y):
        return x @ y


def _graph_with_missing():
    gm = torch.fx.symbolic_trace(_M())
    nodes = list(gm.graph.nodes)
    ph = [n for n in nodes if n.op == "placeholder"]
    ph[0].meta["val"] = torch.randn(4, 4).t()  # non-contiguous fake value
    ph[1].meta["val"] = torch.randn(4, 4)
    ph[1].meta["output_strides"] = [(999,)]  # vendor-computed: must not be touched
    return gm, ph


def test_fills_only_missing_from_fake_value():
    gm, ph = _graph_with_missing()
    assert habana_patch.fill_missing_output_strides(gm) == 1
    assert ph[0].meta["output_strides"] == [tuple(ph[0].meta["val"].stride())]
    assert ph[1].meta["output_strides"] == [(999,)]


def test_no_fake_value_no_fill():
    gm = torch.fx.symbolic_trace(_M())
    assert habana_patch.fill_missing_output_strides(gm) == 0


def test_patch_recipe_compiler_noop_off_habana():
    assert habana_patch.patch_recipe_compiler() is False  # no habana_frameworks here


def _as_strided_table():
    aten = torch.ops.aten
    return get_decompositions([aten.unfold.default, aten.diagonal.default])


def _compile_with_table(fn, table, nodes, **options):
    def record(gm, example_inputs):
        nodes.extend(n for n in gm.graph.nodes if n.op == "call_function")
        return make_boxed_func(gm.forward)

    torch._dynamo.reset()
    backend = aot_autograd(fw_compiler=record, bw_compiler=record, decompositions=table)
    return torch.compile(fn, backend=backend, **options)


def _op_names(nodes):
    return [str(n.target) for n in nodes]


@pytest.mark.parametrize("shape,dim,size,step", [((2, 3, 1000), -1, 200, 180), ((13, 2, 3), 0, 4, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_compiled_unfold_backward_uses_window_indices(monkeypatch, shape, dim, size, step, dtype):
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-3")
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: True)
    op = torch.ops.aten.unfold_backward.default
    table = get_decompositions([op])
    undo = habana_patch.patch_unfold_backward(table, device_type="cpu")
    gen = torch.Generator().manual_seed(12)
    x = torch.randn(shape, generator=gen).to(dtype).requires_grad_()

    def weighted_patches(t):
        return t.unfold(dim, size, step).square().sum(-1)

    nodes = []
    ref = weighted_patches(x)
    upstream = torch.randn(ref.shape, generator=gen).to(dtype)
    reference_grad, = torch.autograd.grad(ref, x, upstream)
    try:
        compiled = _compile_with_table(weighted_patches, table, nodes, fullgraph=True)
        out = compiled(x)
        grad, = torch.autograd.grad(out, x, upstream)
    finally:
        undo()
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(grad, reference_grad, atol=0, rtol=0)
    assert "aten.index_add.default" in _op_names(nodes)
    assert "aten._unsafe_index_put.default" not in _op_names(nodes)


def test_compiled_unfold_backward_scope_and_undo(monkeypatch):
    op = torch.ops.aten.unfold_backward.default
    native = object()
    table = {op: lambda *args: native}
    original = table[op]
    args = (torch.ones(2, 3, 5, 200), (2, 3, 1000), -1, 200, 180)
    monkeypatch.setattr(torch, "__version__", "2.8.0+hpu_1.23.0-1")
    habana_patch.patch_unfold_backward(table, device_type="cpu")()
    assert table[op] is original
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-3")
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: True)
    undo = habana_patch.patch_unfold_backward(table, device_type="cpu")
    nested_undo = habana_patch.patch_unfold_backward(table, device_type="cpu")
    nested_undo()
    patched = table[op]
    expected = op(*args)
    assert patched is not original
    torch.testing.assert_close(patched(*args), expected, rtol=0, atol=0)
    for unchanged in [(args[0].double(), *args[1:]), (args[0].to("meta"), *args[1:]),
                      (torch.ones(2, 3, 5, 200), (2, 3, 1000), -1, 200, 200),
                      (torch.ones(2, 3, 4, 4), (2, 3, 13), -1, 4, 3),
                      (torch.ones(2, 1, 4), (2, 4), 1, 4, 3),
                      (torch.empty(0, 0, 4), (2 ** 31, 0), 0, 4, 3),
                      (torch.empty(1), (), 0, 1, 1), (args[0], args[1], 5, 200, 180)]:
        assert patched(*unchanged) is native
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: False)
    assert patched(*args) is native
    undo()
    assert table[op] is original
    other = lambda *args: None
    undo = habana_patch.patch_unfold_backward(table, device_type="cpu")
    table[op] = other
    undo()
    assert table[op] is other


@pytest.mark.parametrize("layout", ["dense", "offset", "transpose"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64])
def test_compiled_equal_size_unfold_preserves_overlapping_values(monkeypatch, layout, dtype):
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-3")
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: True)
    table = _as_strided_table()
    undo = habana_patch.patch_as_strided_decompositions(table, device_type="cpu")
    x = torch.arange(48, dtype=dtype).reshape(8, 2, 3)
    if layout == "offset":
        x = torch.arange(51, dtype=dtype)[3:].reshape(8, 2, 3)
    elif layout == "transpose":
        x = x.reshape(2, 3, 8).movedim(-1, 0)

    def patches(a):
        window = a.unfold(-a.ndim, 4, 3)
        return window, window.flatten(), window.float().square()

    nodes = []
    try:
        result = _compile_with_table(patches, table, nodes, fullgraph=True)(x)
        expected = patches(x)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert torch._C._is_alias_of(result[0], x)
        assert result[0].stride() == expected[0].stride()
        assert result[0].storage_offset() == expected[0].storage_offset()
        result[0][1, 0, 0, 0] += 3
        assert result[0][0, 0, 0, 3] == x[3, 0, 0]
        assert "aten.cat.default" in _op_names(nodes)
    finally:
        undo()


def test_compiled_unfold_index_range_and_forward_patch_scope(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-3")
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: True)
    table = _as_strided_table()
    op = torch.ops.aten.unfold.default
    original = table[op]
    undo = habana_patch.patch_as_strided_decompositions(table, device_type="cpu")
    patched = table[op]
    habana_patch.patch_as_strided_decompositions(table, device_type="cpu")()
    assert table[op] is patched
    try:
        x = torch.arange(1000, dtype=torch.int32)
        nodes = []

        def flatten(a):
            return a.unfold(0, 200, 180).flatten()

        expected = flatten(x)
        actual = _compile_with_table(flatten, table, nodes, fullgraph=True)(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual[200].item() == 180
        assert "aten.cat.default" in _op_names(nodes)
        for x, dim, size, step in [(torch.ones(8), 0, 4, 4), (torch.ones(13), 0, 4, 3),
                                   (torch.ones(2, 8), 1, 4, 3), (torch.ones(4), 0, 4, 3),
                                   (torch.ones(8, dtype=torch.float64), 0, 4, 3)]:
            assert torch._C._is_alias_of(patched(x, dim, size, step), x)
        monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: False)
        x = torch.ones(8)
        assert torch._C._is_alias_of(patched(x, 0, 4, 3), x)
    finally:
        undo()
    assert table[op] is original


def test_patch_as_strided_decompositions_noop_off_habana():
    undo = habana_patch.patch_as_strided_decompositions()
    undo()
    undo()  # idempotent


def test_patch_as_strided_decompositions_idempotent_and_undoable():
    aten = torch.ops.aten
    table = _as_strided_table()
    orig_unfold = table[aten.unfold.default]
    orig_diag = table[aten.diagonal.default]

    undo1 = habana_patch.patch_as_strided_decompositions(table=table, device_type="cpu")
    patched_unfold = table[aten.unfold.default]
    patched_diag = table[aten.diagonal.default]
    assert patched_unfold is not orig_unfold
    assert patched_diag is not orig_diag

    # Second call is a no-op and its undo must not disturb the first install
    undo2 = habana_patch.patch_as_strided_decompositions(table=table, device_type="cpu")
    assert table[aten.unfold.default] is patched_unfold
    assert table[aten.diagonal.default] is patched_diag
    undo2()
    assert table[aten.unfold.default] is patched_unfold
    assert table[aten.diagonal.default] is patched_diag

    undo1()
    assert table[aten.unfold.default] is orig_unfold
    assert table[aten.diagonal.default] is orig_diag
    undo1()  # idempotent


def test_unfold_decomp_contiguous_zero_offset_stays_zero_copy():
    table = _as_strided_table()
    undo = habana_patch.patch_as_strided_decompositions(table=table, device_type="cpu")
    hpu_ops._STATE["calls"].clear()
    try:
        x = torch.randn(4, 32, 16)
        fn = lambda a: torch.nan_to_num(a.unfold(-1, 8, 8), nan=0.0)  # noqa: E731
        nodes = []
        cf = _compile_with_table(fn, table, nodes)
        got = cf(x)
        want = fn(x)
    finally:
        undo()
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert not hpu_ops._STATE["calls"]["unfold_decomp"]
    assert "aten.clone.default" not in _op_names(nodes), _op_names(nodes)
    assert "aten.as_strided.default" in _op_names(nodes)


def test_unfold_decomp_other_device_untouched():
    table = _as_strided_table()
    undo = habana_patch.patch_as_strided_decompositions(table=table, device_type="hpu")
    hpu_ops._STATE["calls"].clear()
    try:
        x = torch.randn(4, 32, 16)
        fn = lambda a: torch.nan_to_num(a.transpose(1, 2).unfold(-1, 8, 8), nan=0.0)  # noqa: E731
        nodes = []
        cf = _compile_with_table(fn, table, nodes)
        got = cf(x)
        want = fn(x)
    finally:
        undo()
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert not hpu_ops._STATE["calls"]["unfold_decomp"]
    assert "aten.clone.default" not in _op_names(nodes), _op_names(nodes)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name,fn", [
    ("trans_unfold_nonov_nan2num", lambda x: torch.nan_to_num(x.transpose(1, 2).unfold(-1, 8, 8), nan=0.0)),
    ("trans_unfold_ov_nan2num", lambda x: torch.nan_to_num(x.transpose(1, 2).unfold(-1, 8, 4), nan=0.0)),
    ("slice_step2_unfold", lambda x: torch.relu(x[:, ::2, :].unfold(1, 4, 2))),
    ("narrow_unfold", lambda x: torch.relu(x[:, :, :12].unfold(1, 8, 4))),
    ("offset_slice_unfold", lambda x: torch.relu(x[2:].unfold(-1, 8, 8))),
    ("unfold_twice", lambda x: torch.relu(x.unfold(1, 8, 8).unfold(2, 4, 4))),
    ("trans_diagonal", lambda x: torch.relu(x.transpose(1, 2).diagonal(0, 1, 2))),
    ("offset_diagonal", lambda x: torch.relu(x[2:].diagonal(0, 1, 2))),
])
def test_as_strided_decomps_clone_noncontig_and_match_eager(name, fn, dtype, dynamic):
    torch.manual_seed(0)
    x = torch.randn(6, 32, 16, dtype=dtype)
    x[0, 3, 2] = float("nan")
    x[1, 5, 4] = float("inf")
    x[2, 7, 6] = float("-inf")
    table = _as_strided_table()
    undo = habana_patch.patch_as_strided_decompositions(table=table, device_type="cpu")
    hpu_ops._STATE["calls"].clear()
    try:
        nodes = []
        cf = _compile_with_table(fn, table, nodes, dynamic=dynamic)
        want = fn(x)
        got = cf(x)
    finally:
        undo()
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)
    ops = _op_names(nodes)
    assert "aten.clone.default" in ops, f"{name}: expected clone before as_strided, got {ops}"
    assert "aten.as_strided.default" in ops
    expected_key = "diagonal_decomp" if "diagonal" in name else "unfold_decomp"
    assert hpu_ops._STATE["calls"][expected_key] >= 1


@pytest.mark.parametrize("step", [8, 4])
def test_unfold_decomp_grad_forward_and_backward(step):
    torch.manual_seed(0)
    x = torch.randn(4, 32, 16, dtype=torch.float64)
    fn = lambda a: torch.nan_to_num(a.transpose(1, 2).unfold(-1, 8, step), nan=0.0)  # noqa: E731
    table = _as_strided_table()
    undo = habana_patch.patch_as_strided_decompositions(table=table, device_type="cpu")
    try:
        nodes = []
        cf = _compile_with_table(fn, table, nodes)
        x_ref = x.clone().requires_grad_(True)
        y_ref = fn(x_ref)
        y_ref.square().sum().backward()

        x_got = x.clone().requires_grad_(True)
        y_got = cf(x_got)
        y_got.square().sum().backward()
    finally:
        undo()
    torch.testing.assert_close(y_got, y_ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=0, atol=1e-12)


def test_unfold_decomp_preserves_inplace_functionalization_and_leaf_view():
    torch.manual_seed(0)
    x = torch.randn(4, 32, 16)
    x[0, 2, 1] = float("nan")
    table = _as_strided_table()
    undo = habana_patch.patch_as_strided_decompositions(table=table, device_type="cpu")
    try:
        def inplace_fn(a):
            y = a.clone()
            y.transpose(1, 2).unfold(-1, 8, 8).nan_to_num_(nan=0.0)
            return y

        leaf_fn = lambda a: a.transpose(1, 2).unfold(-1, 8, 8)  # noqa: E731

        nodes_in, nodes_leaf = [], []
        cf_in = _compile_with_table(inplace_fn, table, nodes_in)
        cf_leaf = _compile_with_table(leaf_fn, table, nodes_leaf)
        got_in = cf_in(x)
        want_in = inplace_fn(x)
        got_leaf = cf_leaf(x)
        want_leaf = leaf_fn(x)
    finally:
        undo()
    torch.testing.assert_close(got_in, want_in, rtol=0, atol=0)
    torch.testing.assert_close(got_leaf, want_leaf, rtol=0, atol=0, equal_nan=True)
    assert got_leaf.data_ptr() == x.data_ptr()


@pytest.mark.parametrize("ctx", [torch.no_grad, torch.inference_mode])
def test_unfold_decomp_no_grad_and_inference_mode(ctx):
    torch.manual_seed(0)
    x = torch.randn(4, 32, 16)
    fn = lambda a: torch.nan_to_num(a.transpose(1, 2).unfold(-1, 8, 8), nan=0.0)  # noqa: E731
    table = _as_strided_table()
    undo = habana_patch.patch_as_strided_decompositions(table=table, device_type="cpu")
    try:
        nodes = []
        cf = _compile_with_table(fn, table, nodes)
        with ctx():
            want = fn(x)
            got = cf(x)
    finally:
        undo()
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert "aten.clone.default" in _op_names(nodes)


@pytest.mark.parametrize("dim", [1, -2])
def test_compiled_channel_glu_matches_eager_inference(dim):
    model = torch.nn.Sequential(torch.nn.Conv1d(3, 8, 3, padding=1), torch.nn.GLU(dim))
    x = torch.randn(2, 3, 9)
    table, nodes = {}, []
    undo = habana_patch.patch_channel_glu_decomposition(table, device_type="cpu")
    try:
        compiled = _compile_with_table(model, table, nodes, dynamic=False, fullgraph=True)
        with torch.inference_mode():
            expected, actual = model(x), compiled(x)
        torch.testing.assert_close(actual, expected)
        assert actual.is_inference()
        assert "aten.glu.default" not in _op_names(nodes)
        assert "aten.sigmoid.default" in _op_names(nodes)
    finally:
        undo()
    assert table == {}


def test_channel_glu_decomposition_scope_and_ownership():
    op = torch.ops.aten.glu.default
    table = {}
    undo = habana_patch.patch_channel_glu_decomposition(table, device_type="cpu")
    decompose = table[op]
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(3, 8, 9).to(dtype).transpose(0, 2)
        torch.testing.assert_close(decompose(x, -2), op(x, -2))
    for x, dim in [(torch.randn(4, 8), 1), (torch.randn(2, 8, 4), -1), (torch.randn(2, 7, 4), 1),
                   (torch.empty(2, 8, 4, device="meta"), 1), (torch.randn(2, 8, 4).double(), 1)]:
        assert decompose(x, dim) is NotImplemented
    second_undo = habana_patch.patch_channel_glu_decomposition(table, device_type="cpu")
    second_undo()
    assert table[op] is decompose
    foreign = table[op] = lambda x, dim=-1: x
    undo()
    undo()
    assert table[op] is foreign
    habana_patch.patch_channel_glu_decomposition(table, device_type="cpu")()
    assert table[op] is foreign


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_square_diagonal_backward_keeps_trace_gradients(dtype, monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-test")
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: True)
    table = {}
    undo = habana_patch.patch_diagonal_backward(table, device_type="cpu")
    op = torch.ops.aten.diagonal_backward.default
    decompose = table[op]
    g = torch.tensor([1.5, float("inf"), float("nan")], dtype=dtype)[:, None].expand(-1, 5)
    strided = torch.arange(60, dtype=dtype).view(6, 10)[1::2, 1::2]
    for grad in (g, g.contiguous(), g[:0], g[:, :0], strided):
        shape = (*grad.shape, grad.shape[-1])
        for dims in ((-2, -1), (1, 2)):
            expected = op(grad, shape, 0, *dims)
            actual = decompose(grad, shape, 0, *dims)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
            assert actual.stride() == expected.stride()

    undo()
    assert op not in table


def test_diagonal_backward_decomposition_scope_and_lifetime(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.22.0-test")
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: False)
    op = torch.ops.aten.diagonal_backward.default
    table = {}
    habana_patch.patch_diagonal_backward(table, device_type="cpu")()
    assert not table
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-test")
    undo = habana_patch.patch_diagonal_backward(table, device_type="cpu")
    fn = table[op]
    g = torch.ones(2, 3)
    assert fn(g, (2, 3, 3), 0, -2, -1) is NotImplemented
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: True)
    for tensor, shape, offset, dims in (
        (g, (2, 3, 4), 0, (-2, -1)), (g, (2, 3, 3), 1, (-2, -1)),
        (g, (2, 3, 3), 0, (0, 2)), (g, (3, 3, 3), 0, (-2, -1)),
        (g, (3,), 0, (0, 1)), (g.double(), (2, 3, 3), 0, (-2, -1)),
        (g.to("meta"), (2, 3, 3), 0, (-2, -1)), (g, (2, 3, 3), 0, (-5, -1)),
    ):
        assert fn(tensor, shape, offset, *dims) is NotImplemented
    habana_patch.patch_diagonal_backward(table, device_type="cpu")()
    assert table[op] is fn
    table[op] = torch.diag_embed
    undo()
    undo()
    assert table[op] is torch.diag_embed


def test_compiled_float64_tangents_use_the_runtime_storage_offset():
    from types import SimpleNamespace

    observed = []

    def compile_inner(gm, examples, is_training, is_backward):
        names = [n.name for n in gm.graph.nodes if n.op == "placeholder"]

        def run(*args):
            if is_backward:
                observed.append({(name.startswith("tangents_"), t.dtype): t.storage_offset()
                                 for name, t in zip(names, args) if isinstance(t, torch.Tensor)})
            return gm(*args)

        return make_boxed_func(run)

    compilers = SimpleNamespace(hpu_compiler_inner=compile_inner)
    undo = habana_patch.patch_float64_tangents(compilers, device_type="cpu")
    installed = compilers.hpu_compiler_inner
    second_undo = habana_patch.patch_float64_tangents(compilers, device_type="cpu")
    second_undo()
    assert compilers.hpu_compiler_inner is installed
    try:
        backend = aot_autograd(fw_compiler=lambda gm, inputs: installed(gm, inputs, True, False),
                               bw_compiler=lambda gm, inputs: installed(gm, inputs, True, True))
        torch._dynamo.reset()
        squared = torch.compile(lambda x, y: (x.square(), y.square()), backend=backend)
        d = torch.arange(30, dtype=torch.float64).reshape(10, 3)
        s = d.float()
        x, y = (base[2:4].detach().requires_grad_() for base in (d, s))
        w, v = squared(x, y)
        for offset in (0, 1, 4):
            gd, gs = d[offset:offset + 2], s[offset:offset + 2]
            grads = torch.autograd.grad((w, v), (x, y), (gd, gs), retain_graph=True)
            torch.testing.assert_close(grads, (2 * x * gd, 2 * y * gs))
            assert observed[-1][True, torch.float64] == 0
            assert observed[-1][True, torch.float32] == gs.storage_offset()
            assert observed[-1][False, torch.float64] == x.storage_offset()

        # One gradient both passes through a view and feeds arithmetic for another input.
        mixed = torch.compile(lambda a, b: a.reshape(3, 2) + b.square(), backend=backend)
        a, b = d[:2].detach().requires_grad_(), d[:2].reshape(3, 2).detach().requires_grad_()
        loss = mixed(a, b)
        for i in (0, 3, 7):
            upstream = d.flatten()[i:i + 6].reshape(3, 2)
            ga, gb = torch.autograd.grad(loss, (a, b), upstream, retain_graph=True)
            torch.testing.assert_close((ga, gb), (upstream.reshape_as(a), 2 * b * upstream))
            assert torch._C._is_alias_of(ga, upstream) and ga.storage_offset() == i
    finally:
        undo()
        undo()
    assert compilers.hpu_compiler_inner is compile_inner


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_compiled_tanh_gelu_uses_float32_for_output_and_gradient(monkeypatch, dtype):
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-3")
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: True)
    table = {}
    undo = habana_patch.patch_tanh_gelu(table, device_type="cpu")
    nodes = []
    x = torch.linspace(-6.0, 6.0, 4097).to(dtype).requires_grad_()
    g = torch.linspace(-1.5, 2.0, x.numel()).to(dtype)
    fn = torch.nn.GELU(approximate="tanh")
    expected = fn(x)
    deriv = torch.autograd.grad(expected, x, g)[0]
    try:
        out = _compile_with_table(fn, table, nodes)(x)
        grad = torch.autograd.grad(out, x, g)[0]
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(grad, deriv, atol=0, rtol=0)
        for op in (torch.ops.aten.gelu.default, torch.ops.aten.gelu_backward.default):
            seen = [node for node in nodes if node.target == op]
            assert seen and all(node.meta["val"].dtype == torch.float32 for node in seen)
    finally:
        undo()
        torch._dynamo.reset()
    assert table == {}


@pytest.mark.parametrize("both", [False, True])
def test_compiled_tanh_gelu_scope_and_ownership(monkeypatch, both):
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-3")
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: True)
    table = {}
    installer = habana_patch.patch_tanh_gelu if both else habana_patch.patch_bf16_tanh_gelu
    undo = installer(table, device_type="cpu")
    op = torch.ops.aten.gelu.default
    bwd = torch.ops.aten.gelu_backward.default
    x = torch.randn(3, 5).bfloat16()
    for value, approx in [(x, "none"), (x.float(), "tanh"), (x.half(), "none"), (x.to("meta"), "tanh")]:
        assert table[op](value, approximate=approx) is NotImplemented
        assert table[bwd](value, value, approximate=approx) is NotImplemented
    assert (table[op](x.half(), approximate="tanh") is NotImplemented) == (not both)
    assert table[bwd](x.float(), x, approximate="tanh") is NotImplemented
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: False)
    assert table[op](x, approximate="tanh") is NotImplemented
    foreign = table[op] = lambda value, **kwargs: value
    undo()
    undo()
    assert table == {op: foreign}
    installer(table, device_type="cpu")()
    assert table == {op: foreign}
