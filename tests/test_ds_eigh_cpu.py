"""#64: double-single eigenvalue refinement (CPU stand-in, float64 references)."""
import pytest
import torch
from test_cpu import compiled, cpu_as_hpu, ops

from hpu_ops import ds_eigh, eigh, tpc


def _ill_conditioned(n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    d = torch.logspace(-2, 2, n, dtype=torch.float64)
    return q @ torch.diag(d) @ q.T, d


def test_ds_refine_beats_float32_on_ill_conditioned_spectra():
    A, d = _ill_conditioned()
    w32, V32 = torch.linalg.eigh(A.float())
    err32 = float((w32.double() - d).abs().max() / d.abs().max())
    refined, V2 = ds_eigh.ds_refine_vectors(A, w32, V32)
    err_ds = float((refined - d).abs().max() / d.abs().max())
    print(f"fp32 eigh err {err32:.3e}  DS refined err {err_ds:.3e}")
    assert err_ds < err32 * 0.9  # the CPU retains both parts of the float64 result
    assert err_ds < 2e-7
    _, V64 = torch.linalg.eigh(A)
    align = (V2.double() * V64).sum(-2).abs()
    assert float(align.min()) > 0.99999


def test_ds_split_and_arithmetic_round_trip():
    torch.manual_seed(0)
    x = torch.randn(64, dtype=torch.float64)
    hi, lo = ds_eigh.ds_split(x)
    assert float((hi.double() + lo.double() - x).abs().max()) < 1e-14
    a = torch.randn(16, 16, dtype=torch.float64)
    ah, al = ds_eigh.ds_split(a)
    bh, bl = ds_eigh.ds_split(a)
    ph, pl = ds_eigh.ds_matmul(ah, al, bh, bl)
    err = float(((ph.double() + pl.double()) - a @ a).abs().max() / (a @ a).abs().max())
    assert err < 1e-13


@pytest.mark.parametrize("k", [0, 1, 5, 6])
def test_ds_matmul_broadcasts_noncontiguous_matrices(k):
    g = torch.Generator().manual_seed(18)
    a = torch.randn(2, 1, k, 3, dtype=torch.float64, generator=g).mT
    b = torch.randn(1, 4, 2, k, dtype=torch.float64, generator=g).mT
    hi, lo = ds_eigh.ds_matmul(*ds_eigh.ds_split(a), *ds_eigh.ds_split(b))
    torch.testing.assert_close(hi.double() + lo.double(), a @ b, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("a_shape,b_shape", [((2, 0, 7), (7, 3)), ((2, 3, 7), (7, 0)), ((0, 3, 7), (7, 2))])
def test_ds_matmul_empty_output_preserves_gradients(a_shape, b_shape):
    a, b = torch.ones(a_shape, requires_grad=True), torch.ones(b_shape, requires_grad=True)
    hi, lo = ds_eigh.ds_matmul(a, torch.zeros_like(a), b, torch.zeros_like(b))
    ref = a @ b
    assert hi.shape == lo.shape == ref.shape
    got = torch.autograd.grad((hi + lo).sum(), (a, b))
    torch.testing.assert_close(got, torch.autograd.grad(ref.sum(), (a, b)))


@pytest.mark.parametrize("limit,product_sizes", [(60, [60]), (59, [12] * 5)])
def test_ds_matmul_bounds_tree_storage_and_preserves_cancellation(monkeypatch, limit, product_sizes):
    a = torch.tensor([2**24, 1, -2**24, .75, .25], dtype=torch.float64).expand(2, 3, 5)
    b = torch.ones(1, 5, 2, dtype=a.dtype)
    sizes = []
    multiply = ds_eigh.ds_mul

    def record(ah, al, bh, bl):
        sizes.append(torch.broadcast_shapes(ah.shape, bh.shape).numel())
        return multiply(ah, al, bh, bl)

    monkeypatch.setattr(ds_eigh, "_MAX_TREE_ELEMENTS", limit)
    monkeypatch.setattr(ds_eigh, "ds_mul", record)
    hi, lo = ds_eigh.ds_matmul(*ds_eigh.ds_split(a), *ds_eigh.ds_split(b))
    assert sizes == product_sizes
    torch.testing.assert_close(hi.double() + lo.double(), torch.full((2, 3, 2), 2., dtype=a.dtype), rtol=0, atol=0)


def test_float32_seed_avoids_the_gaudi_contiguous_offset_cast():
    from torch.utils._python_dispatch import TorchDispatchMode

    class Casts(TorchDispatchMode):
        def __init__(self):
            self.inputs = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._to_copy.default:
                x = args[0]
                self.inputs.append((x.numel(), x.is_contiguous(), x.storage_offset()))
            return func(*args, **(kwargs or {}))

    base = torch.arange(48, dtype=torch.float64).reshape(12, 2, 2)
    for view, cast_elements in ((base[:1], 4), (base[3:4], 8), (base[3:4].mT, 4), (base.flatten()[1:2], 2)):
        with Casts() as casts:
            actual = eigh._float32_seed(view)
        assert len(casts.inputs) == 1
        count, contiguous, offset = casts.inputs[0]
        assert count == cast_elements and (offset == 0 or not contiguous)
        torch.testing.assert_close(actual, view.float(), rtol=0, atol=0)


@pytest.mark.parametrize("uplo", ["l", "U"])
@pytest.mark.parametrize("compile_step", [False, True])
def test_ds_eigh_dispatch_preserves_triangle_dtype_and_derivative(monkeypatch, uplo, compile_step):
    monkeypatch.setenv("HPU_OPS_EIGH_DS", "1")
    monkeypatch.setattr(eigh, "_EIGH", tpc.eigh_reference)
    a = torch.tensor([[2., .4], [.4, 1.]], dtype=torch.float64)
    batch = torch.stack([a, -a, torch.eye(2, dtype=a.dtype)])
    stored = batch.clone()
    row, col = (0, 1) if uplo == "l" else (1, 0)
    stored[..., row, col] = float("nan")
    x = stored.requires_grad_()
    ref = torch.linalg.eigvalsh(batch)
    nodes = []

    def decompose(t):
        return torch.linalg.eigh(t, UPLO=uplo)

    with cpu_as_hpu(eigh.install_eigh) as calls:
        w, v = (compiled(decompose, nodes) if compile_step else decompose)(x)
        if compile_step:
            assert "hpu_ops.eigh_card.default" in ops(nodes)
        else:
            assert calls["eigh_ds"]
        torch.testing.assert_close(w, ref, atol=3e-7, rtol=3e-7)
        assert v.dtype == x.dtype
        torch.testing.assert_close((v * w.unsqueeze(-2)) @ v.mT, batch, atol=5e-7, rtol=5e-7)
        vals = torch.linalg.eigvalsh(x, UPLO=uplo)
        grad, = torch.autograd.grad(vals.square().sum(), x)
        torch.testing.assert_close(vals, ref, atol=3e-7, rtol=3e-7)
        torch.testing.assert_close(grad, 2 * batch, atol=8e-7, rtol=8e-7)


def test_ds_routes_empty_and_invalid_shapes_to_torch(monkeypatch):
    monkeypatch.setenv("HPU_OPS_EIGH_DS", "1")
    with cpu_as_hpu(eigh.install_eigh) as calls:
        for shape in ((0, 2, 2), (3, 0, 0)):
            w, v = torch.linalg.eigh(torch.empty(shape, dtype=torch.float64))
            assert w.shape == shape[:-1] and v.shape == shape and v.dtype == w.dtype == torch.float64
        for shape in ((3,), (2, 3)):
            with pytest.raises(RuntimeError, match="square|dimensions"):
                torch.linalg.eigvalsh(torch.ones(shape, dtype=torch.float64))
        assert not calls["eigh_ds"]


def test_compiled_ds_eigenvector_gradient(monkeypatch):
    monkeypatch.setenv("HPU_OPS_EIGH_DS", "1")
    x = torch.tensor([[.3, .5], [.5, 1.5]], dtype=torch.float64, requires_grad=True)

    def loss(t):
        w, v = torch.linalg.eigh(t)
        return (v[0].square() * w.square()).sum()

    ref, = torch.autograd.grad(loss(x), x)
    with cpu_as_hpu(eigh.install_eigh):
        got, = torch.autograd.grad(compiled(loss, [])(x), x)
    torch.testing.assert_close(got, ref, atol=5e-7, rtol=5e-7)


@pytest.mark.parametrize("setting", ["1", "fused"])
def test_ds_requires_enabled_gaudi2_kernel(monkeypatch, setting):
    x = torch.eye(2, dtype=torch.float64)
    takes = eigh._tpc_takes("hpu")
    monkeypatch.setattr(eigh, "_is_gaudi1", lambda: False)
    monkeypatch.setattr(tpc, "ready", lambda: True)
    monkeypatch.delenv("HPU_OPS_EIGH_DS", raising=False)
    assert not takes(x)
    monkeypatch.setenv("HPU_OPS_EIGH_DS", setting)
    assert takes(x)
    monkeypatch.setattr(eigh, "_is_gaudi1", lambda: True)
    assert not takes(x)
    monkeypatch.setattr(eigh, "_is_gaudi1", lambda: False)
    monkeypatch.setattr(tpc, "ready", lambda: False)
    assert not takes(x)


def test_fused_ds_refines_only_bounded_trees_on_eager_hpu(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    mode = FakeTensorMode()

    def matrices(batch):
        return FakeTensor(mode, torch.empty(batch, 32, 32, device="meta"), torch.device("hpu:0"))

    at_limit, above_limit = matrices(32), matrices(33)
    calls = []

    def record(*args):
        calls.append("unfused")

    def compile_refinement(fn, *, backend, dynamic):
        assert fn is record and backend == "hpu_backend" and dynamic is False
        calls.append("compile")
        return lambda *args: calls.append("fused")

    monkeypatch.setattr(ds_eigh, "_refine_vectors", record)
    monkeypatch.setattr(torch, "compile", compile_refinement)
    monkeypatch.setattr(tpc, "lazy_mode", lambda: False)
    ds_eigh._compiled_refinement.cache_clear()
    try:
        monkeypatch.setenv("HPU_OPS_EIGH_DS", "1")
        ds_eigh.ds_refine_vectors(at_limit, None, None)
        monkeypatch.setenv("HPU_OPS_EIGH_DS", "fused")
        ds_eigh.ds_refine_vectors(torch.empty(2, 2), None, None)
        ds_eigh.ds_refine_vectors(matrices(0), None, None)
        ds_eigh.ds_refine_vectors(above_limit, None, None)
        ds_eigh.ds_refine_vectors(at_limit, None, None)
        ds_eigh.ds_refine_vectors(at_limit, None, None)
        monkeypatch.setattr(tpc, "lazy_mode", lambda: True)
        ds_eigh.ds_refine_vectors(at_limit, None, None)
        assert calls == ["unfused", "unfused", "unfused", "unfused", "compile", "fused", "fused", "unfused"]
    finally:
        ds_eigh._compiled_refinement.cache_clear()


def test_traced_complex_eigh_preserves_native_kernel(monkeypatch):
    monkeypatch.setenv("HPU_OPS_EIGH_DS", "1")
    x = torch.tensor([[1, 1j], [-1j, 2]], dtype=torch.complex64)
    ref = torch.linalg.eigvalsh(x)
    nodes = []
    with cpu_as_hpu(eigh.install_eigh):
        got = compiled(torch.linalg.eigvalsh, nodes)(x)
    assert "aten._linalg_eigh.default" in ops(nodes)
    torch.testing.assert_close(got, ref)


def test_dynamic_batch_preserves_compiled_eigh(monkeypatch):
    monkeypatch.setenv("HPU_OPS_EIGH_DS", "1")
    x = torch.eye(3, dtype=torch.float64).repeat(4, 1, 1)
    nodes = []
    with cpu_as_hpu(eigh.install_eigh):
        run = compiled(torch.linalg.eigvalsh, nodes, dynamic=True)
        for batch in (x, x[:2]):
            torch.testing.assert_close(run(batch), torch.ones_like(batch[..., 0]))
    assert "hpu_ops.eigh_card.default" in ops(nodes)


@pytest.mark.parametrize("vectors", [True, False])
def test_ds_eigh_flattens_multiple_batch_axes_before_refining(monkeypatch, vectors):
    monkeypatch.setenv("HPU_OPS_EIGH_DS", "1")
    batch = (2, 1, 2, 1, 2, 1)
    roots = torch.arange(1, 1 + 3 * 8, dtype=torch.float64).reshape(*batch, 3)
    x = torch.diag_embed(roots)
    inputs = []
    solve = eigh.Eigh.compute

    def record(matrices, triangle, compute_v):
        inputs.append(matrices.shape)
        return solve(matrices, triangle, compute_v)

    monkeypatch.setattr(eigh.Eigh, "compute", record)
    w, v = eigh.eigh_card(x, "L", vectors)
    assert inputs == [(8, 3, 3)]
    torch.testing.assert_close(w, roots, rtol=0, atol=0)
    if vectors:
        torch.testing.assert_close((v * w.unsqueeze(-2)) @ v.mT, x, rtol=0, atol=0)
    else:
        assert v.shape == (0,)
