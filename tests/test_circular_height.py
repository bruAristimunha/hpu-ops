"""Contract of the eager circular height-pad correction through nn and ATen."""
import pytest
import torch
import torch.nn.functional as F

from hpu_ops import composite, tpc
from hpu_ops._dispatch import _STATE


@pytest.fixture
def installed():
    count = _STATE['calls']['circular_pad_height']
    undo = composite.install_circular_height('cpu')
    try:
        yield lambda: _STATE['calls']['circular_pad_height'] - count
    finally:
        undo()


@pytest.mark.parametrize('pad', [(0, 0, 0, 3), (0, 0, 5, 0), (0, 0, 2, 3), (0, 0, 5, 5)])
@pytest.mark.parametrize('memory_format', [torch.contiguous_format, torch.channels_last])
def test_public_wrap_preserves_values_strides_and_gradient(installed, pad, memory_format):
    x = torch.randn(2, 3, 5, 9).contiguous(memory_format=memory_format).requires_grad_()
    actual = torch.nn.CircularPad2d(pad)(x)
    expected = torch.ops.aten._pad_circular.default._op_dk(torch._C.DispatchKey.CompositeImplicitAutograd, x, pad)
    assert torch.equal(actual, expected) and actual.stride() == expected.stride()
    cot = torch.randn_like(expected).contiguous(memory_format=memory_format) * 1e-8
    got, = torch.autograd.grad(actual, x, cot)
    ref, = torch.autograd.grad(expected, x, cot)
    torch.testing.assert_close(got, ref, atol=1e-14, rtol=2e-7)
    assert installed() == 1


@pytest.mark.parametrize('pad', [(1, 2, 0, 0), (1, 0, 2, 1), (0, 0, -2, 1), (0, 0, 0, 0)])
def test_other_padding_delegates(installed, pad):
    x = torch.randn(2, 3, 5, 7, requires_grad=True)
    out = F.pad(x, pad, mode='circular')
    ref = torch.ops.aten._pad_circular.default._op_dk(torch._C.DispatchKey.CompositeImplicitAutograd, x, pad)
    assert torch.equal(out, ref) and out.stride() == ref.stride() and installed() == 0


def test_forward_only_and_invalid_wrap_keep_native_dispatch(installed):
    x = torch.randn(2, 3, 5, 7, requires_grad=True)
    for value in (x.double(), x.detach()):
        F.pad(value, (0, 0, 2, 2), mode='circular')
    with torch.no_grad():
        F.pad(x, (0, 0, 2, 2), mode='circular')
    with pytest.raises(RuntimeError):
        F.pad(x, (0, 0, 6, 1), mode='circular')
    assert installed() == 0


def test_gradient_of_strided_offset_input_and_second_derivative(installed):
    x = torch.randn(2, 3, 7, 13, requires_grad=True)
    view = x[:, :, 1:6, 1:12:2]
    pad = (0, 0, 4, 4)
    actual = F.pad(view, pad, mode="circular")
    ref = torch.ops.aten._pad_circular.default._op_dk(torch._C.DispatchKey.CompositeImplicitAutograd, view, pad)
    assert torch.equal(actual, ref) and actual.stride() == ref.stride()

    def derivatives(out):
        first, = torch.autograd.grad(out.sin().sum(), x, create_graph=True)
        second, = torch.autograd.grad(first.sum(), x)
        return first, second

    for got, expected in zip(derivatives(actual), derivatives(ref)):
        torch.testing.assert_close(got, expected)
    assert installed() == 1


def test_compiled_training_matches_native(installed):
    x = torch.randn(2, 3, 5, 8, requires_grad=True)
    compiled = torch.compile(torch.nn.CircularPad2d((0, 0, 2, 3)), backend="aot_eager", fullgraph=True)
    got = compiled(x)
    ref = torch.ops.aten._pad_circular.default._op_dk(torch._C.DispatchKey.CompositeImplicitAutograd, x, (0, 0, 2, 3))
    assert torch.equal(got, ref) and got.stride() == ref.stride()
    cot = torch.randn_like(got)
    torch.testing.assert_close(torch.autograd.grad(got, x, cot)[0], torch.autograd.grad(ref, x, cot)[0])


def test_lazy_mode_uses_native_registration(monkeypatch):
    monkeypatch.setattr(tpc, "lazy_mode", lambda: True)
    before = _STATE["calls"]["circular_pad_height"]
    undo = composite.install_circular_height("cpu")
    try:
        x = torch.randn(2, 3, 5, 7, requires_grad=True)
        F.pad(x, (0, 0, 2, 2), mode="circular").sum().backward()
        assert _STATE["calls"]["circular_pad_height"] == before
    finally:
        undo()


def test_generation_lookup_is_deferred_and_other_generations_use_native(monkeypatch):
    monkeypatch.setattr(tpc, "lazy_mode", lambda: False)
    queries = []
    registered = []

    def first_generation():
        queries.append(True)
        return False

    def record(device_type, kernels):
        assert device_type == "hpu"
        registered.extend(kernel for _, _, kernel in kernels)
        return lambda: None

    monkeypatch.setattr(tpc, "_gaudi2", first_generation)
    monkeypatch.setattr(composite, "register_kernels", record)
    undo = composite.install_circular_height("hpu")
    assert not queries
    x = torch.randn(2, 3, 5, 7, requires_grad=True)
    before = _STATE["calls"]["circular_pad_height"]
    pad = (0, 0, 2, 2)
    assert torch.equal(registered[0](x, pad), F.pad(x, pad, mode="circular"))
    assert len(queries) == 1 and _STATE["calls"]["circular_pad_height"] == before
    undo()
