"""The 1.21.4 fused attention backward omits its learned mask gradient during AOTAutograd tracing."""
import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from hpu_ops import composite
from hpu_ops._dispatch import _STATE

OP = torch.ops.aten.scaled_dot_product_attention.default
CIA = torch._C.DispatchKey.CompositeImplicitAutograd


def attention_pair(q, k, v, mask):
    return (F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.25)
            + F.scaled_dot_product_attention(q, k, v, attn_mask=mask.detach(), scale=0.25))


@pytest.mark.parametrize("mask_only", [True, False])
def test_aot_recovers_mask_gradient_and_preserves_other_fused_calls(monkeypatch, mask_only):
    generator = torch.Generator().manual_seed(11)
    data = [torch.randn(2, 4, 5, 8, generator=generator).requires_grad_(not mask_only) for _ in range(3)]
    mask = torch.randn(1, 4, 5, 5, generator=generator).requires_grad_()
    leaves = [t for t in [*data, mask] if t.requires_grad]
    with sdpa_kernel(SDPBackend.MATH):
        expected = attention_pair(*data, mask)
        grad = torch.randn(expected.shape, generator=generator)
        expected_grads = torch.autograd.grad(expected, leaves, grad)

    vendor_masks = []

    def vendor(q, k, v, attn_mask=None, *args, **kwargs):
        # Stand in for Habana's C++ AutogradHPU kernel, which returns gradients only for Q/K/V.
        vendor_masks.append(attn_mask is not None and attn_mask.requires_grad)
        return OP._op_dk(CIA, q, k, v, None if attn_mask is None else attn_mask.detach(), *args, **kwargs)

    library = torch.library.Library("aten", "IMPL")
    library.impl(OP, vendor, "AutogradCPU")
    torch._dynamo.reset()
    previous = OP.py_kernels.get(torch._C.DispatchKey.AutogradCPU)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-3")
            undo = composite.install_sdpa("cpu")
        try:
            before = _STATE["calls"]["sdpa_mask_grad"]
            result = torch.compile(attention_pair, backend="aot_eager", dynamic=True)(*data, mask)
            actual_grads = torch.autograd.grad(result, leaves, grad)
            assert _STATE["calls"]["sdpa_mask_grad"] > before and False in vendor_masks
            torch.testing.assert_close(result, expected)
            for actual, reference in zip(actual_grads, expected_grads):
                torch.testing.assert_close(actual, reference)
        finally:
            undo()
        assert OP.py_kernels.get(torch._C.DispatchKey.AutogradCPU) is previous
        # The original vendor kernel is still registered. Its ordinary forward keeps skipping the mask gradient.
        eager = attention_pair(*data, mask)
        if mask_only:
            assert not eager.requires_grad
        else:
            assert torch.autograd.grad(eager, mask, grad, allow_unused=True)[0] is None
    finally:
        library._destroy()
        torch._dynamo.reset()
