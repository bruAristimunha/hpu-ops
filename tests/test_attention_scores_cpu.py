"""Mathematical attention derivatives on the Gaudi2 1.21.4 compile path."""
import pytest
import torch

from hpu_ops import composite, tpc
from hpu_ops._attention_scores import attention_scores


def test_score_derivatives_with_broadcast_and_strided_keys():
    generator = torch.Generator().manual_seed(937)
    q = torch.randn(2, 1, 5, 3, dtype=torch.double, generator=generator, requires_grad=True)
    k = torch.randn(1, 4, 3, 6, dtype=torch.double, generator=generator).transpose(-1, -2).requires_grad_()
    native = lambda query, key: query @ key.transpose(-2, -1)
    assert torch.autograd.gradcheck(attention_scores, (q, k), fast_mode=True, check_forward_ad=True)
    assert torch.autograd.gradgradcheck(attention_scores, (q, k), fast_mode=True)
    dq, dk = torch.randn_like(q), torch.randn_like(k)
    torch.testing.assert_close(torch.func.jvp(attention_scores, (q, k), (dq, dk)),
                               torch.func.jvp(native, (q, k), (dq, dk)))
    q_batch, k_batch = torch.stack((q, dq)), torch.stack((k, dk))
    torch.testing.assert_close(torch.vmap(attention_scores)(q_batch, k_batch), torch.vmap(native)(q_batch, k_batch))


@pytest.mark.parametrize("scale", [None, -0.25])
def test_math_attention_in_a_single_compiled_graph(monkeypatch, scale):
    generator = torch.Generator().manual_seed(547)
    q = torch.randn(2, 1, 7, 4, generator=generator, requires_grad=True)
    k = torch.randn(1, 3, 9, 4, generator=generator, requires_grad=True)
    v = torch.randn(1, 3, 9, 5, generator=generator, requires_grad=True)
    mask = torch.ones(7, 9, dtype=torch.bool)
    mask[0] = False
    grad = torch.randn(2, 3, 7, 5, generator=generator)

    def evaluate(fn):
        y = fn(q, k, v, attn_mask=mask, scale=scale)
        return (y, *torch.autograd.grad(y, (q, k, v), grad))

    monkeypatch.setattr(composite, "_SDPA_SOFTMAX_BRIDGE", False)
    expected = evaluate(composite.sdpa_math)
    monkeypatch.setattr(composite, "_SDPA_SOFTMAX_BRIDGE", True)
    monkeypatch.setattr(tpc, "_gaudi2", lambda: True)
    torch._dynamo.reset()
    try:
        fn = torch.compile(composite.sdpa_math, fullgraph=True, backend="aot_eager")
        torch.testing.assert_close(evaluate(fn), expected)
    finally:
        torch._dynamo.reset()
