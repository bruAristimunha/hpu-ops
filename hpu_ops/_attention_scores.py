"""Logical query and key derivatives for the compiled Gaudi2 math-attention path."""
import torch


class _AttentionScores(torch.autograd.Function):
    """Keep dK in its logical token-by-feature order throughout the compiled backward."""

    generate_vmap_rule = True

    @staticmethod
    def forward(q, k):
        return q @ k.transpose(-2, -1)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, grad):
        q, k = ctx.saved_tensors
        with torch.autocast(q.device.type, enabled=False):
            return grad @ k, grad.transpose(-2, -1) @ q

    @staticmethod
    def jvp(ctx, dq, dk):
        q, k = ctx.saved_tensors
        with torch.autocast(q.device.type, enabled=False):
            return dq @ k.transpose(-2, -1) + q @ dk.transpose(-2, -1)


@torch.compiler.allow_in_graph
def attention_scores(q, k):
    return _AttentionScores.apply(q, k)
