"""Capture real Dynamo attention graphs on CPU to check the 1.21.4 device-recipe policy."""
from functools import partial

import pytest
import torch
from torch import nn
from torch._dynamo.backends import registry
from torch.utils.checkpoint import checkpoint

from hpu_ops import habana_patch
from hpu_ops._dispatch import _STATE


class Attention(nn.Module):
    def forward(self, values):
        return torch.nn.functional.scaled_dot_product_attention(values, values, values)


class SplitAttention(nn.Module):
    def forward(self, x):
        x = torch.nn.functional.scaled_dot_product_attention(x, x, x)
        torch._dynamo.graph_break()
        return torch.nn.functional.scaled_dot_product_attention(x, x, x)


class MixedMasks(nn.Module):
    def __init__(self, fused_calls, learned_calls=1):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(5, 5))
        self.fused_calls = fused_calls
        self.learned_calls = learned_calls

    def forward(self, x):
        for _ in range(self.learned_calls):
            x = torch.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=self.bias)
        for _ in range(self.fused_calls):
            x = torch.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=self.bias.detach())
        return x


class CheckpointMasks(nn.Module):
    def __init__(self, placement):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(5, 5))
        self.placement = placement

    @staticmethod
    def learned(x, bias):
        return torch.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=bias)

    @staticmethod
    def fixed(x, bias):
        return torch.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=bias.detach())

    def forward(self, x):
        if self.placement == "conditional":
            return torch.cond(x.sum() > 0, self.learned, self.fixed, (x, self.bias))
        if self.placement == "each":
            left = checkpoint(self.learned, x, self.bias, use_reentrant=False)
        else:
            left = self.learned(x, self.bias)
        if self.placement == "break":
            torch._dynamo.graph_break()
        return left + checkpoint(self.fixed, x, self.bias, use_reentrant=False)


@pytest.mark.parametrize("layers,grad,override,selected", [
    (1, True, True, False),
    (2, True, True, True),
    (2, False, True, False),
    (2, True, False, False),
    ("split", True, True, False),
    ("one_fused", True, True, True),
    ("two_fused", True, True, True),
    ("checkpoint_across", True, True, True),
    ("checkpoint_each", True, True, True),
    ("checkpoint_break", True, True, False),
    ("checkpoint_conditional", True, True, False),
])
def test_dynamic_training_recipe_scope(monkeypatch, layers, grad, override, selected):
    captures = []
    native_lookup = registry.lookup_backend

    def record(gm, inputs, **kwargs):
        captures.append(kwargs)
        return gm.forward

    monkeypatch.setitem(_STATE, "vendor_fused_attention", override)
    monkeypatch.setattr(registry, "lookup_backend", lambda name: record if name == "hpu_backend" else native_lookup(name))
    torch._dynamo.reset()
    try:
        if layers == "split":
            model = SplitAttention()
        elif layers in ("one_fused", "two_fused"):
            model = MixedMasks(1 if layers == "one_fused" else 2)
        elif isinstance(layers, str) and layers.startswith("checkpoint_"):
            model = CheckpointMasks(layers.removeprefix("checkpoint_"))
        else:
            model = nn.Sequential(*(Attention() for _ in range(layers)))
        backend = partial(habana_patch._compile_dynamic_graph, device_type="cpu")
        compiled = torch.compile(model, backend=backend, dynamic=None)
        with torch.set_grad_enabled(grad):
            for batch in (2, 7, 3):
                x = torch.randn(batch, 2, 5, 4, requires_grad=True)
                out = compiled(x)
                torch.testing.assert_close(out, model(x))
        assert captures and captures[0] == {}
        assert ({"options": {"force_static_compile": True}} in captures) == selected
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("learned,fused,grad,gaudi2,selected", [
    (1, 1, True, True, True),
    (1, 1, False, True, False),
    (1, 1, True, False, False),
    (1, 0, True, True, False),
    (2, 0, True, True, False),
    (0, 2, True, True, False),
])
def test_registered_backend_specializes_only_mixed_mask_training(monkeypatch, learned, fused, grad, gaudi2, selected):
    name = "hpu_ops_test_mixed_attention"
    options_seen = []

    def compiler(gm, inputs, **kwargs):
        options_seen.append(kwargs["options"])
        return gm.forward

    monkeypatch.setitem(registry._COMPILER_FNS, name, compiler)
    monkeypatch.setitem(registry._BACKENDS, name, None)
    monkeypatch.setitem(_STATE, "vendor_fused_attention", True)
    monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: gaudi2)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-3")
        undo = habana_patch.patch_mixed_sdpa_recipes(name, device_type="cpu")
    torch._dynamo.reset()
    try:
        model = MixedMasks(fused, learned)
        options = {"keep_input_inference_mutations": True, "force_static_compile": False}
        compiled = torch.compile(model, backend=name, dynamic=None, options=options)
        with torch.set_grad_enabled(grad):
            for batch in (2, 7, 3):
                x = torch.randn(batch, 2, 5, 4, requires_grad=True)
                torch.testing.assert_close(compiled(x), model(x))
        assert options_seen and options_seen[0] == options
        assert any(opt["force_static_compile"] for opt in options_seen) == selected
        assert all(opt["keep_input_inference_mutations"] for opt in options_seen)
        assert not options["force_static_compile"]
    finally:
        undo()
        torch._dynamo.reset()
    assert registry.lookup_backend(name) is compiler
