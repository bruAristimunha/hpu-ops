"""Capture real Dynamo attention graphs on CPU to check the 1.21.4 device-recipe policy."""
from functools import partial

import pytest
import torch
from torch import nn
from torch._dynamo.backends import registry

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


@pytest.mark.parametrize("layers,grad,override,selected", [
    (1, True, True, False),
    (2, True, True, True),
    (2, False, True, False),
    (2, True, False, False),
    ("split", True, True, False),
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
        model = SplitAttention() if layers == "split" else nn.Sequential(*(Attention() for _ in range(layers)))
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
