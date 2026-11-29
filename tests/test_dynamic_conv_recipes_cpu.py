"""CPU stands in for the HPU while Dynamo captures real symbolic convolution graphs."""
from functools import partial

import pytest
import torch
from torch import nn
from torch._dynamo.backends import registry

import hpu_ops
from hpu_ops import habana_patch, tpc


@pytest.mark.parametrize("version,lazy,gaudi2,guarded", [
    ("2.6.0+hpu_1.21.4-3.gitabf798b", False, True, True),
    ("2.6.0+hpu_1.21.4-3.gitabf798b", True, True, False),
    ("2.6.0+hpu_1.21.4-3.gitabf798b", False, False, False),
    ("2.6.0+hpu_1.21.40-1.gitabc", False, True, False),
    ("2.7.1+hpu_1.22.0-1.gitabc", False, True, False),
    ("2.6.0+cpu", False, True, False),
])
def test_affected_bridge(monkeypatch, version, lazy, gaudi2, guarded):
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(tpc, "lazy_mode", lambda: lazy)
    monkeypatch.setattr(tpc, "_gaudi2", lambda: gaudi2)
    expected = habana_patch._compile_dynamic_graph if guarded else "hpu_backend"
    assert habana_patch.dynamic_compile_backend() == expected


class SplitConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)

    def forward(self, x):
        y = self.conv(x)
        torch._dynamo.graph_break()
        return y.sin()


class Functional(nn.Conv2d):
    def forward(self, x):
        return torch.nn.functional.conv2d(input=x, weight=self.weight, bias=self.bias)


class AtenConv(nn.Conv2d):
    def forward(self, x):
        return torch.ops.aten.convolution.default(
            x, self.weight, self.bias, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)


class AtenTranspose(nn.ConvTranspose2d):
    def forward(self, x):
        return torch.ops.aten.convolution.default(
            input=x, weight=self.weight, bias=self.bias, stride=[1, 1], padding=[0, 0], dilation=[1, 1],
            transposed=True, output_padding=[0, 0], groups=1)


@pytest.mark.parametrize("dynamic", [None, True])
@pytest.mark.parametrize("module,shape,conv2d", [
    (lambda: nn.Conv2d(3, 4, 1), (3, 4, 5), True),
    (lambda: Functional(3, 4, 1), (3, 4, 5), True),
    (lambda: AtenConv(3, 4, 1), (3, 4, 5), True),
    (SplitConv, (3, 4, 5), True),
    (lambda: nn.Conv1d(3, 4, 1), (3, 5), False),
    (lambda: nn.Conv3d(3, 4, 1), (3, 4, 5, 6), False),
    (lambda: AtenTranspose(3, 4, 1), (3, 4, 5), False),
    (nn.Sigmoid, (3, 4, 5), False),
])
def test_recipe_options_for_dynamo_graphs(monkeypatch, dynamic, module, shape, conv2d):
    options = []
    original = registry.lookup_backend

    def record(gm, inputs, **kwargs):
        assert not habana_patch._has_dynamic_conv2d(gm.graph, "hpu")
        options.append(kwargs)
        return gm.forward

    monkeypatch.setattr(registry, "lookup_backend", lambda b: record if b == "hpu_backend" else original(b))
    torch._dynamo.reset()
    model = module().eval()
    backend = partial(habana_patch._compile_dynamic_graph, device_type="cpu")
    compiled = torch.compile(model, backend=backend, dynamic=dynamic)
    try:
        with torch.no_grad():
            for n in (2, 7, 3, 2):
                x = torch.randn(n, *shape)
                torch.testing.assert_close(compiled(x), model(x))
        selected = {"options": {"force_static_compile": True}}
        assert options
        assert all(entry in ({}, selected) for entry in options)
        assert (selected in options) == conv2d
        if dynamic is None or module is SplitConv:
            assert {} in options
    finally:
        torch._dynamo.reset()


def test_checkpointed_conv_selects_recipe_for_its_parent_graph(monkeypatch):
    from torch.utils.checkpoint import checkpoint

    conv = nn.Conv2d(3, 4, 1)
    captures = []

    def forward(x):
        return checkpoint(conv, x, use_reentrant=False)

    def record(gm, inputs, **kwargs):
        captures.append(kwargs)
        return gm.forward

    original = registry.lookup_backend
    monkeypatch.setattr(registry, "lookup_backend", lambda b: record if b == "hpu_backend" else original(b))
    torch._dynamo.reset()
    try:
        backend = partial(habana_patch._compile_dynamic_graph, device_type="cpu")
        compiled = torch.compile(forward, backend=backend, dynamic=True, fullgraph=True)
        for n in (2, 7, 3):
            x = torch.randn(n, 3, 4, 5, requires_grad=True)
            want = conv(x)
            actual = compiled(x)
            torch.testing.assert_close(actual, want)
            torch.testing.assert_close(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(want.sum(), x))
        assert captures and all(options == {"options": {"force_static_compile": True}} for options in captures)
    finally:
        torch._dynamo.reset()


def test_public_helper_selects_backend_only_for_dynamic_shapes(monkeypatch):
    model = nn.Linear(3, 2)
    monkeypatch.setattr(model, "to", lambda device: model)
    monkeypatch.setattr(hpu_ops, "enable", lambda: None)
    sentinel = object()
    monkeypatch.setattr(habana_patch, "dynamic_compile_backend", lambda: sentinel)
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: (kwargs["backend"], kwargs["dynamic"]))
    assert hpu_ops.compile(model, None, dynamic=False) == ("hpu_backend", False)
    assert hpu_ops.compile(model, None, dynamic=None) == (sentinel, None)
    with pytest.warns(UserWarning, match="backward"):
        assert hpu_ops.compile(model, None, dynamic=True) == (sentinel, True)
