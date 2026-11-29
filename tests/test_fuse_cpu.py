"""hpu_ops.fuse on the CPU: Sequential Conv+BatchNorm folds to the same eval function."""
import copy

import pytest
import torch

import hpu_ops

from test_cpu import assert_same


def _model(conv_bias=True, affine=True):
    torch.manual_seed(0)
    m = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1, bias=conv_bias),
        torch.nn.BatchNorm2d(8, affine=affine),
        torch.nn.ReLU(),
    ).double()
    with torch.no_grad():
        m[1].running_mean.uniform_(-1, 1)
        m[1].running_var.uniform_(0.5, 2)
        if affine:
            m[1].weight.uniform_(0.5, 1.5)
            m[1].bias.uniform_(-0.5, 0.5)
    return m.eval()


def _check(m):
    x = torch.randn(2, 3, 10, 10, dtype=torch.float64)
    want = copy.deepcopy(m)(x)
    got = hpu_ops.fuse(m)(x)
    assert_same([got], [want], tol=1e-12)


def test_fold_parity():
    _check(_model())


def test_fold_no_conv_bias_no_affine():
    _check(_model(conv_bias=False, affine=False))


@pytest.mark.parametrize("reuse", ["module", "weight", "preceding_layer"])
def test_fuse_keeps_each_sequential_call_site(reuse):
    torch.manual_seed(9)
    conv = torch.nn.Conv1d(2, 2, 3, padding=1)
    bn = torch.nn.BatchNorm1d(2)
    bn.running_mean.fill_(2)
    bn.running_var.fill_(4)
    if reuse == "preceding_layer":
        relu = torch.nn.ReLU()
        model = torch.nn.Sequential(relu, relu, conv, bn)
    else:
        other = conv if reuse == "module" else torch.nn.Conv1d(2, 2, 3, padding=1)
        other.weight = conv.weight
        model = torch.nn.Sequential(conv, bn, other)
    model.double().eval()
    x = torch.randn(2, 2, 8, dtype=torch.float64)
    expected = model(x)
    hpu_ops.fuse(model)
    torch.testing.assert_close(model(x), expected)
    hpu_ops.fuse(model)
    torch.testing.assert_close(model(x), expected)


def test_fuse_preserves_custom_forward_and_hooks():
    class Skip(torch.nn.Sequential):
        def forward(self, x):
            return self[1](self[0](x)) + self[0](x)

    conv, bn, _ = _model()
    ordinary = torch.nn.Sequential(conv, bn).eval()
    handle = bn.register_forward_hook(lambda _, args, output: output + 1)
    x = torch.randn(2, 3, 10, 10, dtype=torch.float64)
    expected = ordinary(x)
    hpu_ops.fuse(ordinary)
    torch.testing.assert_close(ordinary(x), expected)
    handle.remove()
    custom = Skip(conv, bn).eval()
    expected = custom(x)
    hpu_ops.fuse(custom)
    torch.testing.assert_close(custom(x), expected)


@pytest.mark.parametrize("customize", ["conv", "bn", "sequential", "global_hook"])
def test_fuse_keeps_instance_forward_overrides_and_global_hooks(customize):
    model = _model()
    handle = None
    if customize == "global_hook":
        handle = torch.nn.modules.module.register_module_forward_hook(
            lambda module, args, y: y + 1 if module is model[1] else None)
    else:
        module = {"conv": model[0], "bn": model[1], "sequential": model}[customize]
        original = module.forward
        if module is model:
            module.forward = lambda x: original(x) + model[0](x)
        else:
            module.forward = lambda x: original(x) + 1
    try:
        x = torch.randn(2, 3, 5, 5, dtype=torch.float64)
        expected = model(x)
        hpu_ops.fuse(model)
        torch.testing.assert_close(model(x), expected)
        assert type(model[1]) is torch.nn.BatchNorm2d
    finally:
        if handle is not None:
            handle.remove()


def test_conv1d_fuses_batched_and_preserves_unbatched_normalization():
    model = torch.nn.Sequential(torch.nn.Conv1d(3, 2, 1), torch.nn.BatchNorm1d(2)).double().eval()
    model[1].running_mean.copy_(torch.tensor([3., 7.]))
    model[1].running_var.copy_(torch.tensor([4., 16.]))
    x = torch.randn(3, 2, dtype=torch.float64)
    unbatched, batched = model(x), model(x[None])
    hpu_ops.fuse(model)
    assert isinstance(model[1], torch.nn.Identity)
    torch.testing.assert_close(model(x), unbatched)
    torch.testing.assert_close(model(x[None]), batched)


@pytest.mark.parametrize("conv", [torch.nn.Conv1d(3, 2, 1), torch.nn.Conv2d(3, 2, 1)])
def test_unbatched_norm_on_a_different_axis_stays_separate(conv):
    model = torch.nn.Sequential(conv, torch.nn.BatchNorm1d(4)).double().eval()
    x = torch.randn((3, 4) if type(conv) is torch.nn.Conv1d else (3, 4, 5), dtype=torch.float64)
    expected = model(x)
    hpu_ops.fuse(model)
    assert type(model[1]) is torch.nn.BatchNorm1d
    torch.testing.assert_close(model(x), expected)


def test_training_refused_and_nonsequential_untouched():
    m = _model()
    m.train()
    with pytest.raises(RuntimeError, match="eval mode"):
        hpu_ops.fuse(m)

    class Attr(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 1)
            self.bn = torch.nn.BatchNorm2d(4)

        def forward(self, x):
            return self.bn(self.conv(x))

    a = Attr().eval()
    w = a.conv.weight.clone()
    hpu_ops.fuse(a)
    assert torch.equal(a.conv.weight, w)
