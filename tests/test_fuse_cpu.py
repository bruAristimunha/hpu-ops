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
