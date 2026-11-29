"""Exercise the running-statistics update with the bridge's population-variance convention."""

import pytest
import torch

from hpu_ops import norm


@pytest.mark.parametrize("shape, momentum", [((2, 3), 1.), ((4, 3, 5), 0.125), ((3, 3, 4, 5), 0.4)])
def test_batch_norm_running_variance(shape, momentum):
    def population(x, weight, bias, mean, var, training, m, eps, cudnn_enabled):
        unbiased = torch.zeros_like(var)
        out = torch.batch_norm(x, weight, bias, mean, unbiased, training, m, eps, cudnn_enabled)
        n = x.numel() // x.size(1)
        with torch.no_grad():
            var.mul_(1 - m).add_(unbiased, alpha=(n - 1) / n)
        return out

    gen = torch.Generator().manual_seed(72)
    mean, var, weight, bias = [torch.rand(shape[1], generator=gen) for _ in range(4)]
    means = [mean.clone(), mean.clone()]
    variances = [var.clone(), var.clone()]
    versions = [v._version for v in variances]
    actual = norm._batch_norm_kernel("cpu", population)
    for _ in range(3):
        x = torch.randn(shape, generator=gen, requires_grad=True)
        w = weight.detach().requires_grad_()
        b = bias.detach().requires_grad_()
        results = [f(x, w, b, rm, rv, True, momentum, 1e-5, True)
                   for f, rm, rv in zip((actual, torch.batch_norm), means, variances)]
        torch.testing.assert_close(*results)
        cotangent = torch.randn(shape, generator=gen)
        grads = [torch.autograd.grad(y, (x, w, b), cotangent) for y in results]
        for got, expected in zip(*grads):
            torch.testing.assert_close(got, expected)
        torch.testing.assert_close(*means)
        torch.testing.assert_close(*variances)
    assert [v._version for v in variances] == versions


@pytest.mark.parametrize("shape,training,momentum,tracked,requires_grad", [
    ((4, 3),False,.5,True,False), ((4, 3),True,0.,True,False),
    ((4, 3),True,.5,False,False), ((4, 3),True,.5,True,True),
    ((0, 3),True,.5,True,False), ((1, 3),True,.5,True,False),
    ((2, 0),True,.5,True,False),
])
def test_batch_norm_native_cases_keep_the_original_buffer(shape, training, momentum, tracked, requires_grad):
    x = torch.empty(shape)
    var = torch.ones(shape[1], requires_grad=requires_grad) if tracked else None
    seen = []
    def original(*args):
        seen.append(args[4])
        return x
    call = norm._batch_norm_kernel("cpu", original)
    assert call(x, None, None, None, var, training, momentum, 1e-5, True) is x
    assert seen[0] is var


@pytest.mark.skipif("+hpu_1.21.4-" not in torch.__version__, reason="Gaudi bridge regression")
def test_compiled_batch_norm_cumulative_momentum():
    import hpu_ops

    hpu_ops.enable()
    if torch.hpu.get_device_name(0).upper() != "GAUDI2" or hpu_ops.tpc.lazy_mode():
        pytest.skip("requires Gaudi2 eager bridge and hpu_backend")
    cpu = torch.nn.BatchNorm1d(4, momentum=None)
    device = torch.nn.BatchNorm1d(4, momentum=None).to("hpu")
    compiled = torch.compile(device, backend="hpu_backend", dynamic=False)
    gen = torch.Generator().manual_seed(29)
    for size in (2, 9, 4, 9, 2):
        x = torch.randn(size, 4, generator=gen)
        expected = cpu(x)
        actual = compiled(x.to("hpu"))
        grad = torch.randn(expected.shape, generator=gen)
        expected.backward(grad)
        actual.backward(grad.to("hpu"))
        torch.testing.assert_close(actual.cpu(), expected.detach(), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(device.running_var.cpu(), cpu.running_var)
    torch.testing.assert_close(device.weight.grad.cpu(), cpu.weight.grad, rtol=1e-4, atol=1e-5)
