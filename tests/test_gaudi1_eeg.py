"""Regressions from the HL-205 model sweep on SynapseAI 1.21.4."""
import pytest
import torch

from hpu_ops import dynshape, norm


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.float32])
@pytest.mark.parametrize("pad", [(1, 0), (2, 1), (0, 1), (1, -2)])
def test_spatial_indices(dtype, pad):
    x = torch.tensor([41, 42, 36], dtype=dtype).repeat_interleave(3)
    torch.testing.assert_close(dynshape._eager_pad(x, pad), torch.nn.functional.pad(x, pad))


def test_expanded_rms():
    base = torch.randn(1, 128, 256, requires_grad=True)
    weight = torch.randn(256, requires_grad=True)
    expanded = base.expand(2, -1, -1)

    def checked(x, shape, w, eps):
        assert x.is_contiguous()
        return torch.rms_norm(x, shape, w, eps)

    y = norm._rms_norm_kernel(checked)(expanded, [256], weight, 1e-6)
    ref = torch.rms_norm(expanded, [256], weight, 1e-6)
    torch.testing.assert_close(y, ref)
    grad = torch.randn_like(y)
    torch.testing.assert_close(torch.autograd.grad(y, (base, weight), grad),
                               torch.autograd.grad(ref, (base, weight), grad))
