"""Run with PT_HPU_LAZY_MODE=0 PT_HPU_USE_OVERRIDE_ATEN_SDPA=0 on bridge 1.21.4."""
import torch
import torch.nn.functional as F

import hpu_ops

hpu_ops.enable()
torch.manual_seed(42)
print(torch.hpu.get_device_name(), torch.__version__)


def check(name, actual, expected):
    actual = actual.cpu()
    print(name, (actual - expected).abs().max().item())
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)


x = torch.linspace(-5, 5, 10001)
check("GELU", F.gelu(x.to("hpu")), F.gelu(x))
indices = torch.tensor([41, 42, 36]).repeat_interleave(3)
for dtype in (torch.int64, torch.int32, torch.float32):
    ix = indices.to(dtype)
    for pad in [(1, 0), (2, 1), (0, 1), (1, -2)]:
        check(f"pad {dtype} {pad}", F.pad(ix.to("hpu"), pad), F.pad(ix, pad))

base = torch.randn(1, 128, 256)
weight = torch.randn(256)
grad = torch.randn(2, 128, 256)


def norm(device):
    x = base.to(device).requires_grad_()
    w = weight.to(device).requires_grad_()
    out = F.rms_norm(x.expand(2, -1, -1), (256,), w, 1e-6)
    return out.detach(), *torch.autograd.grad(out, (x, w), grad.to(device))


for name, actual, expected in zip(("RMSNorm", "dx", "dw"), norm("hpu"), norm("cpu")):
    check(name, actual, expected)

packed = torch.randn(2, 15, 3, 8, 64)


def attention(x):
    return F.scaled_dot_product_attention(*x.permute(2, 0, 3, 1, 4).unbind())


check("packed attention", attention(packed.to("hpu")), attention(packed))
print("PASS")
