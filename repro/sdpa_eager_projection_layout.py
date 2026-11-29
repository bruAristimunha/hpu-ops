"""Compare eager fused attention across two projection shapes with the same number of elements.

On Gaudi2 use one fresh process per layout. The bridge reads its settings during initialization.

    PT_HPU_LAZY_MODE=0 PT_HPU_USE_OVERRIDE_ATEN_SDPA=1 python repro/sdpa_eager_projection_layout.py clone
    PT_HPU_LAZY_MODE=0 PT_HPU_USE_OVERRIDE_ATEN_SDPA=1 python repro/sdpa_eager_projection_layout.py contiguous
    PT_HPU_LAZY_MODE=0 PT_HPU_USE_OVERRIDE_ATEN_SDPA=1 python repro/sdpa_eager_projection_layout.py shared

Bridge 1.21.4 produces an incorrect second forward and backward for the default clone layout.
The script returns a failing status if any output or Q/K/V gradient disagrees with CPU.
"""
import argparse

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def split(projection, layout):
    batch, length, _ = projection.shape
    values = projection.reshape(batch, length, 3, 8, 64).permute(2, 0, 3, 1, 4).unbind(0)
    if layout == "clone":
        return tuple(t.clone() for t in values)
    if layout == "contiguous":
        return tuple(t.contiguous() for t in values)
    return values


def evaluate(qkv, grad):
    result = F.scaled_dot_product_attention(*qkv)
    return (result, *torch.autograd.grad(result, qkv, grad))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=("clone", "contiguous", "shared"))
    args = parser.parse_args()
    import habana_frameworks.torch.core  # noqa: F401

    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::scaled_dot_product_attention", "AutogradHPU"):
        raise RuntimeError("Launch with PT_HPU_USE_OVERRIDE_ATEN_SDPA=1 on bridge 1.21.4")
    rng = torch.Generator().manual_seed(131)
    passed = True
    for batch, length in [(6, 5), (10, 3), (6, 5), (10, 4)]:
        projection = torch.randn(batch, length, 1536, generator=rng).requires_grad_()
        grad = torch.randn(batch, 8, length, 64, generator=rng)
        with sdpa_kernel(SDPBackend.MATH):
            expected = evaluate(split(projection, args.layout), grad)
        qkv = split(projection.detach().to("hpu").requires_grad_(), args.layout)
        actual = evaluate(qkv, grad.to("hpu"))
        values = [t.detach().cpu() for t in actual]
        errors = [(t - r).abs().max().item() for t, r in zip(values, expected)]
        matches = all(torch.allclose(t, r, rtol=4e-5, atol=4e-5) for t, r in zip(values, expected))
        passed &= matches
        print(f"{args.layout} {tuple(qkv[0].shape)} stride={qkv[0].stride()} contiguous={qkv[0].is_contiguous()} "
              f"max_abs(output, dQ, dK, dV)={errors} pass={matches}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
