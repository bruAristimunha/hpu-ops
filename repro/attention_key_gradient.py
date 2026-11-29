"""Check the compiled math-attention derivative on a zero output cotangent on Gaudi2."""
import os

import torch
from torch.nn import functional as F


def main():
    if os.environ.get("PT_HPU_USE_OVERRIDE_ATEN_SDPA") == "1":
        raise RuntimeError("Unset PT_HPU_USE_OVERRIDE_ATEN_SDPA before starting this math-attention test.")
    import habana_frameworks.torch.core  # noqa: F401
    from habana_frameworks.torch.hpu.metrics import metric_global
    import hpu_ops

    hpu_ops.enable()
    assert torch.hpu.get_device_name(0) == "GAUDI2" and not hpu_ops.tpc.lazy_mode()
    generator = torch.Generator().manual_seed(951)
    metric = metric_global("cpu_fallback")
    f = torch.compile(F.scaled_dot_product_attention, backend="hpu_backend", fullgraph=True, dynamic=False)
    for tokens in (640, 641, 642):
        xs = [torch.randn((2, 10, tokens, 20), generator=generator).to("hpu").requires_grad_() for _ in range(3)]
        before = dict(metric.stats())["TotalNumber"]
        out = f(*xs)
        grads = torch.autograd.grad(out, xs, torch.zeros_like(out))
        torch.hpu.synchronize()
        maxima = [g.detach().contiguous().cpu().abs().max().item() for g in grads]
        fallbacks = dict(metric.stats())["TotalNumber"] - before
        print(f"{tokens} tokens, Q/K/V gradient peaks {maxima}, CPU fallbacks {fallbacks}")
        assert maxima == [0.0, 0.0, 0.0] and fallbacks == 0


if __name__ == "__main__":
    main()
