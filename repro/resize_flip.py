"""Compare all nonempty reversal-axis combinations after 1-D interpolation in a static Gaudi2 recipe."""
import json

import torch
from torch.nn import functional as F


def forward(x, dims):
    left, right = F.interpolate(x, scale_factor=2.0, mode="linear", align_corners=False).chunk(2, 0)
    return torch.cat((left, right.flip(dims)), -1)


def main():
    import habana_frameworks.torch.core  # noqa: F401
    import hpu_ops
    from habana_frameworks.torch.hpu.metrics import metric_global

    hpu_ops.enable()
    assert torch.hpu.get_device_name(0) == "GAUDI2" and not hpu_ops.tpc.lazy_mode()
    generator = torch.Generator().manual_seed(4591)
    metric = metric_global("cpu_fallback")
    bad = []
    for dtype in (torch.float32, torch.bfloat16):
        torch._dynamo.reset()
        run = torch.compile(forward, backend="hpu_backend", dynamic=False)
        for dims in ((0,), (1,), (-1,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
            x = (torch.randint(-31, 32, (8, 5, 15), generator=generator).to(dtype) / 8).requires_grad_()
            y = forward(x, dims)
            tangent = torch.randint(-22, 23, y.shape, generator=generator).to(dtype) / 8
            reference, = torch.autograd.grad(y, x, tangent)
            arg = x.detach().to("hpu").requires_grad_()
            cot = tangent.to("hpu")
            torch.hpu.synchronize()
            before = dict(metric.stats())["TotalNumber"]
            result = run(arg, dims)
            gradient, = torch.autograd.grad(result, arg, cot)
            torch.hpu.synchronize()
            fallbacks = dict(metric.stats())["TotalNumber"] - before
            output_error = (y.detach().float() - result.detach().cpu().float()).abs()
            grad_error = (reference.float() - gradient.cpu().float()).abs()
            print(json.dumps({"dtype":str(dtype),"axes":dims,"output_max":output_error.max().item(),
                              "input_gradient_max":grad_error.max().item(),"cpu_fallbacks":fallbacks}))
            if output_error.max() or grad_error.max() or fallbacks:
                bad.append((str(dtype), dims))
    if bad:
        raise AssertionError(f"Incorrect compiled reversals: {bad}")


if __name__ == "__main__":
    main()
