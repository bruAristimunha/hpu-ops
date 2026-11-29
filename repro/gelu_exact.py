"""Compare Gaudi GELU outputs and input gradients to PyTorch's two CPU variants.

Run each setting in a new process. On Gaudi2 with bridge 1.21.4 the first command
uses tanh for both requested variants, and the second honors each variant.

    PT_HPU_LAZY_MODE=0 python3 repro/gelu_exact.py
    PT_HPU_LAZY_MODE=0 PT_HPU_FORCE_TANH_FOR_GELU=0 python3 repro/gelu_exact.py
    PT_HPU_LAZY_MODE=0 python3 repro/gelu_exact.py --enable

Add --compile for the HPU backend, or set PT_HPU_LAZY_MODE=1 for lazy mode.
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--enable", action="store_true", help="call hpu_ops.enable() before reading the bridge setting")
    args = parser.parse_args()
    import habana_frameworks.torch.core as core
    from habana_frameworks.torch.hpu.metrics import metric_global
    from habana_frameworks.torch.internal import bridge_config

    if args.enable:
        import hpu_ops

        hpu_ops.enable()

    lazy = os.getenv("PT_HPU_LAZY_MODE", "0") == "1"
    if args.compile and lazy:
        parser.error("The hpu_backend compiler requires PT_HPU_LAZY_MODE=0")
    print(json.dumps({
        "torch": torch.__version__,
        "device": torch.hpu.get_device_name(0),
        "forced_tanh": bridge_config.get_pt_hpu_force_tanh_for_gelu(),
    }))

    x = torch.linspace(-6.0, 6.0, 4097, requires_grad=True)
    grad = torch.linspace(0.1, 1.75, x.numel()) * torch.cos(torch.linspace(-2.1, 1.7, x.numel()))
    fallback = metric_global("cpu_fallback")
    references = {}
    for mode in ("none", "tanh"):
        y = F.gelu(x, approximate=mode)
        references[mode] = (y.detach(), torch.autograd.grad(y, x, grad)[0])

    for mode in references:
        module = torch.nn.GELU(approximate=mode)
        target = torch.compile(module, backend="hpu_backend", dynamic=False) if args.compile else module
        hpu_x = x.detach().to("hpu").requires_grad_()
        before = dict(fallback.stats())["TotalNumber"]
        output = target(hpu_x)
        derivative = torch.autograd.grad(output, hpu_x, grad.to("hpu"))[0]
        if lazy:
            core.mark_step()
        torch.hpu.synchronize()
        fallbacks = dict(fallback.stats())["TotalNumber"] - before
        measured = (output.detach().cpu(), derivative.detach().cpu())
        errors = {
            reference: {
                "output": (measured[0] - expected[0]).abs().max().item(),
                "gradient": (measured[1] - expected[1]).abs().max().item(),
            }
            for reference, expected in references.items()
        }
        print(json.dumps({"requested": mode, "errors_against_cpu": errors, "cpu_fallbacks": fallbacks}))


if __name__ == "__main__":
    main()
