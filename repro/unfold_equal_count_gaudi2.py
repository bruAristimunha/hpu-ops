"""Compare compiled overlapping time windows and the returned-view behavior on bridge 1.21.4.

    PT_HPU_LAZY_MODE=0 python repro/unfold_equal_count_gaudi2.py
    PT_HPU_LAZY_MODE=0 python repro/unfold_equal_count_gaudi2.py --hpu-ops
    ENABLE_EXPERIMENTAL_FLAGS=true ENABLE_STRIDED_OP_DECODING=false PT_HPU_LAZY_MODE=0 python repro/unfold_equal_count_gaudi2.py

Run each configuration in a fresh process. The AXON fixture takes five windows of width 200
at stride 180. Its compiled input gradient uses an unfolded integer range under the native
backend. A returned view is also compared by scalar access and by a bulk eager read.
"""
import argparse

import torch


def training(x):
    return x.unfold(-1, 200, 180).sin()


def flat_indices(x):
    return x.unfold(0, 200, 180).flatten()


def leading_window(x):
    return x.unfold(0, 200, 180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hpu-ops", action="store_true")
    args = parser.parse_args()
    import habana_frameworks.torch.core  # noqa: F401
    if args.hpu_ops:
        import hpu_ops
        hpu_ops.enable()

    def compile_fn(fn):
        return torch.compile(fn, backend="hpu_backend", fullgraph=True, dynamic=False)

    rng = torch.Generator().manual_seed(48)
    x = torch.randn(2, 3, 1000, generator=rng).requires_grad_()
    device_x = x.detach().to("hpu").requires_grad_()
    ref = training(x)
    actual = compile_fn(training)(device_x)
    upstream = torch.randn(ref.shape, generator=rng)
    ref_grad, = torch.autograd.grad(ref, x, upstream)
    device_grad, = torch.autograd.grad(actual, device_x, upstream.to("hpu"))
    gradient_error = (device_grad.cpu() - ref_grad).norm() / ref_grad.norm()
    print("output max error", (actual.cpu() - ref).abs().max().item())
    print("gradient relative L2", gradient_error.item())

    ids = torch.arange(1000, dtype=torch.int32)
    device_ids = ids.to("hpu")
    flat = compile_fn(flat_indices)(device_ids).cpu()
    print("different indices inside compiled graph", (flat != flat_indices(ids)).sum().item())
    view = compile_fn(leading_window)(device_ids)
    expected = leading_window(ids)
    print("returned view aliases input", torch._C._is_alias_of(view, device_ids))
    print("first element of second window, device and CPU", view[1, 0].item(), expected[1, 0].item())
    direct = view.to("cpu", memory_format=torch.contiguous_format)
    print("different elements in eager bulk read of returned view", (direct != expected).sum().item())


if __name__ == "__main__":
    main()
