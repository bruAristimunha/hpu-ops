"""Check the public reduced-precision quotient against rounded CPU float64 on Gaudi."""
import argparse

import torch

import hpu_ops


def same_words(actual, expected):
    return (actual.view(torch.int16) == expected.view(torch.int16)) | (actual.isnan() & expected.isnan())


def check(dtype, fn):
    words = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(dtype)
    fixed = torch.tensor([0., -0., float("inf"), -float("inf"), float("nan"), 1., -1., 1.5, 2.5, 3., 7.,
                          torch.finfo(dtype).tiny, torch.finfo(dtype).max], dtype=dtype)
    generator = torch.Generator().manual_seed(2557)
    def random_words():
        return torch.randint(65536, (2**20,), generator=generator, dtype=torch.int32).to(torch.int16).view(dtype)

    for a, b in ((words[:, None], fixed[None, :]), (random_words(), random_words())):
        reference = (a.double() / b.double()).to(dtype)
        actual = fn(a.to("hpu"), b.to("hpu")).to("cpu", memory_format=torch.contiguous_format)
        assert actual.dtype == dtype and actual.shape == reference.shape
        wrong = (~same_words(actual, reference)).sum().item()
        print(dtype, actual.numel(), "mismatches", wrong, flush=True)
        assert wrong == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", action="store_true", help="run fullgraph with hpu_backend")
    args = parser.parse_args()
    hpu_ops.enable()
    from hpu_ops import division
    from habana_frameworks.torch.hpu.metrics import metric_global

    assert division._load.cache_info().currsize, "set HPU_OPS_PRECISE_DIVISION=1 before hpu_ops.enable()"
    f = torch.compile(torch.div, backend="hpu_backend", dynamic=False, fullgraph=True) if args.compile else torch.div
    check(torch.bfloat16, f)
    if torch.hpu.get_device_name(0).upper() == "GAUDI2":
        check(torch.float16, f)
    assert dict(metric_global("cpu_fallback").stats())["TotalNumber"] == 0
