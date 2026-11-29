"""Check CircularPad2d's adjoint when it receives an eager Gaudi2 Conv2d gradient.

Run with PT_HPU_LAZY_MODE=0 and the bridge installed. ``--enable`` installs
hpu-ops through its public entry point. ``--device cpu`` runs the same control.
"""
import argparse
import json

import torch
from torch import nn


def adjoint(cotangent, height, padding):
    result = cotangent[:, :, padding:padding + height, :].clone()
    result[:, :, :padding, :] += cotangent[:, :, padding + height:, :]
    result[:, :, -padding:, :] += cotangent[:, :, :padding, :]
    return result


def relative(actual, expected):
    actual = actual.detach().contiguous().cpu().double()
    expected = expected.detach().contiguous().cpu().double()
    return ((actual - expected).norm() / expected.norm()).item()


def check(device, channels, width, repeat, enabled):
    batch, height, padding = 2, 16, 4
    generator = torch.Generator().manual_seed(821)
    signal = torch.randn(batch, channels, height, width, generator=generator).to(device).requires_grad_()
    wrap = nn.CircularPad2d((0, 0, padding, padding))
    torch.manual_seed(807)
    conv = nn.Conv2d(channels, 32, (8, 18), dilation=(2, 1)).to(device)
    wrapped = wrap(signal)
    output = conv(wrapped)
    projection = torch.randn(output.shape, generator=generator).to(device)
    incoming, actual = torch.autograd.grad(output, (wrapped, signal), projection)
    reference = adjoint(incoming.detach().contiguous().cpu(), height, padding)
    reread = incoming.detach().contiguous().cpu().to(device, copy=True)
    fresh, = torch.autograd.grad(wrap(signal), signal, reread)
    explicit = torch.cat((signal[:, :, -padding:, :], signal, signal[:, :, :padding, :]), dim=-2)
    control, = torch.autograd.grad(explicit, signal, incoming)
    measured = dict(device=device, channels=channels, width=width, repeat=repeat,
                    shape=list(incoming.shape), cotangent_stride=list(incoming.stride()),
                    native_module_error=relative(actual, reference), roundtrip_error=relative(fresh, reference),
                    explicit_error=relative(control, reference), hpu_ops_enabled=enabled)
    print(json.dumps(measured, allow_nan=False), flush=True)
    assert measured['roundtrip_error'] < 2e-7 and measured['explicit_error'] < 2e-7, measured
    if device == 'cpu' or enabled:
        assert measured['native_module_error'] < 2e-7, measured


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu', 'hpu'), default='hpu')
    p.add_argument('--enable', action='store_true')
    p.add_argument('--channels', type=int, default=256)
    p.add_argument('--width', type=int, default=1268)
    p.add_argument('--repeat', type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device == 'hpu':
        import habana_frameworks.torch.core  # noqa: F401
    if args.enable:
        import hpu_ops

        hpu_ops.enable()
        print('hpu-ops', hpu_ops.__file__, flush=True)
    for n in range(args.repeat):
        check(args.device, args.channels, args.width, n, args.enable)
