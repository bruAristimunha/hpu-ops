"""Compile the dense recurrent forms used by MEGGPT and VEMG2Pose on eager Gaudi."""

import functools

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules import module as module_hooks


def _gru_block(steps, hidden, weight_ih, weight_hh, bias_ih, bias_hh):
    # PyTorch's CPU GRU computes the input projection across time. Each hidden projection still depends on its predecessor.
    projected = F.linear(steps, weight_ih, bias_ih)
    states = []
    for gates in projected.unbind(0):
        ir, iz, inn = gates.chunk(3, dim=-1)
        hr, hz, hn = F.linear(hidden, weight_hh, bias_hh).chunk(3, dim=-1)
        reset = (hr + ir).sigmoid()
        update = (hz + iz).sigmoid()
        proposal = (inn + hn * reset).tanh()
        hidden = (hidden - proposal) * update + proposal
        states.append(hidden)
    return torch.stack(states), hidden


def _frozen_gru_block(steps, hidden, *weights):
    # Dynamo's recompile limit is per frame. Keep frozen lengths out of the training cache.
    return _gru_block(steps, hidden, *weights)


def _lstm_step(input, hidden, cell, *weights):
    next_hidden, next_cell = [], []
    for layer in range(len(weights) // 4):
        w_ih, w_hh, b_ih, b_hh = weights[4 * layer:4 * layer + 4]
        gates = F.linear(hidden[layer], w_hh, b_hh) + F.linear(input, w_ih, b_ih)
        ingate, forgetgate, cellgate, outgate = gates.chunk(4, dim=-1)
        cy = forgetgate.sigmoid() * cell[layer] + ingate.sigmoid() * cellgate.tanh()
        input = outgate.sigmoid() * cy.tanh()
        next_hidden.append(input)
        next_cell.append(cy)
    return input, torch.stack(next_hidden), torch.stack(next_cell)


@functools.lru_cache(maxsize=None)
def _compiled(function, backend):
    # When many shapes exhaust Dynamo's recompile limit, the same arithmetic can run eagerly.
    return torch.compile(function, backend=backend, dynamic=False, fullgraph=False)


class _RecurrentStep(torch.autograd.Function):
    """Use the compiled derivative for training. Replay the ordinary PyTorch operations when recording its derivative."""

    @staticmethod
    def forward(ctx, function, backend, *inputs):
        ctx.function = function
        ctx.n_inputs = len(inputs)
        ctx.set_materialize_grads(False)
        with torch.enable_grad():
            leaves = tuple(t.detach().requires_grad_(t.requires_grad) for t in inputs)
            outputs = _compiled(function, backend)(*leaves)
        ctx.save_for_backward(*inputs, *leaves, *outputs)
        return tuple(t.detach() for t in outputs)

    @staticmethod
    def backward(ctx, *output_grads):
        higher_order = torch.is_grad_enabled()
        n = ctx.n_inputs
        saved = ctx.saved_tensors
        if higher_order:
            with torch.enable_grad(), torch.autocast(saved[0].device.type, enabled=False):
                # With shared weights and carried states, each argument needs its own partial derivative.
                inputs = tuple(t.view_as(t) for t in saved[:n])
                outputs = ctx.function(*inputs)
        else:
            inputs, outputs = saved[n:2 * n], saved[2 * n:]
        indices = [i for i, t in enumerate(inputs) if t.requires_grad]
        active = [(t, g) for t, g in zip(outputs, output_grads) if t.requires_grad and g is not None]
        grads = [None] * n
        if active and indices:
            values, tangents = zip(*active)
            # The caller may differentiate these outputs again with retain_graph=True. The outer context owns the saved graph.
            result = torch.autograd.grad(values, [inputs[i] for i in indices], tangents,
                                         allow_unused=True, create_graph=higher_order, retain_graph=True)
            for i, grad in zip(indices, result):
                grads[i] = grad
        return None, None, *grads


def _step(function, backend, *inputs):
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        return _RecurrentStep.apply(function, backend, *inputs)
    return _compiled(function, backend)(*inputs)


def _supported(module):
    if not module.bias or module.bidirectional or module.dropout != 0:
        return False
    if type(module) is nn.GRU:
        return module.num_layers == 1 and module.input_size == 1
    return module.num_layers == 2 and module.proj_size == 0


@torch._dynamo.disable(recursive=False)
def _forward(module, device_type, backend, input, hx=None):
    native = type(module).forward
    if (type(input) is not torch.Tensor or input.device.type != device_type or input.dtype != torch.float32
            or input.layout != torch.strided or input.is_nested or input.ndim != 3
            or torch.is_inference_mode_enabled() or torch.is_autocast_enabled(device_type)
            or torch._C._len_torch_dispatch_stack() != 0 or torch.jit.is_tracing()
            or torch._C._are_functorch_transforms_active() or torch.autograd.forward_ad._current_level >= 0
            or not _supported(module)):
        return native(module, input, hx)
    steps = input.transpose(0, 1) if module.batch_first else input
    nsteps, batch, width = steps.shape
    gru = type(module) is nn.GRU
    if batch == 0 or width != module.input_size or (nsteps < 8 if gru else nsteps != 1):
        return native(module, input, hx)
    if hx is not None and ((gru and not isinstance(hx, torch.Tensor))
                           or (not gru and (not isinstance(hx, tuple) or len(hx) != 2))):
        return native(module, input, hx)
    shape = (module.num_layers, batch, module.hidden_size)
    states = () if hx is None else ((hx,) if gru else hx)
    module._update_flat_weights()
    weights = tuple(module._flat_weights)
    if (any(type(t) not in (torch.Tensor, nn.Parameter) or t.dtype != input.dtype or t.device != input.device
            or t.layout != torch.strided for t in (*states, *weights))
            or any(t.shape != shape for t in states)):
        return native(module, input, hx)
    gates = (3 if gru else 4) * module.hidden_size
    expected = tuple(size for i in range(module.num_layers)
                     for size in ((gates, module.hidden_size if i else width), (gates, module.hidden_size), (gates,), (gates,)))
    if len(weights) != len(expected) or any(w.shape != shape for w, shape in zip(weights, expected)):
        return native(module, input, hx)
    if gru:
        hidden = hx[0] if hx is not None else input.new_zeros(shape[1:])
        blocks = []
        needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (input, *states, *weights))
        if needs_grad:
            function = _gru_block
            block_sizes = 8
        else:
            function = _frozen_gru_block
            # A frozen layer and a trainable layer under no_grad can reuse the same graphs.
            hidden = hidden.detach()
            weights = tuple(weight.detach() for weight in weights)
            full, tail = divmod(nsteps, 32)
            # Power-of-two tails reuse at most six compiled lengths across changing sequence sizes.
            block_sizes = [32] * full + [width for width in (16, 8, 4, 2, 1) if tail & width]
        with torch.set_grad_enabled(needs_grad):
            for block in steps.split(block_sizes):
                # The 1.21.4 recipe cache keys on storage offsets. A 1000-step view created 125 device recipes.
                block = block.clone(memory_format=torch.contiguous_format)
                output, hidden = _step(function, backend, block, hidden, *weights)
                blocks.append(output)
        sequence = torch.cat(blocks)
        state = torch.stack((hidden,))
    else:
        hidden, cell = hx if hx is not None else (input.new_zeros(shape), input.new_zeros(shape))
        output, hidden, cell = _step(_lstm_step, backend, steps[0], hidden, cell, *weights)
        sequence = torch.stack((output,))
        state = (hidden, cell)
    return (sequence.transpose(0, 1) if module.batch_first else sequence), state


def _call(module, device_type, backend, *args, **kwargs):
    # Module.__call__ invokes _compiled_call_impl before its hooks. Delegate hooked or
    # replaced forwards to the stock call machinery so every hook sees the original module.
    if ("forward" in vars(module) or "_call_impl" in vars(module) or module._backward_hooks or module._backward_pre_hooks
            or module._forward_hooks or module._forward_pre_hooks or module_hooks._global_backward_hooks
            or module_hooks._global_backward_pre_hooks or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks or torch.jit.is_tracing()):
        return module._call_impl(*args, **kwargs)
    return _forward(module, device_type, backend, *args, **kwargs)


def compile_modules(model, device_type="hpu", backend="hpu_backend"):
    # An outer model can still compile, while this frame calls individually compiled bounded blocks.
    for module in model.modules():
        if (type(module) in (nn.GRU, nn.LSTM) and "forward" not in vars(module)
                and "_call_impl" not in vars(module) and module._compiled_call_impl is None and _supported(module)):
            # Module.compile uses this slot. Keeping the native forward in place permits
            # TorchScript and strict torch.export to capture the regular GRU or LSTM.
            module._compiled_call_impl = functools.partial(_call, module, device_type, backend)
    return model
