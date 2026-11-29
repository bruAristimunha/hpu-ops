"""Opt-in recurrent blocks through public nn.GRU and nn.LSTM calls on a CPU standing in for Gaudi."""
import copy
import io

import pytest
import torch
from torch import nn

import hpu_ops
from hpu_ops import recurrent


def fixture(kind, batch_first=True):
    torch.manual_seed(41)
    if kind == "gru":
        module = nn.GRU(1, 5, batch_first=batch_first)
        x = torch.randn(3, 11, 2)[..., ::2]
        state = (torch.randn(1, 3, 5),)
    else:
        module = nn.LSTM(4, 5, 2, batch_first=batch_first)
        x = torch.randn(3, 1, 8)[..., ::2]
        state = (torch.randn(2, 3, 5), torch.randn(2, 3, 5))
    return module, (x if batch_first else x.transpose(0, 1)), state


def outputs(module, x, state):
    y, h = module(x, state[0] if type(module) is nn.GRU else state)
    return (y, h) if type(module) is nn.GRU else (y, *h)


def train(module, x, state):
    x, *state = [v.detach().requires_grad_() for v in (x, *state)]
    result = outputs(module, x, state)
    inputs = (x, *state, *module.parameters())
    loss = sum(t.square().sum() for t in result)
    grad = torch.autograd.grad(loss, inputs, create_graph=True)
    higher = torch.autograd.grad(sum(g.square().sum() for g in grad), inputs, retain_graph=True)
    again = torch.autograd.grad(loss, inputs, retain_graph=True)
    repeated = torch.autograd.grad(loss, inputs)
    return result, grad, higher, again, repeated


@pytest.mark.parametrize("kind", ["gru", "lstm"])
@pytest.mark.parametrize("batch_first", [True, False])
def test_recurrent_outputs_gradients_and_strides(kind, batch_first):
    original, x, h = fixture(kind, batch_first)
    module = recurrent.compile_modules(copy.deepcopy(original), "cpu", "aot_eager")
    expected, actual = train(original, x, h), train(module, x, h)
    for index, (group, ref) in enumerate(zip(actual, expected)):
        for got, want in zip(group, ref):
            # Double backward subtracts large terms. Allow one float32 rounding unit at
            # the scale of each whole Hessian-vector product for near-cancelling entries.
            atol = 3e-6
            if index == 2:
                atol += torch.finfo(want.dtype).eps * want.detach().abs().max().item()
            torch.testing.assert_close(got, want, rtol=2e-5, atol=atol)
    for got, want in zip(actual[0], expected[0]):
        assert got.stride() == want.stride()
    assert module.state_dict().keys() == original.state_dict().keys()


@pytest.mark.parametrize("grad_source", ["frozen", "no_grad", "input", "state", "weights"])
def test_gru_uses_longer_blocks_only_when_gradients_are_unneeded(monkeypatch, grad_source):
    torch.manual_seed(19)
    native = nn.GRU(1, 5, batch_first=True).requires_grad_(grad_source in ("no_grad", "weights"))
    optimized = recurrent.compile_modules(copy.deepcopy(native), "cpu", "aot_eager")
    x = torch.randn(2, 95, 1, requires_grad=grad_source == "input")
    hx = torch.randn(1, 2, 5, requires_grad=grad_source == "state")
    blocks = []

    def run(steps, *inputs):
        blocks.append(steps.size(0))
        return recurrent._gru_block(steps, *inputs)

    monkeypatch.setattr(recurrent, "_compiled", lambda function, backend: run)
    with torch.set_grad_enabled(grad_source != "no_grad"):
        actual = optimized(x, hx)
        expected = native(x, hx)
    want_blocks = [32, 32, 16, 8, 4, 2, 1] if grad_source in ("frozen", "no_grad") else [8] * 11 + [7]
    assert blocks == want_blocks
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)


def test_gru_reuses_frozen_graphs_when_training_and_evaluation_alternate():
    executions = 0

    def backend(graph, example_inputs):
        def run(*args):
            nonlocal executions
            executions += 1
            return graph(*args)

        return run

    module = recurrent.compile_modules(nn.GRU(1, 5, batch_first=True), "cpu", backend)
    x = torch.randn(2, 32, 1)
    hx = torch.randn(1, 2, 5)
    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(cache_size_limit=1):
            module.requires_grad_(False)
            frozen, _ = module(x, hx)
            module.requires_grad_(True)
            hx.requires_grad_()
            with torch.no_grad():
                evaluation, _ = module(x, hx)
            torch.testing.assert_close(evaluation, frozen)
            assert executions == 2

            training, _ = module(x, hx)
            training.sum().backward()
            assert hx.grad is not None and module.weight_ih_l0.grad is not None
            assert executions == 6  # Two long frozen blocks and four eight-step training blocks.
    finally:
        torch._dynamo.reset()
        recurrent._compiled.cache_clear()


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_recurrent_uses_current_weights_and_survives_copy_and_save(kind):
    original, x, _ = fixture(kind)
    module = recurrent.compile_modules(copy.deepcopy(original), "cpu", "aot_eager")
    first_call = module._compiled_call_impl
    assert recurrent.compile_modules(module, "cpu", "aot_eager")._compiled_call_impl is first_call
    for candidate in (module, copy.deepcopy(module)):
        buf = io.BytesIO()
        torch.save(candidate, buf)
        buf.seek(0)
        restored = torch.load(buf, weights_only=False)
        with torch.no_grad():
            restored.weight_ih_l0.add_(1)
            ref = copy.deepcopy(original)
            ref.load_state_dict(restored.state_dict())
            torch.testing.assert_close(restored(x)[0], ref(x)[0])
            torch.testing.assert_close(module(x)[0], original(x)[0])


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_recurrent_preserves_native_forward_ad_and_unsupported_calls(monkeypatch, kind):
    original, x, _ = fixture(kind)
    module = recurrent.compile_modules(copy.deepcopy(original), "cpu", "aot_eager")

    def unexpected(*args):
        raise AssertionError("a native recurrent call reached the compiled block")

    monkeypatch.setattr(recurrent, "_compiled", unexpected)
    def check_native(call):
        # oneDNN's LSTM JVP and bfloat16 primitives vary across CPU builds.
        try:
            expected = call(original)
        except RuntimeError as original_error:
            with pytest.raises(type(original_error)) as delegated:
                call(module)
            assert str(delegated.value) == str(original_error)
        else:
            torch.testing.assert_close(call(module), expected)

    tangent = torch.ones_like(x)

    def jvp(model):
        return torch.func.jvp(lambda v: model(v)[0], (x,), (tangent,))

    check_native(jvp)
    with torch.backends.mkldnn.flags(enabled=False):
        torch.testing.assert_close(jvp(module), jvp(original))
    with torch.inference_mode():
        torch.testing.assert_close(module(x)[0], original(x)[0])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        check_native(lambda model: model(x)[0])
    other_length = x[:, :1] if kind == "gru" else x.expand(-1, 3, -1)
    torch.testing.assert_close(module(other_length)[0], original(other_length)[0])
    with pytest.raises(RuntimeError):
        module(x[..., :0])
    # An unbatched input, a packed sequence and a later dtype change all use nn.RNNBase's own dispatch.
    torch.testing.assert_close(module(x[0])[0], original(x[0])[0])
    packed = nn.utils.rnn.pack_padded_sequence(x, [x.size(1)] * x.size(0), batch_first=True)
    torch.testing.assert_close(module(packed)[0].data, original(packed)[0].data)
    torch.testing.assert_close(module.double()(x.double())[0], original.double()(x.double())[0])


def test_recurrent_only_changes_selected_stock_forwards():
    small = nn.GRU(3, 4, batch_first=True)
    projected = nn.LSTM(4, 6, 2, proj_size=3, batch_first=True)
    custom = nn.GRU(1, 4, batch_first=True)
    custom.forward = lambda x: x + 1
    shared = nn.GRU(1, 4, batch_first=True)
    modules = nn.ModuleList([small, projected, custom, shared, shared])
    existing = nn.GRU(1, 4)
    existing._compiled_call_impl = existing.forward
    modules.append(existing)
    original_call = existing._compiled_call_impl
    original = custom.forward
    assert recurrent.compile_modules(modules, "cpu", "aot_eager") is modules
    assert small._compiled_call_impl is None and projected._compiled_call_impl is None
    assert custom.forward is original and modules[3] is modules[4]
    assert shared._compiled_call_impl is not None
    assert existing._compiled_call_impl is original_call


def test_public_recurrent_is_a_noop_without_a_gaudi_bridge(monkeypatch):
    monkeypatch.setattr(hpu_ops, "enable", lambda: None)
    monkeypatch.setattr(hpu_ops, "_STATE", {})
    module = nn.GRU(1, 4)
    assert hpu_ops.compile_recurrent(module) is module and module._compiled_call_impl is None


def test_shared_weights_keep_their_partial_derivatives():
    original, x, h = fixture("lstm")
    original.weight_ih_l1 = original.weight_hh_l1
    module = recurrent.compile_modules(copy.deepcopy(original), "cpu", "aot_eager")
    expected, actual = train(original, x, h), train(module, x, h)
    for got, want in zip(actual[2], expected[2]):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=3e-6)


def test_new_batch_shapes_after_the_compiler_cache_limit():
    original = nn.GRU(1, 5, batch_first=True).requires_grad_(False)
    module = recurrent.compile_modules(copy.deepcopy(original), "cpu", "aot_eager")
    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(cache_size_limit=1):
            for batch in (2, 3, 4):
                x = torch.randn(batch, 8, 1)
                torch.testing.assert_close(module(x)[0], original(x)[0])
    finally:
        torch._dynamo.reset()


class _Readout(nn.Module):
    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, x):
        output, _ = self.rnn(x)
        return output


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_recurrent_can_be_scripted_and_exported(kind):
    original, x, _ = fixture(kind)
    model = _Readout(recurrent.compile_modules(copy.deepcopy(original), "cpu", "aot_eager"))
    installed = model.rnn._compiled_call_impl
    with torch.no_grad():
        expected = original(x)[0]
        for converted in (torch.jit.script(model), torch.export.export(model, (x,), strict=True).module()):
            torch.testing.assert_close(converted(x), expected)
    assert installed is not None and model.rnn._compiled_call_impl is installed


@pytest.mark.parametrize("global_hook", [False, True])
def test_hooks_see_the_original_recurrent_module_and_arguments(global_hook, monkeypatch):
    original, x, _ = fixture("gru")
    model = recurrent.compile_modules(copy.deepcopy(original), "cpu", "aot_eager")
    seen = []

    def pre(module, args):
        seen.append((module, len(args)))
        return (args[0] + 0.3,)

    def unexpected(*args):
        raise AssertionError("a hooked recurrent call reached the compiled block")

    monkeypatch.setattr(recurrent, "_compiled", unexpected)
    expected = original(x + 0.3)[0]
    register = nn.modules.module.register_module_forward_pre_hook if global_hook else model.register_forward_pre_hook
    with register(pre):
        torch.testing.assert_close(model(x)[0], expected)
    assert seen == [(model, 1)]

    model.forward = lambda value: (value * 2, None)
    torch.testing.assert_close(model(x)[0], x * 2)
