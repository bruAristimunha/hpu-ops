"""hpu_ops.materialize on the CPU: lazy parameters allocated, plain models untouched (#68)."""
import pytest
import torch
from torch.nn.parameter import UninitializedParameter

import hpu_ops


def _uninit(model):
    return [n for n, p in model.named_parameters() if isinstance(p, UninitializedParameter)]


def test_lazy_linear_allocated():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyLinear(4))
    assert _uninit(model)
    out = hpu_ops.materialize(model, torch.randn(2, 3, 5))
    assert out is model
    assert _uninit(model) == []
    assert model[1].weight.shape == (4, 15)
    assert model(torch.randn(2, 3, 5)).shape == (2, 4)


def test_plain_model_no_forward():
    model = torch.nn.Linear(3, 2)
    weight = model.weight
    assert hpu_ops.materialize(model, torch.randn(1, 3)) is model
    assert model.weight is weight


def test_compile_materializes_and_wraps():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyLinear(4))
    with pytest.raises(Exception, match="hpu_backend"):
        hpu_ops.compile(model, torch.randn(2, 3, 5), device="cpu")
    assert _uninit(model) == []
    assert model[1].weight.shape == (4, 15)


def test_segmented_is_noop_off_gaudi():
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.ReLU())
    out, undo = hpu_ops.segmented(model)
    assert out is model
    undo()  # no hooks to remove, no habana stack to mark steps on
    assert model(torch.randn(1, 3)).shape == (1, 2)


def test_segmented_deep_hooks_every_submodule(monkeypatch):
    import sys
    import types

    marks = []
    fake = types.ModuleType("habana_frameworks.torch.core")
    fake.mark_step = lambda: marks.append(1)
    for name in ("habana_frameworks", "habana_frameworks.torch"):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, name, pkg)
    monkeypatch.setitem(sys.modules, "habana_frameworks.torch.core", fake)
    monkeypatch.setattr(hpu_ops, "_lazy", lambda: True)
    model = torch.nn.Sequential(torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.ReLU()),
                                torch.nn.Linear(2, 1))
    out, undo = hpu_ops.segmented(model, deep=True)
    assert out is model
    model(torch.randn(1, 3))
    assert len(marks) == 4  # inner Sequential, its Linear and ReLU, and the outer Linear
    undo()
    marks.clear()
    model(torch.randn(1, 3))
    assert marks == []


def test_compile_children_wraps_each_child():
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.ReLU())
    with pytest.raises(Exception, match="hpu_backend"):  # off-card: backend lookup at wrap time
        hpu_ops.compile_children(model, torch.randn(1, 3), device="cpu")


def test_compile_children_depth_and_match_select_modules(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    model = torch.nn.Sequential(
        torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.ReLU()), torch.nn.Linear(2, 1))
    hpu_ops.compile_children(model, device="cpu", depth=2, match="0.0")
    assert [m for m in model.modules() if m._compiled_call_impl is not None] == [model[0][0]]


def test_compile_children_keeps_module_containers_and_shared_children(monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = torch.nn.Linear(3, 3)
            self.paths = torch.nn.ModuleList([torch.nn.ModuleDict({"linear": self.shared, "act": torch.nn.Sigmoid()})])
            self.activation = torch.nn.Sequential(torch.nn.ReLU())

        def forward(self, x):
            for path in self.paths:
                x = path["act"](path["linear"](x))
            return self.shared(self.activation[0](x))

    model = Model()
    x = torch.randn(2, 3, requires_grad=True)
    keys = list(model.state_dict())
    expected = model(x)
    expected_grad, = torch.autograd.grad(expected.sum(), x)
    compiled_graphs = []

    def backend(graph, inputs):
        compiled_graphs.append(graph)
        return graph.forward

    real_compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: real_compile(fn, backend=backend, dynamic=False))
    hpu_ops.compile_children(model, device="cpu")
    actual = model(x)
    actual_grad, = torch.autograd.grad(actual.sum(), x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert compiled_graphs
    assert model.paths[0]["act"]._compiled_call_impl is not None
    assert model.paths[0]["linear"] is model.shared
    assert list(model.state_dict()) == keys


def test_inference_freezes_and_wraps():
    model = torch.nn.Sequential(torch.nn.Linear(3, 2))
    model.train()
    with pytest.raises(Exception, match="hpu_backend"):
        hpu_ops.inference(model, torch.randn(1, 3), device="cpu")
    assert not model.training  # frozen before the compile attempt
    assert all(not p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("outer_inference", [False, True])
def test_inference_runs_frozen_with_ordinary_outputs(monkeypatch, lazy, outer_inference):
    compile_fn = torch.compile
    monkeypatch.setattr(torch, "compile",
                        lambda model, **kwargs: compile_fn(model, backend="aot_eager", dynamic=False))
    model = torch.nn.LazyLinear(2) if lazy else torch.nn.Linear(3, 2)
    with torch.inference_mode(outer_inference):
        x = torch.randn(2, 3)
        run = hpu_ops.inference(model, x, device="cpu")
        result = run(x)
        assert torch.is_inference_mode_enabled() == outer_inference
    assert not result.is_inference() and not result.requires_grad
    assert all(not p.requires_grad and not p.is_inference() for p in model.parameters())
    torch.testing.assert_close(result, model(x))


def test_inference_accepts_lazy_weights_and_buffers_created_in_inference_mode(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: model)
    with torch.inference_mode():
        model = torch.nn.Sequential(torch.nn.LazyBatchNorm1d(), torch.nn.LazyLinear(2))
        x = torch.randn(2, 3)
    run = hpu_ops.inference(model, x, device="cpu")
    torch.testing.assert_close(run(x), model(x))


def test_inference_materializes_mutable_buffers_and_freezes_new_parameters(monkeypatch):
    class CachedLinear(torch.nn.LazyLinear):
        cls_to_become = None

        def initialize_parameters(self, x):
            super().initialize_parameters(x)
            self.scale = torch.nn.Parameter(torch.ones(self.out_features))
            self.register_buffer("calls", torch.tensor(0))

        def forward(self, x):
            self.calls.add_(1)
            return super().forward(x) * self.scale

    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: model)
    model = CachedLinear(2)
    x = torch.randn(3, 4)
    with torch.inference_mode():
        run = hpu_ops.inference(model, x, device="cpu")
    torch.testing.assert_close(run(x), model(x))
    assert not model.scale.requires_grad


def test_mixed_train_eval_modes_preserved():
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.LazyLinear(2))
    model.train()
    model[0].eval()
    assert model.training and not model[0].training
    hpu_ops.materialize(model, torch.randn(2, 4))
    assert model.training and not model[0].training
    assert model[1].weight.shape == (2, 4)


def test_lazy_batchnorm_buffers_allocated():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyBatchNorm1d())
    hpu_ops.materialize(model, torch.randn(2, 3, 5))
    assert model[1].running_mean.shape == (15,)


def test_unreached_lazy_module_raises():
    class Partial(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.LazyLinear(2)
            self.unused = torch.nn.LazyLinear(2)

        def forward(self, x):
            return self.used(x)

    with pytest.raises(RuntimeError, match="unused"):
        hpu_ops.materialize(Partial(), torch.randn(1, 3))
