"""Exercise the sweep CLI with real Dynamo and a CPU backend in place of Gaudi."""
import json
import sys
import time
from collections import Counter
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch._dynamo.backends import registry

import hpu_ops


@pytest.mark.parametrize("step_check", [False, True])
def test_compile_census_attributes_each_model(monkeypatch, tmp_path, step_check):
    for name in ("habana_frameworks", "habana_frameworks.torch", "habana_frameworks.torch.core",
                 "habana_frameworks.torch.hpu"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    import strict_sweep as sweep

    plugin = ModuleType("hpu_complex")
    plugin.enable, plugin.__file__ = lambda: None, __file__
    monkeypatch.setitem(sys.modules, "hpu_complex", plugin)
    monkeypatch.setattr(hpu_ops, "enable", lambda: None)
    monkeypatch.delenv("PT_HPU_LAZY_MODE", raising=False)
    monkeypatch.setattr(sweep, "HPU", torch.device("cpu"))
    monkeypatch.setattr(sweep, "sync", lambda: None)
    monkeypatch.setattr(sweep, "STEPS", 1)
    monkeypatch.setattr(sweep, "TIMED", 1)
    runs, recipes = Counter(), Counter()
    metrics = ModuleType("habana_frameworks.torch.hpu.metrics")
    metrics.metric_global = lambda name: SimpleNamespace(stats=lambda: [("TotalNumber", recipes[name])])
    monkeypatch.setitem(sys.modules, metrics.__name__, metrics)
    built = []
    timing = False
    stance = None

    def clock():
        nonlocal timing, stance
        timing = not timing
        if built[-1] == "skipped":
            if timing:
                stance = torch.compiler.set_stance("force_eager")
            else:
                stance.__exit__(None, None, None)
        return time.perf_counter()

    monkeypatch.setattr(sweep, "time", SimpleNamespace(perf_counter=clock))

    def backend(graph, inputs):
        def run(*args):
            name, train = built[-1], torch.is_grad_enabled()
            runs[name, train] += 1
            if train and (runs[name, train] == 2 or name == "recipe_change"):
                recipes["graph_compilation"] += 1
            return graph(*args)
        return run

    monkeypatch.setitem(registry._BACKENDS, "hpu_backend", None)
    monkeypatch.setitem(registry._COMPILER_FNS, "hpu_backend", backend)

    class Model(torch.nn.Module):
        def __init__(self, size):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(size))

        def forward(self, x):
            return x * self.weight

    class Changing(Model):
        def forward(self, x):
            out = super().forward(x)
            return out.sin() if timing else out.cos()

    def make(name):
        nonlocal timing
        timing = False
        built.append(name)
        model = (Changing if name == "changing" else Model)(len(built))
        if name == "disabled":
            model.forward = torch.compiler.disable(model.forward)
        return model, torch.ones(2, len(built)), None, "mse"

    monkeypatch.setattr(sweep, "build_spd", lambda names: (names, make))
    out = tmp_path / "rows.jsonl"
    out.write_text('{"model":"finished","status":"ok"}\n{"model":"interrupted","status":"started"}\n')
    names = "finished,interrupted,A,B,A,C,disabled,changing,skipped,recipe_change"
    argv = ["strict_sweep.py", "--family", "spd", "--models", names,
            "--compile", "--resume", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv + (["--step-check"] if step_check else []))
    torch.compiler.reset()
    try:
        with torch._dynamo.config.patch(cache_size_limit=2, accumulated_cache_size_limit=2):
            assert sweep.main() == 0
            first_run = out.read_text()
            assert sweep.main() == 0
            assert out.read_text() == first_run
    finally:
        torch.compiler.reset()
    rows = {r["model"]: r for r in map(json.loads, out.read_text().splitlines()) if r["status"] != "started"}
    assert built == ["A", "B", "C", "disabled", "changing", "skipped", "recipe_change"]
    assert rows["interrupted"]["status"] == "crashed"
    for name in ("A", "B", "C"):
        row = rows[name]
        assert row["status"] == "ok" and row["ms_per_step"] >= 0
        assert row["dynamo_graphs"]["train_warmup"] > 0 and row["dynamo_graphs"]["timed_new"] == 0
        assert row["strict_mode"] == ("compile" if step_check else "eager")
        assert row["dynamo_graphs"]["timed_executions"] == [1]
        assert row["bridge_recipe_compilations"] == {"timing_warmup": int(not step_check), "timed": 0}
        assert runs[name, True] == (4 if step_check else 3)
        assert runs[name, False] == (2 if step_check else 1)
    assert rows["disabled"]["status"] == "error" and "ms_per_step" not in rows["disabled"]
    for name in ("changing", "skipped", "recipe_change"):
        assert rows[name]["stage"] == "timed steps" and "ms_per_step" not in rows[name]
    assert rows["changing"]["dynamo_graphs"]["timed_new"] > 0
    assert rows["skipped"]["dynamo_graphs"]["timed_executions"] == [0]
    assert rows["recipe_change"]["bridge_recipe_compilations"]["timed"] == 1


def test_inventory_attributes_eager_checks_and_compiled_warmup():
    from strict_inventory import collect

    observed = dict(source="bridge fallback", op="test", tensors="", per_step=1, where="model")
    results = [dict(model="A", family="spd", mode="compile", strict_mode="eager",
                    trace_rows=[observed], step_rows=[observed])]
    entry = collect(results)["bridge fallback", "test"]
    assert entry["models"]["compile"] == {"A"} and entry["models"]["eager"] == {"A"}
    assert entry["per_step"] == {"eager": [1]}


def test_model_parity_executes_a_graph_for_each_model(monkeypatch):
    from test_adversarial_h_cpu import _import_gaudi_script

    parity = _import_gaudi_script("model_parity", monkeypatch)
    monkeypatch.setattr(parity, "HPU", torch.device("cpu"))
    monkeypatch.setattr(parity, "sync", lambda: None)
    submitted, executions = Counter(), Counter()
    bridge = ModuleType("habana_frameworks.torch.dynamo.compile_backend")
    recipes = SimpleNamespace(graph_launch=lambda: None)
    bridge._recipe_compiler_C = recipes
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)

    class CPURecipe(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            recipes.graph_launch()
            ctx.backward_recipe = name != "eager_backward"
            return x

        @staticmethod
        def backward(ctx, grad):
            if ctx.backward_recipe:
                recipes.graph_launch()
            return grad

    def backend(graph, inputs):
        submitted[name] += 1

        def run(*args):
            executions[name] += 1
            output = graph(*args)
            if name == "eager_graph":
                return output
            return tuple(CPURecipe.apply(t) for t in output)

        return run

    backend._tags = ()  # Dynamo lists registered backends by these tags.
    monkeypatch.setitem(registry._BACKENDS, "hpu_backend", None)
    monkeypatch.setitem(registry._COMPILER_FNS, "hpu_backend", backend)
    sizes = {"small": 2, "medium": 3, "large": 5, "disabled": 7, "eager_graph": 9, "eager_backward": 11}

    class Model(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(width, 2))

        def forward(self, xb):
            return xb @ self.weight

    def make(name, ctx, device):
        model = Model(sizes[name])
        if name == "disabled":
            model.forward = torch.compiler.disable(model.forward)
        return model, torch.ones(32, sizes[name]), 0

    monkeypatch.setattr(parity, "make", make)
    ctx = SimpleNamespace(nb=1, y=torch.zeros(32, dtype=torch.long))
    rows = {}
    torch.compiler.reset()
    try:
        with torch._dynamo.config.patch(cache_size_limit=2, accumulated_cache_size_limit=2):
            for name in sizes:
                rows[name] = parity.part_compile(name, ctx)
    finally:
        torch.compiler.reset()

    observed = {name: (row["status"], executions[name]) for name, row in rows.items()}
    assert observed == {"small": ("ok", 1), "medium": ("ok", 1), "large": ("ok", 1), "disabled": ("fail", 0),
                        "eager_graph": ("fail", 1), "eager_backward": ("fail", 1)}
    for name in sizes:
        assert rows[name]["dynamo_graphs"] == {"captured": submitted[name], "executed": executions[name]}
        assert rows[name]["recipe_launches"] == {"forward": int(name not in ("disabled", "eager_graph")),
                                                 "backward": int(name in ("small", "medium", "large"))}
