"""Exercise the sweep CLI with real Dynamo and a CPU backend in place of Gaudi."""
import json
import sys
from collections import Counter
from types import ModuleType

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
    runs = Counter()
    built = []

    def backend(graph, inputs):
        def run(*args):
            runs[built[-1], torch.is_grad_enabled()] += 1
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
        tick = 0

        def forward(self, x):
            self.tick += 1
            out = super().forward(x)
            if self.tick == 1:
                return out.sin()
            if self.tick == 2:
                return out.cos()
            return out.exp()

    def make(name):
        built.append(name)
        model = (Changing if name == "changing" else Model)(len(built))
        if name == "disabled":
            model.forward = torch.compiler.disable(model.forward)
        return model, torch.ones(2, len(built)), None, "mse"

    monkeypatch.setattr(sweep, "build_spd", lambda names: (names, make))
    out = tmp_path / "rows.jsonl"
    out.write_text('{"model":"finished","status":"ok"}\n{"model":"interrupted","status":"started"}\n')
    argv = ["strict_sweep.py", "--family", "spd", "--models", "finished,interrupted,A,B,A,C,disabled,changing",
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
    assert built == ["A", "B", "C", "disabled", "changing"]
    assert rows["interrupted"]["status"] == "crashed"
    for name in ("A", "B", "C"):
        row = rows[name]
        assert row["status"] == "ok" and row["ms_per_step"] >= 0
        assert row["dynamo_graphs"]["train_warmup"] > 0 and row["dynamo_graphs"]["timed_new"] == 0
        assert row["strict_mode"] == ("compile" if step_check else "eager")
        assert runs[name, True] == (3 if step_check else 2)
        assert runs[name, False] == (2 if step_check else 1)
    assert rows["disabled"]["status"] == "error" and "ms_per_step" not in rows["disabled"]
    assert rows["changing"]["stage"] == "timed steps" and "ms_per_step" not in rows["changing"]


def test_inventory_attributes_eager_checks_and_compiled_warmup():
    from strict_inventory import collect

    observed = dict(source="bridge fallback", op="test", tensors="", per_step=1, where="model")
    results = [dict(model="A", family="spd", mode="compile", strict_mode="eager",
                    trace_rows=[observed], step_rows=[observed])]
    entry = collect(results)["bridge fallback", "test"]
    assert entry["models"]["compile"] == {"A"} and entry["models"]["eager"] == {"A"}
    assert entry["per_step"] == {"eager": [1]}
