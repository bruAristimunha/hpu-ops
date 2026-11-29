"""On a Gaudi card: the CPU executions of one training step and one inference forward per model, from strict mode.
    PT_HPU_LAZY_MODE=0|1 python3 tests/strict_sweep.py --family spd|bd [--models A,B] [--compile] [--out file.jsonl]
spd: the models of ``spd_diag.models.MODELS`` on a real batch of 32 of BNCI2014_001 (22 channels), cross-entropy.
bd: the braindecode zoo (``braindecode.models.util.models_mandatory_parameters``, the signal parameters of its tests),
random input of batch 32, mean-square loss; ``braindecode_kernels.patch_braindecode()`` after ``hpu_complex.enable()``.
Per model: one warm-up step (forward, backward, Adam), then ``hpu_ops.strict("report")`` over ``STEPS`` steps (counts
per step), the mean ms of ``TIMED`` synced steps without strict mode, and the inference_mode forward under strict
mode. A compiled model gets a fresh Dynamo cache and a training warm-up with block-level fallback counters.
``dynamo_graphs`` counts graph fragments submitted to the HPU backend and executions per timed forward.
A synchronized, unmonitored training step warms device recipes after strict diagnostics. Timing requires each
forward to execute a graph and no new Dynamo graph or HPU recipe during timing.
``strict_mode`` is the execution mode of ``step_rows`` and ``infer_rows``:
per-op checks run eagerly on the eager bridge, while ``--step-check`` keeps compilation active and reads block-level
fallback counters. One ``RESULT {json}`` line per model, also appended to ``--out``."""
import argparse
import contextlib
import gc
import json
import os
import subprocess
import sys
import time
import traceback
import warnings

import habana_frameworks.torch.core as htcore
import habana_frameworks.torch.hpu as hthpu
import torch

LAZY = os.environ.get("PT_HPU_LAZY_MODE") == "1"  # refreshed from the active bridge in main()
HPU = torch.device("hpu")
BATCH, STEPS, TIMED = 32, 3, 5
PER_OP = True  # --step-check: no dispatch mode, the counters read per block (the program as it runs unwatched)
SEGMENT = False  # --segment-topchild: mark_step after each top-level child (lazy graph segmentation)
AUTO_CHAIN = ("compiled", "lazy", "segmented")
BRIDGE = "1.21.4"


def sync():
    if LAZY:
        htcore.mark_step()
    hthpu.synchronize()


def rows(hpu_ops, per=1):
    return [dict(source=r[0], op=r[1], tensors=r[2], per_step=round(r[3] / per, 3), where=_short(r[4]))
            for r in hpu_ops.strict_report()]


def _short(where):
    for cut in ("site-packages/", "/src/_ext/", "/src/"):
        if cut in where:
            return where.split(cut)[-1]
    return where


def build_spd(names):
    from spd_diag import protocol as P
    from spd_diag.cache import open_cache
    from spd_diag.models import MODELS

    cache = open_cache("BNCI2014_001")
    info, sd = cache.info, cache.subject(cache.subjects[0], "X")
    X = torch.as_tensor(sd.X[:BATCH], dtype=torch.float32)
    X = X / X.std()
    y = torch.as_tensor(sd.y[:BATCH]).long()

    def make(name):
        torch.manual_seed(0)
        model = P.build(name, X.shape[1], info, None)
        xb = model.fixed_input(X) if hasattr(model, "fixed_input") else X
        if hasattr(model, "fit_graph"):
            model.fit_graph(X)
        return model, xb, y, "ce"

    return (names or sorted(MODELS)), make


def build_bd(names):
    try:
        from braindecode.models.util import _get_signal_params
    except ImportError:  # moved to the test package (braindecode master, Nov 2026)
        from test.unit_tests.models._fixtures import _get_signal_params
    from braindecode.models.util import models_dict, models_mandatory_parameters

    specs = {name: (required, params) for name, required, params in models_mandatory_parameters}

    def make(name):
        torch.manual_seed(0)
        required, params = specs[name]
        sp = _get_signal_params(params, required)
        model = models_dict[name](**sp)
        full = _get_signal_params(params)
        n_chans = sp.get("n_chans") or (len(sp["chs_info"]) if "chs_info" in sp else full["n_chans"])
        n_times = sp.get("n_times") or full["n_times"]
        X = torch.randn(BATCH, n_chans, n_times)
        return model, X, None, "mse"

    return (names or [n for n, _, _ in models_mandatory_parameters]), make


def _floating(out):
    if isinstance(out, torch.Tensor):
        return [out] if out.is_floating_point() else []
    if isinstance(out, dict):
        out = list(out.values())
    if not isinstance(out, (list, tuple)):
        return []
    found = []
    for o in out:
        found += _floating(o)
    return found


def first_tensor(out):
    """The tensor the loss trains on: the first floating tensor that requires grad, else the
    first floating tensor (a target computed from the input alone, e.g. NeuroRVQTokenizer's
    element 0, cannot take a backward)."""
    tensors = _floating(out)
    for t in tensors:
        if t.requires_grad:
            return t
    return tensors[0] if tensors else None


def run(name, make, hpu_ops, compiled):
    mode = "compile" if compiled else ("lazy" if LAZY else "eager")
    row = dict(model=name, mode=mode, batch=BATCH, bridge=BRIDGE, strict_per_op=PER_OP,
               strict_mode="eager" if compiled and PER_OP else mode)
    stage = "build"
    seg_handles = []
    try:
        model, X, y, loss_kind = make(name)
        hpu_ops.materialize(model, X)  # lazy parameters allocated on the CPU (#68)
        model = model.to(HPU).train()
        if SEGMENT and LAZY:  # one lazy graph per top-level child (BBL, BrainTokenizer, VEMG2Pose)
            _, seg_undo = hpu_ops.segmented(model)
            seg_handles = [seg_undo]
        xb = X.to(HPU)
        yb = y.to(HPU) if y is not None else None
        fwd = model
        if compiled:
            stage = "compile"
            if LAZY:
                raise RuntimeError("compiled census requires PT_HPU_LAZY_MODE=0")
            from habana_frameworks.torch.hpu.metrics import metric_global

            torch.compiler.reset()
            hpu_backend = torch._dynamo.lookup_backend("hpu_backend")
            graph_count = 0
            graph_runs = 0
            recipes = metric_global("graph_compilation")
            row["dynamo_graphs"] = {}

            def backend(graph, inputs):
                nonlocal graph_count
                run_graph = hpu_backend(graph, inputs)
                graph_count += 1

                def execute(*args, **kwargs):
                    nonlocal graph_runs
                    result = run_graph(*args, **kwargs)
                    graph_runs += 1
                    return result

                return execute

            fwd = torch.compile(model, backend=backend, dynamic=False)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, 1e-3) if params else None

        def step(forward=fwd):
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            out = first_tensor(forward(xb))
            if out is None:
                raise RuntimeError("sweep: the model returned no floating tensor to train on")
            if loss_kind == "ce" and out.dim() == 2:
                loss = torch.nn.functional.cross_entropy(out, yb)
            else:
                loss = out.float().square().mean()
            loss.backward()
            if LAZY:
                htcore.mark_step()
            if opt is not None:
                opt.step()
            if LAZY:
                htcore.mark_step()
            return loss

        # A model can still exhaust its own cache. Its eager fallback must not enter the timing.
        compile_limits = (torch._dynamo.config.patch(fail_on_cache_limit_hit=True)
                          if compiled else contextlib.nullcontext())
        with compile_limits, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stage = "warm-up"
            hpu_ops.strict_reset()
            if compiled:
                with hpu_ops.strict("report", per_op=False):  # per-op attribution forces eager execution
                    step()
                    sync()
                row["trace_rows"] = rows(hpu_ops)
                row["dynamo_graphs"]["train_warmup"] = graph_count
                if not graph_count:
                    raise RuntimeError("Dynamo submitted no training graph to hpu_backend during warm-up")
                hpu_ops.strict_reset()
            else:
                step()
                sync()
            stage = "strict steps"
            with hpu_ops.strict("report", per_op=PER_OP):
                for _ in range(STEPS):
                    keep = step()
                sync()
            row["step_rows"] = rows(hpu_ops, STEPS)
            hpu_ops.strict_reset()
            timed_forward = fwd
            if compiled:
                stage = "timing warm-up"
                before_warmup = dict(recipes.stats())["TotalNumber"]
                step()
                sync()
                before_recipes = dict(recipes.stats())["TotalNumber"]
                row["bridge_recipe_compilations"] = {"timing_warmup": before_recipes - before_warmup}
                before_timing = graph_count
                timed_runs = []

                def timed_forward(x):
                    before = graph_runs
                    result = fwd(x)
                    timed_runs.append(graph_runs - before)
                    return result

            stage = "timed steps"
            t = time.perf_counter()
            for _ in range(TIMED):
                keep = step(timed_forward)
            sync()
            ms = round((time.perf_counter() - t) / TIMED * 1e3, 2)
            if compiled:
                new_graphs = graph_count - before_timing
                new_recipes = dict(recipes.stats())["TotalNumber"] - before_recipes
                row["dynamo_graphs"].update(timed_new=new_graphs, timed_executions=timed_runs)
                row["bridge_recipe_compilations"]["timed"] = new_recipes
                if not all(timed_runs) or new_graphs or new_recipes:
                    raise RuntimeError(f"unstable compiled timing: {timed_runs} graph executions per forward, "
                                       f"{new_graphs} new Dynamo graphs and {new_recipes} new HPU recipes")
            row["ms_per_step"] = ms
            del keep
            stage = "inference"
            model.eval()
            with torch.inference_mode():
                fwd(xb)  # inference can compile a graph of its own
                sync()
                if compiled:
                    row["dynamo_graphs"]["infer_warmup_new"] = graph_count - before_timing
                with hpu_ops.strict("report", per_op=PER_OP):
                    out = fwd(xb)
                    sync()
                row["infer_rows"] = rows(hpu_ops)
                hpu_ops.strict_reset()
                del out
        row["cpu_warnings"] = sorted({str(w.message)[:200] for w in caught if "CPU" in str(w.message)
                                      or "cpu" in str(w.message)})
        row["status"] = "ok"
    except Exception as e:  # noqa: BLE001  (a failing model is a row, not a crash)
        hpu_ops.strict_reset()
        row.update(status="error", stage=stage, error=repr(e)[:500],
                   where=[f"{_short(f.filename)}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)][-5:])
    finally:
        for undo in seg_handles:
            undo()
        gc.collect()
    return row


def _auto_row(args, name):
    """The first working mode for one model, each in its own process (lazy mode is process-global).

    The chain is compiled (static), lazy, segmented lazy. A transient device-acquire failure
    (``synStatus 8``) is retried once after a settle delay; every other failure advances."""
    attempts = []
    last = None
    for mode in AUTO_CHAIN:
        for attempt in range(2):
            env = dict(os.environ)
            env["PT_HPU_LAZY_MODE"] = "0" if mode == "compiled" else "1"
            command = [sys.executable, os.path.abspath(__file__), "--family", args.family,
                       "--models", name]
            if mode == "compiled":
                command.append("--compile")
            if mode == "segmented":
                command.append("--segment-topchild")
            if args.step_check:
                command.append("--step-check")
            def _text(value):
                if value is None:
                    return ""
                return value.decode(errors="replace") if isinstance(value, bytes) else value

            try:
                proc = subprocess.run(command, capture_output=True, text=True, timeout=3600, env=env)
                output, code = proc.stdout + proc.stderr, proc.returncode
            except subprocess.TimeoutExpired as e:
                output = _text(e.stdout) + _text(e.stderr)
                code = "timeout"
            plugins = next((line[8:] for line in output.splitlines() if line.startswith("PLUGINS ")), "")
            row = None
            for line in output.splitlines():
                if line.startswith("RESULT "):
                    try:
                        row = json.loads(line[7:])
                    except json.JSONDecodeError:
                        row = None
            if row is None:
                tail = output.strip().splitlines()[-1][:300] if output.strip() else "no output"
                row = dict(model=name, mode=mode, batch=BATCH, bridge=BRIDGE, status="crashed",
                           error=f"child exit {code}: {tail}")
            if code == "timeout":
                row = dict(model=name, mode=mode, batch=BATCH, bridge=BRIDGE, status="crashed",
                           error=f"child timed out after printing: {output.strip()[-200:]}")
            attempts.append(dict(mode=mode, status=row.get("status"), ms_per_step=row.get("ms_per_step"),
                                 error=(row.get("error") or "")[:200]))
            last = row
            if row.get("status") == "ok":
                row["auto_chosen"] = mode
                row["auto_attempts"] = attempts
                row["auto_plugins"] = plugins
                return row
            if attempt == 0 and "synStatus 8" in ((row.get("error") or "") + output):
                time.sleep(20)
                continue
            break
    if last is not None:
        last["auto_chosen"] = None
        last["auto_attempts"] = attempts
    return last


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=("spd", "bd"), required=True)
    parser.add_argument("--models", default="")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--out", default="")
    parser.add_argument("--step-check", action="store_true",
                        help="strict(per_op=False): no dispatch mode at all, bridge and hpu_complex counters per block")
    parser.add_argument("--resume", action="store_true",
                        help="skip the models --out has; a model started and never finished is recorded as crashed")
    parser.add_argument("--segment-topchild", action="store_true",
                        help="lazy: mark_step after each top-level child module (one graph per child)")
    parser.add_argument("--auto", action="store_true",
                        help="per model, subprocesses: compiled (static), then lazy, then segmented lazy")
    args = parser.parse_args()
    if args.auto and (args.compile or args.segment_topchild):
        parser.error("--auto chooses the mode; it cannot be combined with --compile or --segment-topchild")
    global PER_OP, SEGMENT, LAZY
    PER_OP = not args.step_check
    SEGMENT = args.segment_topchild
    import hpu_complex

    hpu_complex.enable()
    import hpu_ops

    LAZY = hpu_ops.tpc.lazy_mode()
    hpu_ops.enable()
    if args.family == "bd":
        import braindecode_kernels

        braindecode_kernels.patch_braindecode()
    names = [n for n in args.models.split(",") if n]
    names, make = (build_spd if args.family == "spd" else build_bd)(names)
    names = dict.fromkeys(names)
    print("PLUGINS", hpu_ops.__file__, hpu_complex.__file__, "lazy", LAZY, "compile", args.compile, "models",
          len(names), flush=True)
    mode = "auto" if args.auto else ("compile" if args.compile else ("lazy" if LAZY else "eager"))
    done, started = set(), set()
    if args.resume and os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            (started if r.get("status") == "started" else done).add(r["model"])
    for name in names:
        if name in done:
            continue
        if name in started:  # the process died in this model (abort, segfault, timeout)
            row = dict(family=args.family, model=name, mode=mode, batch=BATCH, bridge=BRIDGE, status="crashed",
                       error="the process died while running this model")
        else:
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(dict(model=name, status="started")) + "\n")
            row = _auto_row(args, name) if args.auto else dict(family=args.family, **run(name, make, hpu_ops, args.compile))
        line = json.dumps(row, default=str)
        print("RESULT " + line, flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
