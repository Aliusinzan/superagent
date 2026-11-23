"""Experiment executor, basic (module 1.9).

Each experiment runs in a fresh subprocess (`python -m superagent.executor <exp_dir>`) with a timeout.

Run directory layout the worker reads:
    run/spec.json, run/data/train.parquet, run/data/val.parquet (optional), run/folds.json + folds.npy,
    run/sealed/test_X.parquet (read only to write test predictions)
Runner contract (every family): exps/<id>/ holds
    config.json, oof.npy, test_pred.npy, cv.json, log.txt, model.pkl   (or error.json on failure)
and the parent writes exps/<id>/result.json with status ok | failed:oom | failed:timeout | failed:error.

A CUDA out-of-memory error is retried once with the batch halved (and gradient accumulation doubled for families
that train with it); only when the config has `batch_size`; a second OOM is `failed:oom`. Both are logged. A job past its timeout is killed
together with every process it started.

Limits (module 3.1, `sandbox.py`): the worker runs in its experiment folder, under a Job Object memory cap
(an allocation past it fails -> `failed:memory`, not retried), with no network (in-process guard, offline hubs,
no secrets in its environment; a firewall rule on the sandbox interpreter when installed). What was active is
recorded in result.json under "sandbox".

Orphans: the worker watches the PID of the process that started it (env SA_OWNER_PID) and exits when that
process dies, so killing the CLI cannot leave a worker writing into exps/<id>/. As a second guard, the parent
records the worker in exps/<id>/worker.pid and kills any live worker found there before starting a new one.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

EXIT_OOM = 3
EXIT_MEMORY = 5
_META_KEYS = {"plugin", "screen"}  # executor-only keys, removed before the config reaches pipelines.build


def _is_oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def _is_ram_exhausted(exc: BaseException) -> bool:
    """Host memory (the job cap), as opposed to GPU memory: MemoryError, numpy's _ArrayMemoryError, bad_alloc."""
    return isinstance(exc, MemoryError) or "bad_alloc" in str(exc) or "unable to allocate" in str(exc).lower()


def _kill_stale_worker(exp_dir: Path) -> bool:
    """Kill a worker left running in exp_dir by a dead parent. True if one was killed."""
    pid_file = exp_dir / "worker.pid"
    if not pid_file.exists():
        return False
    import psutil
    try:
        proc = psutil.Process(int(pid_file.read_text(encoding="utf-8").strip()))
        cmd = " ".join(proc.cmdline())
    except (ValueError, psutil.Error):
        pid_file.unlink(missing_ok=True)
        return False
    if "superagent.executor" not in cmd or exp_dir.name not in cmd:  # PID reused by something else
        pid_file.unlink(missing_ok=True)
        return False
    procs = [proc] + proc.children(recursive=True)
    for q in procs:
        try:
            q.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=30)
    pid_file.unlink(missing_ok=True)
    return True


def _watch_owner() -> None:
    """Worker side: exit as soon as the owning parent process is gone."""
    owner = os.environ.get("SA_OWNER_PID")
    if not owner:
        return
    import threading

    import psutil
    try:
        proc = psutil.Process(int(owner))
    except (ValueError, psutil.Error):
        os._exit(4)

    def loop():
        while True:
            try:
                if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                    break
            except psutil.Error:
                break
            time.sleep(2)
        print("[worker] owner process gone, exiting", flush=True)
        os._exit(4)

    threading.Thread(target=loop, daemon=True).start()


def run_experiment(run_dir: Path, exp_id: str, config: dict, timeout_s: float = 3600,
                   oom_retries: int = 1, mem_cap_gb: float | None = None, subdir: str = "exps") -> dict:
    """Run one experiment in a subprocess; return (and write) its result.json. A stack (a logistic regression
    over finished members' saved predictions) runs in-process. `subdir` other than "exps" (portfolio screens,
    `<run>/screen/`) keeps the experiment out of the leaderboard and selection."""
    if config.get("family") == "stack":
        from .stack import run_stack_experiment
        return run_stack_experiment(Path(run_dir), exp_id, config)
    exp_dir = Path(run_dir) / subdir / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    from .state import atomic_write_json
    config = dict(config)
    if _kill_stale_worker(exp_dir):
        with open(exp_dir / "log.txt", "a", encoding="utf-8") as log:
            log.write("--- killed a stale worker left by a previous parent\n")
    attempts = []
    t0 = time.time()
    for attempt in range(oom_retries + 1):
        for f in ("error.json", "cv.json"):
            (exp_dir / f).unlink(missing_ok=True)
        atomic_write_json(exp_dir / "config.json", config)
        status, sandbox = _spawn(exp_dir, timeout_s, mem_cap_gb, attempt)
        attempts.append({"attempt": attempt, "status": status, "config": config})
        if status != "failed:oom" or family_param(config.get("family"), "batch_size", config) is None                 or attempt == oom_retries:
            if status == "failed:oom":
                print(f"[executor] {exp_id}: CUDA out of memory at batch {config.get('batch_size')}; "
                      f"failed:oom after {attempt + 1} attempt(s), the run continues", flush=True)
            break
        config = _halved(config)
        print(f"[executor] {exp_id}: CUDA out of memory; retry with batch {config['batch_size']}", flush=True)
    result = {"exp_id": exp_id, "status": status, "minutes": round((time.time() - t0) / 60, 3),
              "attempts": attempts, "config": config, "sandbox": sandbox}
    if status == "ok":
        result["cv"] = json.loads((exp_dir / "cv.json").read_text(encoding="utf-8"))
    elif (exp_dir / "error.json").exists():
        result["error"] = json.loads((exp_dir / "error.json").read_text(encoding="utf-8"))
    atomic_write_json(exp_dir / "result.json", result)
    return result


_NO_DEFAULT = object()


def family_param(family: str | None, name: str, config: dict | None = None):
    """The value of runner parameter `name` for a config: the config's own value, else the family's default.
    None when the family does not take the parameter (or is unknown to this process, e.g. a test plugin, and the
    config does not set it). `_NO_DEFAULT` when it is taken but has no default."""
    import inspect

    from .pipelines import FAMILIES
    if config is not None and name in config:
        return config[name]
    cls = FAMILIES.get(family)
    try:
        p = inspect.signature(cls.__init__).parameters.get(name) if cls is not None else None
    except (TypeError, ValueError):
        p = None
    if p is None:
        return None
    return _NO_DEFAULT if p.default is inspect.Parameter.empty else p.default


def _halved(config: dict) -> dict:
    """The OOM retry config: half the batch (the config's, else the family's default); gradient accumulation doubled
    only for a family that takes it (frozen-encoder families only embed in batches: a smaller batch is the fix)."""
    fam = config.get("family")
    out = dict(config)
    out["batch_size"] = max(1, int(family_param(fam, "batch_size", config)) // 2)
    from .pipelines import FAMILIES
    # a family only the worker knows (plugin) keeps the old rule: accumulation doubled
    if fam not in FAMILIES or family_param(fam, "grad_accum", config) is not None:
        out["grad_accum"] = int(config.get("grad_accum", 1)) * 2
    return out


def _spawn(exp_dir: Path, timeout_s: float, mem_cap_gb: float | None = None, attempt: int = 0) -> tuple[str, dict]:
    from .sandbox import Sandbox
    env = dict(os.environ, PYTHONIOENCODING="utf-8", SA_OWNER_PID=str(os.getpid()), SA_EXP_ATTEMPT=str(attempt))
    box = Sandbox(mem_cap_gb=mem_cap_gb)
    with open(exp_dir / "log.txt", "a", encoding="utf-8") as log:
        log.write(f"--- start {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log.flush()
        proc = box.popen(["-m", "superagent.executor", str(exp_dir.resolve())], cwd=exp_dir, stdout=log, env=env)
        (exp_dir / "worker.pid").write_text(str(proc.pid), encoding="utf-8")
        try:
            code = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            box.kill_tree()
            log.write(f"--- killed at timeout {timeout_s}s\n")
            code = None
        finally:
            box.close()
            (exp_dir / "worker.pid").unlink(missing_ok=True)
        report = box.report()
        log.write(f"--- sandbox {json.dumps(report)}\n")
    if code is None:
        return "failed:timeout", report
    if code == 0 and (exp_dir / "cv.json").exists():
        return "ok", report
    return {EXIT_OOM: "failed:oom", EXIT_MEMORY: "failed:memory"}.get(code, "failed:error"), report


# ----------------------------------------------------------------------------- worker side

def _load_plugin(ref: str) -> None:
    """Import a module that registers extra families (tests now, generated code in Tier 3)."""
    import importlib
    import importlib.util
    p = Path(ref)
    if p.suffix == ".py" and p.exists():
        spec = importlib.util.spec_from_file_location(f"sa_plugin_{p.stem}", p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    else:
        importlib.import_module(ref)


FAULT_ENV = "SA_FAULT_INJECT"


class InjectedOutOfMemoryError(RuntimeError):
    """Raised only by the fault suite's hook below (case 10); classified like torch's CUDA OOM."""


def _inject_faults(exp_id: str, config: dict) -> None:
    """Fault-suite hook (`faults/suite.py`, case 10). Inert unless env SA_FAULT_INJECT is set, which only the
    suite does. JSON: {"oom_first": [exp-id patterns], "oom_always": [patterns]}: the matching worker raises a
    CUDA out-of-memory error, on its first attempt only (oom_first) or on every attempt (oom_always)."""
    raw = os.environ.get(FAULT_ENV)
    if not raw:
        return
    import fnmatch
    spec = json.loads(raw)
    first = os.environ.get("SA_EXP_ATTEMPT", "0") == "0"

    def hit(key: str) -> bool:
        return any(fnmatch.fnmatchcase(exp_id, pat) for pat in spec.get(key, []))
    on_gpu = str(config.get("device", "auto")) != "cpu"  # a CUDA error cannot happen on the CPU
    if on_gpu and (hit("oom_always") or (first and hit("oom_first"))):
        raise InjectedOutOfMemoryError("CUDA out of memory (injected by the fault suite, SA_FAULT_INJECT)")


def worker(exp_dir: Path) -> int:
    import pandas as pd

    from . import folds as F
    from .evaluate import apply_decision, cross_validate, final_fit_rows
    from .metrics import get_metric
    from .pipelines import build
    from .seal import load_sealed_test
    from .state import atomic_write_json
    from .task import TARGET_COL, TaskSpec

    exp_dir = Path(exp_dir)
    run_dir = exp_dir.parent.parent
    config = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    try:
        from .encoders import enable_cache
        enable_cache(run_dir / "cache" / "embeddings")  # frozen encoders: one pass per row for the whole run
        if config.get("plugin"):
            _load_plugin(config["plugin"])
        cfg = {k: v for k, v in config.items() if k not in _META_KEYS}
        _inject_faults(exp_dir.name, config)
        spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
        train = pd.read_parquet(run_dir / "data" / "train.parquet")
        vp = run_dir / "data" / "val.parquet"
        val = pd.read_parquet(vp) if vp.exists() else None
        plan = F.load(run_dir)
        metric = get_metric(spec.metric)
        print(f"[worker] {cfg.get('name', cfg['family'])}: train {len(train)}, val {0 if val is None else len(val)}",
              flush=True)
        if config.get("screen"):  # portfolio screen (portfolio.py): subsample score only, nothing to package
            from .portfolio import screen_cv
            res = screen_cv(cfg, spec, train, plan, metric, config["screen"])
            res.update(metric=metric.name, screen=config["screen"])
            atomic_write_json(exp_dir / "cv.json", res)
            print(f"[worker] screen CV {res['mean']:.4f} ± {res['se']:.4f} on {res['rows']} rows", flush=True)
            return 0
        res = cross_validate(cfg, spec, train, val, plan, metric)
        np.save(exp_dir / "oof.npy", res.pop("oof"))
        if "val_proba" in res:
            np.save(exp_dir / "val_proba.npy", res.pop("val_proba"))
        # final model: train incl. holdout; val only when pooling is allowed (data-split contract, folds.py)
        full = final_fit_rows(train, val, plan)
        model = build(cfg, spec).fit(full[spec.feature_cols], full[TARGET_COL].to_numpy())
        test = load_sealed_test(run_dir)
        proba = model.predict_proba(test[spec.feature_cols])
        np.save(exp_dir / "test_pred.npy", proba)
        np.save(exp_dir / "test_label_idx.npy", apply_decision(proba, res.get("decision")))
        with open(exp_dir / "model.pkl", "wb") as f:
            pickle.dump({"config": config, "model": model, "decision": res.get("decision")}, f)
        res["metric"] = metric.name
        atomic_write_json(exp_dir / "cv.json", res)  # written last: its presence means success
        print(f"[worker] CV {res['mean']:.4f} ± {res['se']:.4f}, val {res.get('val_score')}", flush=True)
        return 0
    except BaseException as e:  # noqa: BLE001 - every failure must be recorded
        kind = "oom" if _is_oom(e) else "memory" if _is_ram_exhausted(e) else "error"
        atomic_write_json(exp_dir / "error.json", {"kind": kind, "type": type(e).__name__,
                                                   "message": str(e)[:2000], "traceback": traceback.format_exc()[-4000:]})
        traceback.print_exc()
        return {"oom": EXIT_OOM, "memory": EXIT_MEMORY}.get(kind, 1)


def _become_subreaper() -> bool:
    """Linux: make this worker the child subreaper (prctl PR_SET_CHILD_SUBREAPER = 36), so a descendant whose
    parent exits (e.g. a `setsid` grandchild started through a short-lived middle process) re-parents to the worker
    instead of PID 1, where `Sandbox.kill_tree`'s descendant snapshot can still find and kill it on a timeout
    (S64 diagnostic on Colab: without it the orphan had ppid 1 and survived). No-op elsewhere. True if set."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(36, 1, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


if __name__ == "__main__":
    _become_subreaper()   # before any plugin code runs
    _watch_owner()
    sys.exit(worker(Path(sys.argv[1])))
