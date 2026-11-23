"""Executor: runner contract, OOM retry, timeout kill, error capture."""
import time

import numpy as np
import pandas as pd

from superagent import folds as F
from superagent.executor import run_experiment
from superagent.task import TARGET_COL, TaskSpec

PLUGIN = '''
import time
import numpy as np
from superagent.pipelines import register

@register("_oom")
class Oom:
    def __init__(self, spec, batch_size=8, grad_accum=1, ok_at=0):
        self.spec, self.bs, self.ok_at = spec, batch_size, ok_at
    def fit(self, X, y):
        if self.bs > self.ok_at:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.p = np.bincount(y, minlength=self.spec.n_classes) / len(y)
        return self
    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))

@register("_hang")
class Hang:
    def __init__(self, spec):
        pass
    def fit(self, X, y):
        time.sleep(600)
'''


def _run_dir(tmp_path):
    rng = np.random.default_rng(0)
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    (run / "sealed").mkdir()
    n = 300
    tr = pd.DataFrame({"x": rng.normal(size=n), "c": rng.choice(["a", "b"], n)})
    tr[TARGET_COL] = (tr["x"] > 0).astype(int)
    tr.to_parquet(run / "data" / "train.parquet")
    pd.DataFrame({"x": rng.normal(size=50), "c": rng.choice(["a", "b"], 50)}).to_parquet(run / "sealed" / "test_X.parquet")
    spec = TaskSpec(task_dir=str(tmp_path), modality="tabular", target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=["x", "c"], text_cols=[], image_col=None, id_col=None, has_val=False, n_rows={"train": n})
    (run / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    F.save(F.make_folds(tr[TARGET_COL].to_numpy(), {"entities": {"candidates": []}}), run)
    plugin = tmp_path / "plugin_fams.py"
    plugin.write_text(PLUGIN, encoding="utf-8")
    return run, str(plugin)


def test_contract_oom_timeout_error(tmp_path):
    run, plugin = _run_dir(tmp_path)

    ok = run_experiment(run, "gbdt", {"family": "gbdt", "name": "floor"}, timeout_s=300)
    assert ok["status"] == "ok", ok
    d = run / "exps" / "gbdt"
    for f in ("config.json", "oof.npy", "cv.json", "log.txt", "model.pkl", "result.json"):
        assert (d / f).exists(), f
    assert not (d / "test_pred.npy").exists() and not (d / "test_label_idx.npy").exists()   # no test access
    assert ok["cv"]["mean"] > 0.8

    # OOM retried once with half batch / double accumulation, then succeeds
    r = run_experiment(run, "oom_ok", {"family": "_oom", "batch_size": 4, "ok_at": 2, "plugin": plugin}, timeout_s=300)
    assert r["status"] == "ok" and len(r["attempts"]) == 2
    assert r["config"]["batch_size"] == 2 and r["config"]["grad_accum"] == 2

    # OOM twice -> failed:oom
    r = run_experiment(run, "oom_bad", {"family": "_oom", "batch_size": 8, "ok_at": 1, "plugin": plugin}, timeout_s=300)
    assert r["status"] == "failed:oom" and len(r["attempts"]) == 2
    assert r["error"]["kind"] == "oom"

    # a hung job is killed at its timeout
    t = time.time()
    r = run_experiment(run, "hang", {"family": "_hang", "plugin": plugin}, timeout_s=15)
    assert r["status"] == "failed:timeout"
    assert time.time() - t < 90

    # an ordinary error (bad config key) is recorded, not retried
    r = run_experiment(run, "bad", {"family": "gbdt", "encodng": "x"}, timeout_s=300)
    assert r["status"] == "failed:error" and len(r["attempts"]) == 1
    assert "bad config" in r["error"]["message"]


def _wait_gone(pid, timeout):
    import psutil
    t = time.time()
    while time.time() - t < timeout:
        if not psutil.pid_exists(pid):
            return True
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.Error:
            return True
        time.sleep(0.5)
    return False


def test_orphan_worker_guards(tmp_path):
    import json
    import os
    import subprocess
    import sys

    import psutil

    run, plugin = _run_dir(tmp_path)
    d = run / "exps" / "hang"

    # 1. the parent dies hard -> the worker notices and exits by itself
    code = (f"from pathlib import Path; from superagent.executor import run_experiment; "
            f"run_experiment(Path({str(run)!r}), 'hang', {{'family': '_hang', 'plugin': {plugin!r}}}, timeout_s=600)")
    parent = subprocess.Popen([sys.executable, "-c", code])
    t = time.time()
    while not (d / "worker.pid").exists() and time.time() - t < 60:
        time.sleep(0.5)
    wpid = int((d / "worker.pid").read_text(encoding="utf-8"))
    time.sleep(3)
    # kill only the parent side (the chain from `parent` down to, not including, the worker)
    parent_tree = {parent.pid} | {c.pid for c in psutil.Process(parent.pid).children(recursive=True)}
    for p in psutil.Process(wpid).parents():
        if p.pid in parent_tree:
            p.kill()
    assert _wait_gone(wpid, 20), "worker kept running after its parent was killed"

    # 2. a live worker left in the folder (no owner watch) is killed before a new run starts there
    env = {k: v for k, v in os.environ.items() if k != "SA_OWNER_PID"}
    (d / "config.json").write_text(json.dumps({"family": "_hang", "plugin": plugin}), encoding="utf-8")
    stale = subprocess.Popen([sys.executable, "-m", "superagent.executor", str(d)], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (d / "worker.pid").write_text(str(stale.pid), encoding="utf-8")
    time.sleep(3)
    r = run_experiment(run, "hang", {"family": "gbdt", "name": "floor"}, timeout_s=300)
    assert r["status"] == "ok", r
    assert _wait_gone(stale.pid, 5)
    assert "stale worker" in (d / "log.txt").read_text(encoding="utf-8")
    assert not (d / "worker.pid").exists()


def test_experiments_never_read_the_sealed_test_set(tmp_path):
    """Audit 2026-11-23: workers predicted the test set for every candidate before final selection. The test
    features now stay unread until the packager runs on the locked model: with sealed/ removed, experiments
    (a base family and a stack over two of them) still succeed."""
    import shutil
    from superagent import menu as M
    run, _ = _run_dir(tmp_path)
    shutil.rmtree(run / "sealed")
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    for eid, cfg in [("lin", {"family": "linear"}), ("gb", {"family": "gbdt", "n_estimators": 40})]:
        res = run_experiment(run, eid, cfg, timeout_s=300)
        assert res["status"] == "ok", res.get("error")
    a = M.admit({"family": "stack", "members": ["lin", "gb"], "C": 1.0, "drop_corr_above": 0.98}, spec,
                run_dir=run, switches={"stack": True},
                hw={"cuda": False, "vram_guard_gb": 0, "ram_total_gb": 16, "families": {}})
    res = run_experiment(run, "stk", a.runner)
    assert res["status"] == "ok", res.get("error")
    assert not (run / "sealed").exists() and not list((run / "exps").rglob("test_*.npy"))
