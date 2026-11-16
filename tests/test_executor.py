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
    for f in ("config.json", "oof.npy", "test_pred.npy", "cv.json", "log.txt", "model.pkl", "result.json"):
        assert (d / f).exists(), f
    assert np.load(d / "test_pred.npy").shape == (50, 2)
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
