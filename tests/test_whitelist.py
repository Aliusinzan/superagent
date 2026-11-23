"""4.3 whitelist and post-processing mode: decision rules, seed averaging, whitelist, flash planner, CLI."""
import json
import pickle
import time
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from superagent import cli
from superagent import folds as F
from superagent import menu as M
from superagent import planner as PL
from superagent.ledger import Ledger
from superagent import postprocess as PP
from superagent import whitelist as W
from superagent.executor import run_experiment
from superagent.ledger import Caps
from superagent.metrics import get_metric
from superagent.pipelines import SeedAveraged, build
from superagent.state import read_jsonl
from superagent.task import TARGET_COL, TaskSpec
from conftest import calibrated
from test_planner import GBDT, SWITCHES, _client, _reply
from test_llm_ledger import Stub
from test_search import _check_submission

RNG = np.random.default_rng(11)


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


def _spec(metric="f1_macro", k=2, n=400):
    return TaskSpec(task_dir="x", modality="tabular", target="y", classes=list(range(k)), metric=metric,
                    feature_cols=["x1", "x2", "c"], text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": n})


def _folds(n, k=5):
    idx = np.arange(n)
    return [idx[idx % k == i] for i in range(k)]


# ----------------------------------------------------------------------------- decision rules

def test_prior_decision_matches_the_training_prior():
    p1 = RNG.uniform(size=2000)
    d = PP.prior_decision(np.column_stack([1 - p1, p1]), np.array([0.9, 0.1]))
    assert d["type"] == "threshold" and abs((p1 >= d["t"]).mean() - 0.1) < 0.01
    pm = RNG.dirichlet([1, 1, 1], size=3000)
    prior = np.array([0.6, 0.3, 0.1])
    d = PP.prior_decision(pm, prior)
    freq = np.bincount((pm * np.asarray(d["w"])).argmax(1), minlength=3) / len(pm)
    assert np.abs(freq - prior).sum() < 0.05


def test_candidates_depend_on_the_metric():
    assert PP.candidate_names(get_metric("accuracy")) == []
    assert PP.candidate_names(get_metric("roc_auc")) == []
    assert PP.candidate_names(get_metric("f1_macro")) == ["argmax", "tuned"]
    assert PP.candidate_names(get_metric("mcc")) == ["argmax", "tuned", "prior"]
    assert PP.candidate_names(get_metric("cohen_kappa"))[-1] == "prior"


def _imbalanced_oof(n=3000):
    """Positives 8%; scores separate the classes but sit below 0.5, so argmax rarely predicts the minority."""
    y = (RNG.uniform(size=n) < 0.08).astype(int)
    p1 = np.clip(0.05 + 0.3 * y + RNG.normal(0, 0.1, n), 0.001, 0.999)
    return np.column_stack([1 - p1, p1]), y


def test_cross_fitted_threshold_beats_argmax_on_an_imbalanced_task():
    oof, y = _imbalanced_oof()
    m = get_metric("f1_macro")
    folds = _folds(len(y))
    raw = PP.cross_fit("argmax", oof, y, folds, m)
    assert raw == [m(y[f], oof[f]) for f in folds]                    # argmax = the raw fold scores
    rec = PP.choose_rule(oof, y, folds, np.ones(len(y), bool), m)
    assert rec["chosen"] == "tuned" and rec["decision"]["type"] == "threshold" and rec["decision"]["t"] < 0.5
    assert rec["candidates"]["tuned"]["gate"]["accept"] and rec["gain_cross_fit"] > 0.05
    assert "oof_gain" not in rec["decision"]


def test_no_rule_is_applied_when_nothing_passes_the_gate():
    y = (RNG.uniform(size=1500) < 0.3).astype(int)
    p1 = 0.2 + 0.6 * y + RNG.uniform(-0.1, 0.1, 1500)                 # argmax is already perfect: nothing to gain
    rec = PP.choose_rule(np.column_stack([1 - p1, p1]), y, _folds(1500), np.ones(1500, bool), get_metric("mcc"))
    assert rec["chosen"] == "argmax" and rec["decision"] is None
    assert set(rec["candidates"]) == {"argmax", "tuned", "prior"}


# ----------------------------------------------------------------------------- seed averaging

@pytest.mark.skipif(not calibrated("gbdt_lightgbm"),
                    reason="scales bench/hardware.json gbdt rates: minutes=None on a clean clone")
def test_seed_avg_knob_scales_the_estimate_and_wraps_the_runner():
    spec = _spec()
    one = M.admit(GBDT, spec, switches=SWITCHES)
    three = M.admit({**GBDT, "subsample": 0.8, "seed_avg": 3}, spec, switches=SWITCHES)
    assert "seed_avg" not in one.runner and three.runner["seed_avg"] == 3
    m1 = M.admit({**GBDT, "subsample": 0.8}, spec, switches=SWITCHES).estimate["minutes"]
    assert three.estimate["minutes"] == pytest.approx(3 * m1, rel=1e-3)
    model = build(three.runner, spec)
    assert isinstance(model, SeedAveraged) and [c["seed"] for c in model.configs] == [42, 1042, 2042]
    assert PL.config_key(three.runner) in PL.normalised_keys({**GBDT, "subsample": 0.8, "seed_avg": 3})
    assert not PL.normalised_keys({**GBDT, "subsample": 0.8}) & PL.normalised_keys(
        {**GBDT, "subsample": 0.8, "seed_avg": 3})
    with pytest.raises(M.MenuRejected):
        M.admit({"family": "stack", "members": ["a", "b"], "seed_avg": 2}, spec, switches=SWITCHES)


def test_seed_averaged_model_is_the_mean_of_its_copies():
    spec = _spec()
    X = pd.DataFrame({"x1": RNG.normal(size=300), "x2": RNG.normal(size=300), "c": RNG.choice(["a", "b"], 300)})
    y = (X["x1"] * X["x2"] > 0).astype(int).to_numpy()
    cfg = {"family": "gbdt", "n_estimators": 40, "num_leaves": 8, "learning_rate": 0.1, "subsample": 0.7,
           "colsample_bytree": 0.7}
    avg = build({**cfg, "seed_avg": 2}, spec).fit(X, y)
    a = build({**cfg, "seed": 42}, spec).fit(X, y).predict_proba(X)
    b = build({**cfg, "seed": 1042}, spec).fit(X, y).predict_proba(X)
    assert np.allclose(avg.predict_proba(X), (a + b) / 2)
    assert np.allclose(pickle.loads(pickle.dumps(avg)).predict_proba(X), (a + b) / 2)


def test_seed_sensitivity_rule():
    assert not PP.seed_sensitive({"family": "linear"})
    assert not PP.seed_sensitive({"family": "gbdt", "subsample": 1.0, "colsample_bytree": 1.0})
    assert PP.seed_sensitive({"family": "gbdt", "subsample": 0.8})
    assert PP.seed_sensitive({"family": "gbdt", "backend": "catboost"})
    assert PP.seed_sensitive({"family": "finetune_text"})
    assert PP.seed_sensitive({"family": "pairwise", "base": {"family": "gbdt", "colsample_bytree": 0.5}})
    assert not PP.seed_sensitive({"family": "stack"})


# ----------------------------------------------------------------------------- whitelist

def test_whitelist_refuses_big_finetunes_and_codegen():
    assert W.refusal({"family": "finetune_text", "model": "BAAI/bge-small-en-v1.5"}) is None
    assert "568M" in W.refusal({"family": "finetune_text", "model": "BAAI/bge-m3"})
    assert W.refusal({"family": "pairwise", "base": {"family": "finetune_text", "model": "BAAI/bge-m3"}})
    assert W.refusal({"family": "embed_linear", "model": "BAAI/bge-m3"}) is None    # frozen encoders are fine
    assert "unknown" in W.refusal({"family": "finetune_image", "model": "nobody/model"})
    assert "codegen" in W.refusal({"family": "gbdt", "generated": {"kind": "features"}})
    assert W.refusal({"family": "finetune_text", "model": "intfloat/e5-base-v2"}, max_params_m=100)


# ----------------------------------------------------------------------------- planner and post-processing on a run

def _imbalanced_run(tmp_path, n=900, metric="f1_macro"):
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    (run / "sealed").mkdir()

    def frame(m):
        return pd.DataFrame({"x1": RNG.normal(size=m), "x2": RNG.normal(size=m), "c": RNG.choice(["a", "b"], m)})
    tr = frame(n)
    tr[TARGET_COL] = (tr["x1"] + RNG.normal(0, 0.8, n) > 1.6).astype(int)     # ~8% positives
    tr.to_parquet(run / "data" / "train.parquet")
    frame(60).to_parquet(run / "sealed" / "test_X.parquet")
    (run / "spec.json").write_text(_spec(metric, n=n).to_json(), encoding="utf-8")
    (run / "structure.json").write_text(json.dumps({"parallel": [], "entities": {"candidates": []}}),
                                        encoding="utf-8")
    F.save(F.make_folds(tr[TARGET_COL].to_numpy(), {"entities": {"candidates": []}}), run)
    assert run_experiment(run, "floor", {"family": "linear", "name": "floor_linear"}, timeout_s=300)["status"] == "ok"
    return run


def test_postprocess_rewrites_decision_model_and_labels_together(tmp_path):
    run = _imbalanced_run(tmp_path)
    d = run / "exps" / "floor"
    before = json.loads((d / "cv.json").read_text(encoding="utf-8"))
    rec = PP.postprocess_exp(run, "floor")
    assert rec["chosen"] in ("argmax", "tuned") and "candidates" in rec
    cv = json.loads((d / "cv.json").read_text(encoding="utf-8"))
    with open(d / "model.pkl", "rb") as fh:
        bundle = pickle.load(fh)
    assert bundle["decision"] == cv["decision"] == rec["decision"]
    assert cv["decision_before"] == before.get("decision") and cv["fold_scores"] == before["fold_scores"]
    from superagent.evaluate import apply_decision
    assert np.array_equal(np.load(d / "test_label_idx.npy"), apply_decision(np.load(d / "test_pred.npy"),
                                                                            cv["decision"]))
    assert rec["candidates"]["argmax"]["fold_scores"] == pytest.approx(before["fold_scores"])
    assert PP.postprocess_exp(run, "floor") == rec                                     # done: read back, not redone
    (d / "postprocess.json").unlink()
    again = PP.postprocess_exp(run, "floor")                                            # crash before the marker
    assert again["decision"] == rec["decision"] and again["decision_before"] == before.get("decision")


def test_flash_planner_whitelist_and_cost_stop(tmp_path, stub):
    run = _imbalanced_run(tmp_path, n=500)
    stub.script = [_reply(config={"family": "finetune_text", "model": "BAAI/bge-m3", "text_col": "c"}, gain=0.1),
                   _reply(config=GBDT, gain=0.05)]
    pl = PL.Planner(run, _client(tmp_path, stub), t_budget_min=60, slots=("A",), max_rounds=2, switches=SWITCHES,
                    role="flash", whitelist=W.refusal, codegen=False, prompt_note="Whitelist mode: x",
                    subdir=W.SUBDIR, exp_prefix=W.EXP_PREFIX, hyp_prefix=W.HYP_PREFIX)
    s = pl.run()
    assert [r["model"] for r in stub.requests] == ["test-flash", "test-flash"]
    sysmsg = json.loads((run / W.SUBDIR / "prompts" / "01_A.json").read_text(encoding="utf-8"))[0]["content"]
    assert sysmsg.endswith("Whitelist mode: x")
    r1 = read_jsonl(run / W.SUBDIR / "rounds.jsonl")[0]
    assert r1["proposals"][0]["outcome"] == "refused" or r1["failed"][0]["stage"] in ("whitelist", "not_built",
                                                                                         "switches", "data")
    assert s["rounds"] == 2 and any(h["exp_id"] == "w02" for h in s["hypotheses"])
    # hard cost stop: a ledger already at CNY 15 stops the loop before any request
    led = pl.llm.ledger
    # CNY 15 spent by earlier attempts of the task, on file (totals are re-read under the ledger lock)
    Ledger(led.path.parent, "earlier", led.prices, led.caps).hold(Decimal("15") - led.spent()[0], purpose="test")
    pl2 = PL.Planner(run, pl.llm, t_budget_min=60, slots=("A",), max_rounds=5, switches=SWITCHES, role="flash",
                     cost_stop_cny=15.0, subdir="planner_cost")
    n = len(stub.requests)
    assert pl2.run()["stop_reason"].startswith("cost stop") and len(stub.requests) == n


def test_whitelist_hook_refuses_after_the_menu_admits(tmp_path, stub):
    run = _imbalanced_run(tmp_path, n=300)
    stub.script = [_reply(config=GBDT, gain=0.1)]
    pl = PL.Planner(run, _client(tmp_path, stub), t_budget_min=60, slots=("A",), max_rounds=1, switches=SWITCHES,
                    role="flash", whitelist=lambda r: "outside" if r.get("family") == "gbdt" else None,
                    codegen=False, subdir="pw")
    pl.run()
    r1 = read_jsonl(run / "pw" / "rounds.jsonl")[0]
    assert r1["proposals"][0] == {"slot": "A", "outcome": "refused", "reason": "whitelist: outside"}
    assert r1["failed"][0]["stage"] == "whitelist" and r1["chosen"] is None


def test_run_postprocess_seed_avg_gated_then_decisions(tmp_path):
    run = _imbalanced_run(tmp_path, n=600)
    cfg = {"family": "gbdt", "n_estimators": 60, "num_leaves": 8, "learning_rate": 0.1, "subsample": 0.7,
           "colsample_bytree": 0.7}
    res = run_experiment(run, "w01", {**M.admit(cfg, _spec(n=600), switches=SWITCHES).runner, "name": "g"},
                         timeout_s=300)
    assert res["status"] == "ok"
    out = PP.run_postprocess(run, incumbent="w01", t_budget_min=60, t_start=time.time(), timeout_s=300,
                             switches=SWITCHES)
    sa = out["seed_avg"]
    assert sa["config"] == "seed_avg3_w01" and len(sa["status"]) == 1
    q = json.loads((run / "exps" / "q01" / "config.json").read_text(encoding="utf-8"))
    assert q["seed_avg"] == 3
    hyp = [h for h in read_jsonl(run / "hypotheses.jsonl") if h["id"] == "hq01" and h["status"] != "open"]
    assert hyp and hyp[0]["incumbent"] == "w01"
    assert out["incumbent"] == ("q01" if hyp[0]["status"] == "confirmed" else "w01")
    assert "floor" in out["decisions"] and (run / "exps" / "floor" / "postprocess.json").exists()
    # deterministic incumbent: no seed averaging
    out2 = PP.run_postprocess(run, incumbent="floor", t_budget_min=60, t_start=time.time(), timeout_s=300,
                              switches=SWITCHES)
    assert "deterministic" in out2["seed_avg"]["skipped"]


def _imb_task(root, n_train=600, n_test=50):
    root.mkdir()

    def frame(n, target=True):
        x1, x2 = RNG.normal(size=n), RNG.normal(size=n)
        df = pd.DataFrame({"row_id": np.arange(n) + 1, "x1": x1, "x2": x2,
                           "lvl": RNG.choice(["low", "mid", "high"], n)})
        if target:
            df["label"] = np.where(x1 + 0.5 * x2 + RNG.normal(scale=0.7, size=n) > 1.8, "fraud", "ok")
        return df
    frame(n_train).to_csv(root / "train.csv", index=False)
    frame(n_test, target=False).to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text("Predict the target `label`. Report macro F1.", encoding="utf-8")
    return root


def test_cli_whitelist_without_llm_runs_ladder_then_postprocess(tmp_path, monkeypatch, no_catboost):
    """4.3 (synthetic, CLI): no LLM -> the ladder under the whitelist, then post-processing; verified file."""
    monkeypatch.delenv("SA_LLM_API_KEY", raising=False)
    task, run = _imb_task(tmp_path / "task"), tmp_path / "run"
    assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "whitelist",
                     "--budget-min", "60"]) == 0
    st = _check_submission(run)
    res = st["stages"]["search"]["result"]
    assert res["strategy"] == "whitelist" and res["llm"]["available"] is False and res["planner"] is None
    assert res["ladder"]["rounds"] >= 1
    pp = res["whitelist"]["postprocess"]
    assert "floor" in pp["decisions"] and pp["decisions"]["floor"]["chosen"] in ("argmax", "tuned")
    final = st["stages"]["select"]["result"]["final"]
    assert (run / "exps" / final / "postprocess.json").exists()
    assert not (tmp_path / "ledgers").exists()


from test_search import no_catboost  # noqa: E402,F401  (fixture)
