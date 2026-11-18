"""4.4 portfolio, halving and stacking."""
import json
import os

import numpy as np
import pytest

from superagent import cli
from superagent import portfolio as PF
from superagent.folds import HOLDOUT, FoldPlan
from superagent.stack import run_stack_experiment
from superagent.state import read_jsonl
from test_planner import _run_dir
from test_search import _check_submission, _task


def test_portfolio_yaml_has_six_entries_per_route_with_valid_roles():
    pf = PF.load_portfolio()
    assert pf["keep"] == 3 and pf["screen"]["folds"] == 3
    for route, ents in pf["routes"].items():
        assert len(ents) == 6, route
        assert {e["role"] for e in ents} <= set(PF.ROLES)
        assert len({e["name"] for e in ents}) == 6
    assert PF.route_of({"family": "image_cnn"}) == PF.route_of({"family": "embed_image"}) == "image"
    pair = PF.entries({"family": "pair_tfidf", "a": "left", "b": "right"}, pf)
    assert all((e["config"]["a"], e["config"]["b"]) == ("left", "right") for e in pair)
    assert "$a" not in json.dumps(pair)
    assert PF.entries({"family": "no_such_route"}, pf) == []


def _plan(n, groups=None, holdout=0):
    f = np.arange(n) % 5
    f[:holdout] = HOLDOUT
    return FoldPlan(scheme="grouped" if groups is not None else "stratified", reason="t", n_folds=5, seeds=[0],
                    fold_of=f[None, :], groups=groups)


def test_screen_rows_keep_groups_whole_classes_present_and_skip_the_holdout():
    y = np.array([0] * 90 + [1] * 10)
    idx = PF.screen_rows(y, _plan(100, holdout=20), 0.25, seed=1)
    assert idx.min() >= 20 and np.all(np.diff(idx) > 0)                  # no holdout row, sorted
    assert set(y[idx]) == {0, 1} and 15 <= len(idx) <= 25
    g = np.repeat(np.arange(25), 4)
    gi = PF.screen_rows(y, _plan(100, groups=g), 0.25, seed=1)
    picked = set(g[gi])
    assert all(set(np.where(np.isin(g, list(picked)))[0]) <= set(gi) for _ in [0])   # whole groups only
    assert len(gi) >= 25
    assert len(PF.screen_rows(y, _plan(100, holdout=20), 1.0)) == 80


def test_prune_keeps_one_per_role_before_filling_by_score():
    s = [{"name": "t1", "role": "tree", "status": "ok", "mean": 0.90},
         {"name": "t2", "role": "tree", "status": "ok", "mean": 0.89},
         {"name": "l1", "role": "linear", "status": "ok", "mean": 0.70},
         {"name": "n1", "role": "neural", "status": "failed:error", "mean": None},
         {"name": "t3", "role": "tree", "status": "ok", "mean": 0.88}]
    assert [x["name"] for x in PF.prune(s, 3, 1.0)] == ["t1", "t2", "l1"]  # no neural finished: fill with trees
    assert [x["name"] for x in PF.prune(s, 3, -1.0)] == ["l1", "t3", "t2"]  # lower is better
    assert [x["name"] for x in PF.prune(s, 1, 1.0)] == ["t1"]


SMALL = {"keep": 3, "screen": {"folds": 3, "frac": 0.25, "frac_steep": 0.5, "steep_gain": 0.01, "min_rows": 100},
         "routes": {"linear": [
             {"name": "lin_weak", "role": "linear", "config": {"family": "linear", "C": 0.01}},
             {"name": "lin", "role": "linear", "config": {"family": "linear", "C": 1.0}},
             {"name": "lgbm", "role": "tree", "config": {"family": "gbdt", "n_estimators": 150, "num_leaves": 8,
                                                         "learning_rate": 0.1}},
             {"name": "xgb", "role": "tree", "config": {"family": "gbdt", "backend": "xgboost",
                                                        "n_estimators": 150, "learning_rate": 0.1}},
             {"name": "bad", "role": "neural", "config": {"family": "no_such_family"}}]}}


def test_portfolio_screens_prunes_runs_full_data_and_stacks_like_tier2(tmp_path):
    """4.4 acceptance (synthetic): screens outside exps/, one per role kept, full-data members gated, and the
    portfolio stack equals the Tier 2 stacker run on the same members."""
    run = _run_dir(tmp_path, n=400)
    floor = {"family": "linear", "name": "floor_linear"}
    p = PF.Portfolio(run, floor, incumbent="floor", t_budget_min=60, t_start=__import__("time").time(),
                     timeout_s=300, pf=SMALL)
    s = p.run()
    rec = json.loads((run / PF.SUBDIR / "portfolio.json").read_text(encoding="utf-8"))
    assert rec["halving"]["frac"] in (0.25, 0.5) and "gain_last_doubling" in rec["halving"]
    st = {x["name"]: x for x in rec["screens"]}
    assert st["bad"]["status"] == "refused"
    for n in ("lin_weak", "lin", "lgbm", "xgb"):
        assert st[n]["status"] == "ok" and 0 < st[n]["rows"] < 320 and st[n]["mean"] is not None
    assert sorted(d.name for d in (run / "screen").iterdir()) == ["s01", "s02", "s03", "s04"]
    assert not any(json.loads(c.read_text(encoding="utf-8")).get("screen") for c in (run / "exps").glob("*/config.json"))
    assert len(rec["kept"]) == 3 and {st[n]["role"] for n in rec["kept"]} == {"linear", "tree"}
    # full stage: the kept three ("lin" is the floor's config: the duplicate check refuses it and the stack
    # takes the floor's experiment in its place), then the stack over exactly those three
    assert rec["kept"] == ["lgbm", "xgb", "lin"]
    names = {d.name: json.loads((d / "config.json").read_text(encoding="utf-8"))["name"]
             for d in (run / "exps").iterdir() if d.name.startswith(PF.EXP_PREFIX)}
    assert sorted(names.values()) == ["portfolio_lgbm", PF.STACK_NAME, "portfolio_xgb"]
    stack_id = next(e for e, n in names.items() if n == PF.STACK_NAME)
    scfg = json.loads((run / "exps" / stack_id / "result.json").read_text(encoding="utf-8"))["config"]
    assert sorted(scfg["members"]) == sorted(["floor"] + [e for e, n in names.items() if n != PF.STACK_NAME])
    closed = [h for h in read_jsonl(run / "hypotheses.jsonl") if h["status"] != "open"]
    assert len(closed) == 3 and all(h["id"].startswith(PF.HYP_PREFIX) for h in closed)
    assert all(h.get("source") == "portfolio" for h in read_jsonl(run / "hypotheses.jsonl") if h["status"] == "open")
    tier2 = run_stack_experiment(run, "tier2_stack", {k: v for k, v in scfg.items() if k != "name"})
    mine = json.loads((run / "exps" / stack_id / "cv.json").read_text(encoding="utf-8"))
    assert tier2["cv"]["fold_scores"] == mine["fold_scores"] and tier2["cv"]["keep"] == mine["keep"]
    assert s["incumbent"] in set(names) | {"floor"}
    # resume: nothing re-runs
    stamps = {f: os.path.getmtime(f) for f in (run / "screen").glob("*/result.json")}
    n_exps = len(list((run / "exps").iterdir()))
    PF.Portfolio(run, floor, incumbent=s["incumbent"], t_budget_min=60, t_start=__import__("time").time(),
                 timeout_s=300, pf=SMALL).run()
    assert stamps == {f: os.path.getmtime(f) for f in (run / "screen").glob("*/result.json")}
    assert len(list((run / "exps").iterdir())) == n_exps


def test_no_route_entries_means_no_search(tmp_path):
    run = _run_dir(tmp_path, n=200)
    s = PF.Portfolio(run, {"family": "linear"}, incumbent="floor", t_budget_min=60,
                     t_start=__import__("time").time(), timeout_s=300, pf={"routes": {}}).run()
    assert s["incumbent"] == "floor" and s["stop_reason"].startswith("no portfolio for route")
    assert not (run / "screen").exists()


def test_cli_portfolio_strategy_writes_a_valid_file(tmp_path, monkeypatch):
    """4.4 acceptance (synthetic, CLI): --strategy portfolio runs to a verified submission with no LLM calls."""
    monkeypatch.delenv("SA_LLM_API_KEY", raising=False)
    orig = PF.load_portfolio

    def fast(path=None):  # CatBoost costs ~2 min even on 400 rows (per-tree overhead)
        pf = orig(path)
        pf["routes"]["gbdt"] = [e for e in pf["routes"]["gbdt"] if e["config"].get("backend") != "catboost"]
        pf["screen"]["min_rows"] = 100
        return pf
    monkeypatch.setattr(PF, "load_portfolio", fast)
    task, run = _task(tmp_path / "task", n_train=400), tmp_path / "run"
    assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "portfolio"]) == 0
    st = _check_submission(run)
    res = st["stages"]["search"]["result"]
    assert res["strategy"] == "portfolio" and res["llm"] is None and res["planner"] is None
    assert len(res["portfolio"]["kept"]) == 3 and len(res["portfolio"]["screens"]) == 5
    assert not (tmp_path / "ledgers").exists()
