"""s84: planner diversity rule (one model kind refused after DIVERSITY_ROUNDS non-confirmed runs of it) and the
hybrid+ backend stage (the incumbent's features on the other GBDT backends, then one stack)."""
import json

from superagent import ladder as L
from superagent import planner as PL
from superagent.executor import run_experiment
from test_planner import GBDT, SWITCHES, _client, _reply, _run_dir, stub  # noqa: F401 - fixture


def test_model_kind():
    assert PL.model_kind({"family": "gbdt"}) == "gbdt/lightgbm"
    assert PL.model_kind({"family": "gbdt", "backend": "catboost", "n_estimators": 9}) == "gbdt/catboost"
    assert PL.model_kind({"family": "pairwise", "base": {"family": "tfidf_linear"}}) == "pairwise/tfidf_linear"
    assert PL.model_kind({"family": "stack", "members": ["a", "b"]}) == "stack"
    assert PL.model_kind(None) == "?"


def test_blocked_kind_needs_a_full_unconfirmed_streak_of_one_kind(tmp_path, stub):
    run = _run_dir(tmp_path)
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES, diversity_rounds=3)
    pl.attempts = [{"kind": "gbdt/lightgbm", "outcome": "refuted"}] * 2
    assert pl.blocked_kind() is None                                   # streak too short
    pl.attempts.append({"kind": "gbdt/lightgbm", "outcome": "inconclusive"})
    assert pl.blocked_kind() == "gbdt/lightgbm"
    pl.attempts.append({"kind": "linear", "outcome": "refuted"})
    assert pl.blocked_kind() is None                                   # another kind ran: released
    pl.attempts = [{"kind": "gbdt/lightgbm", "outcome": "refuted"}] * 2 + [{"kind": "gbdt/lightgbm",
                                                                             "outcome": "confirmed"}]
    assert pl.blocked_kind() is None                                   # a confirmed gain: not stuck
    pl.attempts = [{"outcome": "refuted"}] * 3                         # records from before s84 (no kind)
    assert pl.blocked_kind() is None
    off = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES)  # default 0 = off
    off.attempts = [{"kind": "gbdt/lightgbm", "outcome": "refuted"}] * 50
    assert off.blocked_kind() is None


def test_blocked_kind_is_refused_and_the_prompt_says_so(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [_reply(config=dict(GBDT, num_leaves=12), gain=0.01),
                   _reply(config={"family": "gbdt", "backend": "xgboost", "n_estimators": 60}, gain=0.005)]
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES, t_budget_min=120, timeout_s=300,
                    diversity_rounds=2)
    pl.attempts = [{"kind": "gbdt/lightgbm", "outcome": "refuted"}] * 2
    rec = pl.step()
    out = {o["slot"]: o for o in rec["proposals"]}
    assert out["A"]["outcome"] == "refused" and out["A"]["reason"].startswith("diversity:")
    assert out["B"]["outcome"] == "admitted" and rec["attempt"]["kind"] == "gbdt/xgboost"
    assert any(f["stage"] == "diversity" for f in rec["failed"])
    state = json.loads(stub.requests[0]["messages"][1]["content"].split("STATE:\n", 1)[1])
    assert state["diversity"]["blocked_kind"] == "gbdt/lightgbm"


def test_cli_and_repo_config_turn_diversity_on():
    from pathlib import Path
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["planner"]["diversity_rounds"] == PL.DIVERSITY_ROUNDS == 8
    assert cfg["planner"]["backend_stage"] is True


def test_backend_rungs_keep_the_incumbents_features():
    ops = [{"op": "ordinal_map", "col": "c", "order": ["a", "b"]}]
    rungs = L.backend_rungs({"family": "gbdt", "encoding": "onehot", "n_estimators": 400, "feature_ops": ops,
                             "name": "s01"})
    assert [r["backend"] for r in rungs] == ["catboost", "xgboost"]
    assert all(r["feature_ops"] == ops and r["encoding"] == "native" for r in rungs)
    assert rungs[0]["n_estimators"] == 1500                          # CatBoost's own settings, not the incumbent's
    assert [r["backend"] for r in L.backend_rungs({"family": "gbdt", "backend": "catboost"})] == \
        ["xgboost", "lightgbm"]
    assert L.backend_rungs({"family": "stack"}) == [] and L.backend_rungs({}) == []


def test_backend_stage_runs_both_backends_then_a_stack_and_resumes(tmp_path):
    run = _run_dir(tmp_path, n=500)
    assert run_experiment(run, "s01", {"family": "gbdt", "n_estimators": 60, "num_leaves": 8, "name": "s01"},
                          timeout_s=300)["status"] == "ok"
    fast = {b: {**s, "n_estimators": 40} for b, s in L.BACKEND_SETTINGS.items()}
    import pytest
    mp = pytest.MonkeyPatch()
    mp.setattr(L, "BACKEND_SETTINGS", fast)
    try:
        import time
        out = L.backend_stage(run, incumbent="s01", t_budget_min=120, t_start=time.time(), timeout_s=300,
                              log=lambda *_: None)
    finally:
        mp.undo()
    assert out["base"] == "s01"
    hyps = {h["exp_id"]: h for h in PL.hypotheses(run) if h["exp_id"].startswith("b")}
    assert {h["config"].get("backend") for h in hyps.values() if h["config"]["family"] == "gbdt"} == \
        {"catboost", "xgboost"}
    stack = [h for h in hyps.values() if h["config"]["family"] == "stack"]
    assert len(stack) == 1 and stack[0]["config"]["members"][0] == "s01"
    assert all(h["source"] == "backends" and h["status"] in ("confirmed", "refuted", "inconclusive")
               for h in hyps.values())
    n = len(list((run / "exps").iterdir()))
    again = L.backend_stage(run, incumbent=out["incumbent"], t_budget_min=120, t_start=0, timeout_s=300)
    assert again["incumbent"] == out["incumbent"] and len(list((run / "exps").iterdir())) == n   # no rerun


def test_backend_rung_timeout_is_capped_by_the_budget_share(tmp_path, monkeypatch):
    """s87: a slow rung (CatBoost CTRs: ~15-45 ms per tree at any row count) may not take a short run's budget."""
    run = _run_dir(tmp_path, n=200)
    assert run_experiment(run, "s01", {"family": "gbdt", "n_estimators": 20, "num_leaves": 8, "name": "s01"},
                          timeout_s=300)["status"] == "ok"
    seen = []

    class _Stop(Exception):
        pass

    def fake_init(self, *a, **kw):
        seen.append(kw["timeout_s"])
        raise _Stop

    monkeypatch.setattr(PL.Planner, "__init__", fake_init)
    import time
    for budget, cap in ((4, 300), (240, 300), (240, 1e9)):
        import shutil
        shutil.rmtree(run / L.BACKEND_SUBDIR, ignore_errors=True)
        try:
            L.backend_stage(run, incumbent="s01", t_budget_min=budget, t_start=time.time(), timeout_s=cap,
                            log=lambda *_: None)
        except _Stop:
            pass
    assert seen == [L.BACKEND_SHARE * 4 * 60 / 2, 300, L.BACKEND_SHARE * 240 * 60 / 2]
