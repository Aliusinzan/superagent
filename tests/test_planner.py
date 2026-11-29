"""Module 2.10 planner, offline: the real LLMClient + ledger against a scripted local stub server."""
import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from superagent import folds as F
from superagent import planner as PL
from superagent.executor import run_experiment
from superagent.ledger import Caps, Ledger, load_prices
from superagent.llm import LLMClient
from superagent.state import read_jsonl
from superagent.task import TARGET_COL, TaskSpec
from conftest import calibrated
from test_llm_ledger import MODELS, PRICES_YAML, Stub

SWITCHES = {"gbdt": True, "linear": True, "tfidf_linear": True, "pairwise": True, "stack": True}


def _run_dir(tmp_path, n=800):
    """Interaction signal (x1 * x2): a linear floor is near chance, trees are not."""
    rng = np.random.default_rng(3)
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    (run / "sealed").mkdir()

    def frame(m):
        return pd.DataFrame({"x1": rng.normal(size=m), "x2": rng.normal(size=m), "c": rng.choice(["a", "b"], m)})
    tr = frame(n)
    tr[TARGET_COL] = ((tr["x1"] * tr["x2"] + rng.normal(0, 0.3, n)) > 0).astype(int)
    tr.to_parquet(run / "data" / "train.parquet")
    frame(60).to_parquet(run / "sealed" / "test_X.parquet")
    spec = TaskSpec(task_dir=str(tmp_path), modality="tabular", target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=["x1", "x2", "c"], text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": n})
    (run / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    (run / "structure.json").write_text(json.dumps({"parallel": [], "entities": {"candidates": []}}),
                                        encoding="utf-8")
    F.save(F.make_folds(tr[TARGET_COL].to_numpy(), {"entities": {"candidates": []}}), run)
    res = run_experiment(run, "floor", {"family": "linear", "name": "floor_linear"}, timeout_s=300)
    assert res["status"] == "ok"
    return run


def _client(tmp_path, stub, caps=None):
    p = tmp_path / "prices.yaml"
    p.write_text(PRICES_YAML, encoding="utf-8")
    led = Ledger(tmp_path / "task_ledger", "a1", load_prices(p), caps or Caps(), run_dir=tmp_path / "run")
    return LLMClient(led, tmp_path / "task_ledger" / "cache", MODELS, base_url=stub.url, api_key="k",
                     backoff_s=0.0)


def _reply(action="experiment", config=None, gain=0.0, hyp="h", ev="e", minutes=None):
    return (200, json.dumps({"action": action, "config": config, "hypothesis": hyp, "evidence": ev,
                             "predicted_gain": gain, "est_minutes": minutes}),
            {"prompt_tokens": 3000, "completion_tokens": 150})


GBDT = {"family": "gbdt", "n_estimators": 150, "num_leaves": 8, "learning_rate": 0.1}
WEAK = {"family": "linear", "C": 0.01}


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


def test_proposal_schema():
    with pytest.raises(ValueError):
        PL.Proposal(action="experiment", config=None, hypothesis="x", evidence="y")
    with pytest.raises(ValueError):
        PL.Proposal(action="experiment", config={"family": "linear"}, hypothesis="x", evidence=" ")
    assert PL.Proposal(action="stop").config is None


def test_menu_digest_hides_switched_off_families():
    s = PL.menu_digest({"gbdt": True, "linear": True})
    assert "family=gbdt:" in s and "family=linear:" in s and "family=embed_linear" not in s
    assert "family=stack" not in s and "family=mixed_gbdt" in s      # floors always on
    assert "CrossOp:" in s


def test_config_key_ignores_name_and_hypothesis():
    assert PL.config_key({"family": "x", "a": 1, "name": "n"}) == PL.config_key({"a": 1, "family": "x",
                                                                                   "hypothesis": "h"})
    assert PL.config_key({"family": "x", "a": 1}) != PL.config_key({"family": "x", "a": 2})


def test_raw_floor_config_and_menu_runner_are_one_duplicate():
    """A raw floor config and the same config proposed through the menu (defaults filled in) share a key."""
    from superagent import menu as M
    spec = TaskSpec(task_dir="x", modality="tabular", target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=["x1", "x2", "c"], text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": 100})
    runner = M.admit({"family": "linear", "C": 1.0, "hypothesis": "h"}, spec, switches=SWITCHES).runner
    assert PL.config_key(runner) in PL.normalised_keys({"family": "linear", "name": "floor_linear"})
    assert PL.config_key(runner) not in PL.normalised_keys({"family": "linear", "C": 0.5})


def test_scripted_run_logs_confirmed_and_refuted(tmp_path, stub):
    """S12 acceptance: a scripted run, end to end, logs one confirmed and one refuted hypothesis."""
    run = _run_dir(tmp_path)
    stub.script = [
        # round 1: A proposes trees (big gain), B a weaker linear (small gain) -> trees run, linear queued
        _reply(config=GBDT, gain=0.2, hyp="the label is an interaction; trees can split on it",
               ev="linear floor near chance"),
        _reply(config=WEAK, gain=0.01, hyp="stronger regularisation", ev="floor"),
        # round 2: A invalid family (refused), B duplicate of the trees (refused) -> the queued linear runs
        _reply(config={"family": "nope"}, gain=0.5),
        _reply(config=dict(GBDT, name="again"), gain=0.3),
        # round 3: two stops
        _reply("stop", ev="nothing left"), _reply("stop", ev="nothing left"),
    ]
    cli = _client(tmp_path, stub)
    pl = PL.Planner(run, cli, t_budget_min=120, max_rounds=10, switches=SWITCHES, timeout_s=300)
    out = pl.run()

    assert out["stop_reason"] == "3 stop answers" or out["stop_reason"].endswith("stop answers")
    assert out["rounds"] == 3 and out["incumbent"] == "p01"
    hyps = {h["id"]: h for h in PL.hypotheses(run)}
    assert hyps["h01"]["status"] == "confirmed" and hyps["h01"]["gate"]["accept"]
    assert hyps["h02"]["status"] == "refuted" and hyps["h02"]["incumbent"] == "p01"
    assert hyps["h02"]["config"]["C"] == 0.01                        # the queued proposal from round 1
    lines = read_jsonl(run / "hypotheses.jsonl")
    assert [l["status"] for l in lines] == ["open", "confirmed", "open", "refuted"]

    rounds = read_jsonl(run / "planner" / "rounds.jsonl")
    assert [o["outcome"] for o in rounds[0]["proposals"]] == ["admitted", "admitted"]
    assert rounds[0]["queue"] and rounds[1]["queue"] == []
    r2 = {o["slot"]: o for o in rounds[1]["proposals"]}
    assert r2["A"]["outcome"] == "refused" and "schema" in r2["A"]["reason"]
    assert r2["B"]["outcome"] == "refused" and r2["B"]["reason"].startswith("duplicate: same runner config as experiment p01")
    assert {f["stage"] for f in rounds[1]["failed"]} == {"schema", "duplicate"}

    # ledger: six planner calls at temperature 0.7, all logged and priced; experiments recorded
    assert len(stub.requests) == 6 and all(r["temperature"] == 0.7 for r in stub.requests)
    calls = [r for r in read_jsonl(tmp_path / "task_ledger" / "llm_calls.jsonl") if r["status"] == "ok"]
    assert len(calls) == 6 and all(c["purpose"] == "planner" for c in calls)
    assert len(read_jsonl(run / "experiments.jsonl")) == 2

    # prompts: slots differ, state carries leaderboard + failures + diagnostics, never the holdout
    a = json.loads((run / "planner" / "prompts" / "02_A.json").read_text(encoding="utf-8"))
    b = json.loads((run / "planner" / "prompts" / "02_B.json").read_text(encoding="utf-8"))
    assert a != b and a[1]["content"].startswith("Proposal slot A")
    user = a[1]["content"]
    assert '"leaderboard_top5"' in user and '"p01"' in user and "Per class" in user
    assert "holdout" not in user.lower()
    state = json.loads(user.split("STATE:\n", 1)[1])
    assert state["incumbent"] == "p01" and len(state["last_attempts"]) == 1
    assert state["budget"]["cost_fraction"] > 0


def test_resume_restores_state_and_replays_from_cache(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [_reply(config=GBDT, gain=0.2), _reply("stop"), _reply("stop"), _reply("stop")]
    cli = _client(tmp_path, stub)
    pl = PL.Planner(run, cli, t_budget_min=120, max_rounds=1, switches=SWITCHES, timeout_s=300)
    assert pl.run()["stop_reason"] == "max_rounds 1"
    n_req = len(stub.requests)
    pl2 = PL.Planner(run, _client(tmp_path, stub), t_budget_min=120, max_rounds=2, switches=SWITCHES)
    assert (pl2.round, pl2.incumbent, pl2.stop_answers) == (1, "p01", 1)
    assert pl2.step() is not None and pl2.stop_answers == 3 and len(stub.requests) == n_req + 2


def test_stop_rules_fire_before_any_call(tmp_path, stub):
    run = _run_dir(tmp_path)
    now = [1000.0]
    cli = _client(tmp_path, stub)
    pl = PL.Planner(run, cli, t_budget_min=10, t_start=1000.0, clock=lambda: now[0], switches=SWITCHES)
    now[0] += 8.0 * 60                                                 # 80% of 10 minutes
    assert pl.run()["stop_reason"].startswith("80%") and stub.requests == []
    pl = PL.Planner(run, cli, switches=SWITCHES)
    pl.rejections = pl.rejection_limit()       # 2 x MAX_REJECTIONS this early in the budget (s41)
    assert pl.step() is None and "non-confirmed" in pl.stopped
    # cost governor: an attempt already past 90% of its cap stops planner calls
    (tmp_path / "x").mkdir()
    cli2 = _client(tmp_path / "x", stub, caps=Caps(task=Decimal("17"), attempt=Decimal("0.001")))
    cli2.ledger.hold(Decimal("0.00095"), purpose="test")   # on file: the ledger re-reads totals under its lock
    pl = PL.Planner(run, cli2, switches=SWITCHES)
    assert pl.step() is None and pl.stopped.startswith("cost governor") and stub.requests == []


@pytest.mark.skipif(not calibrated("gbdt_lightgbm", "linear"),
                    reason="the time margin reads bench/hardware.json rates (big gbdt refused, weak linear runs)")
def test_time_refusal_and_failed_run_is_inconclusive(tmp_path, stub, monkeypatch):
    run = _run_dir(tmp_path)
    import superagent.executor as EX
    monkeypatch.setattr(EX, "run_experiment", lambda run_dir, exp_id, cfg, timeout_s=0: {
        "exp_id": exp_id, "status": "failed:error", "minutes": 0.01, "config": cfg,
        "error": {"message": "boom"}})
    stub.script = [_reply(config=dict(GBDT, n_estimators=20000, learning_rate=0.001), gain=0.3),
                   _reply(config=WEAK, gain=0.01)]
    pl = PL.Planner(run, _client(tmp_path, stub), t_budget_min=30.0, max_rounds=1, switches=SWITCHES)
    pl.t_start -= 23.9 * 60                                            # 0.1 min left before the 80% line
    monkeypatch.setattr(PL.Planner, "minutes_left", lambda self: 0.5)
    rec = pl.step()
    outs = {o["slot"]: o for o in rec["proposals"]}
    assert outs["A"]["outcome"] == "refused" and outs["A"]["reason"] == "time", outs
    assert rec["attempt"]["exp_id"] == "p01" and rec["attempt"]["outcome"] == "inconclusive (run failed)"
    h = PL.hypotheses(run)[0]
    assert h["status"] == "inconclusive" and "failed:error" in h["reason"]
    assert pl.rejections == 1 and any(f["stage"] == "run" for f in pl.failed)


def test_early_stop_answers_declined_until_min_stop_share(tmp_path, stub):
    """s77: with min_stop_share, stops before that share of the budget are declined (not counted) and the prompt
    says when stops are accepted; once the clock passes it, two stops end the search."""
    run = _run_dir(tmp_path)
    now = [1000.0]
    stub.script = [_reply("stop"), _reply("stop"), _reply("stop"), _reply("stop")]
    pl = PL.Planner(run, _client(tmp_path, stub), t_budget_min=100, max_rounds=10, switches=SWITCHES,
                    clock=lambda: now[0], t_start=1000.0, min_stop_share=0.5)
    rec = pl.step()
    assert [o["outcome"] for o in rec["proposals"]] == ["stop_declined", "stop_declined"]
    assert pl.stop_answers == 0 and pl.stop_reason() is None
    state = json.loads(stub.requests[0]["messages"][1]["content"].split("STATE:\n", 1)[1])
    assert state["budget"]["stop_accepted_after_min"] == 50.0 and "declined" in state["budget"]["note"]
    now[0] += 51 * 60
    rec = pl.step()
    assert [o["outcome"] for o in rec["proposals"]] == ["stop", "stop"] and pl.stop_reason() == "2 stop answers"


def test_non_confirmed_stop_held_back_until_min_stop_share(tmp_path, stub):
    """s78: a 60-min hybrid+ coupon search ended at 10 min on 8 non-confirmed rounds in a row. With min_stop_share
    the streak keeps counting but does not stop the search before that share of the budget; past it, it does."""
    run = _run_dir(tmp_path)
    now = [1000.0]
    pl = PL.Planner(run, _client(tmp_path, stub), t_budget_min=60, switches=SWITCHES,
                    clock=lambda: now[0], t_start=1000.0, min_stop_share=0.5)
    now[0] += 10 * 60
    pl.rejections = pl.rejection_limit() + 3
    assert pl.stop_reason() is None
    now[0] += 21 * 60                                                  # 31 of 60 minutes
    assert pl.stop_reason() == f"{pl.rejections} non-confirmed rounds in a row"
    pl0 = PL.Planner(run, _client(tmp_path, stub), t_budget_min=60, switches=SWITCHES,
                     clock=lambda: 1000.0 + 600, t_start=1000.0)
    pl0.rejections = pl0.rejection_limit()                              # guard off: stops at once, as before
    assert "non-confirmed" in pl0.stop_reason()


def test_cli_default_min_stop_share_is_on():
    """The guard is on in code even when config.yaml lacks the key (user, s78: make it permanent)."""
    from pathlib import Path
    assert PL.MIN_STOP_SHARE == 0.5
    src = (Path(__file__).resolve().parents[1] / "superagent" / "cli.py").read_text(encoding="utf-8")
    assert '.get("min_stop_share", MIN_STOP_SHARE)' in src


def test_stop_counts_at_once_without_min_stop_share(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [_reply("stop"), _reply("stop")]
    pl = PL.Planner(run, _client(tmp_path, stub), t_budget_min=100, switches=SWITCHES)
    pl.step()
    assert pl.stop_answers == 2 and "stop_accepted_after_min" not in pl.compressed_state()["budget"]


def test_repo_config_min_stop_share():
    """The shipped config turns the early-stop guard on for hybrid+ (read from the file, not SA_CONFIG)."""
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["planner"]["min_stop_share"] == 0.5


def test_round_cap_scales_with_budget():
    """s81: hybrid+ round cap = max(30, 15 per budget hour); s80c headlines hit 30 rounds with ~5 h left."""
    from superagent.planner import MAX_ROUNDS, round_cap
    assert round_cap(60) == MAX_ROUNDS == 30 and round_cap(5) == 30
    assert round_cap(240) == 60 and round_cap(420) == 105 and round_cap(600) == 150
    assert round_cap(420, per_hour=0) == 30
