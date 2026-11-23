"""Module 2.8 schema engineer, offline: the real LLMClient + ledger against the scripted stub, real experiments.

Data: a key column `offer` whose values name two frequency columns; the label is "the named column says often"
(plus noise). A linear floor on one-hot inputs cannot read that; match_lookup(offer) gives it directly.
"""
import json

import numpy as np
import pandas as pd
import pytest

from superagent import folds as F
from superagent import planner as PL
from superagent import schema as S
from superagent.executor import run_experiment
from superagent.state import read_jsonl
from superagent.task import TARGET_COL, TaskSpec
from test_llm_ledger import Stub
from test_planner import SWITCHES, _client

FREQ = ["never", "rarely", "often"]
COLS = ["offer", "GymPass", "BookClub", "noise1", "noise2", "x"]
LOOKUP = {"op": "match_lookup", "key": "offer", "table": {"Gym pass": "GymPass", "Book club": "BookClub"},
          "order": FREQ}
JUNK = {"op": "cross", "cols": ["noise1", "noise2"]}


def _profile(df):
    cols = {}
    for c in COLS:
        if c == "x":
            cols[c] = {"kind": "numeric", "n_unique": int(df[c].nunique())}
            continue
        vc = df[c].value_counts()
        cols[c] = {"kind": "categorical", "n_unique": int(len(vc)), "missing": 0,
                   "top_values": [{"value": str(v), "count": int(n),
                                   "target_mean": round(float(df.loc[df[c] == v, TARGET_COL].mean()), 3)}
                                  for v, n in vc.items()]}
    return {"modality": "tabular", "columns": cols, "structure": {}}


def _run_dir(tmp_path, n=900, readme="Predict whether the member accepts the offer."):
    rng = np.random.default_rng(7)
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    (run / "sealed").mkdir()

    def frame(m):
        return pd.DataFrame({"offer": rng.choice(["Gym pass", "Book club"], m),
                             "GymPass": rng.choice(FREQ, m), "BookClub": rng.choice(FREQ, m),
                             "noise1": rng.choice(list("abcd"), m), "noise2": rng.choice(list("pqr"), m),
                             "x": rng.normal(size=m)})
    tr = frame(n)
    named = np.where(tr["offer"] == "Gym pass", tr["GymPass"], tr["BookClub"])
    p = np.select([named == "often", named == "rarely"], [0.9, 0.5], 0.1)
    tr[TARGET_COL] = (rng.random(n) < p).astype(int)
    tr.to_parquet(run / "data" / "train.parquet")
    frame(60).to_parquet(run / "sealed" / "test_X.parquet")
    spec = TaskSpec(task_dir=str(tmp_path), modality="tabular", target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=COLS, text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": n}, readme=readme)
    (run / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    (run / "profile.json").write_text(json.dumps(_profile(tr)), encoding="utf-8")
    (run / "structure.json").write_text(json.dumps({"parallel": [], "entities": {"candidates": []}}),
                                        encoding="utf-8")
    F.save(F.make_folds(tr[TARGET_COL].to_numpy(), {"entities": {"candidates": []}}), run)
    res = run_experiment(run, "floor", {"family": "linear", "name": "floor_linear"}, timeout_s=300)
    assert res["status"] == "ok"
    return run


def _reply(ops, meaningful=True):
    return (200, json.dumps({"names_meaningful": meaningful, "ops": ops}),
            {"prompt_tokens": 2500, "completion_tokens": 300})


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


def _planner(tmp_path, run, stub, **kw):
    return PL.Planner(run, _client(tmp_path, stub), t_budget_min=kw.pop("t_budget_min", 120), switches=SWITCHES,
                      timeout_s=300, **kw)


def test_bundle_loo_keeps_the_lookup_and_confirms_it(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [_reply([{**LOOKUP, "why": "offer values name GymPass / BookClub"},
                           {**JUNK, "why": "maybe"},
                           {"op": "cross", "cols": ["offer", "nope"], "why": "bad column"}]),
                   _reply([])]                                           # round 2: round 1's kept set is final
    pl = _planner(tmp_path, run, stub)
    rec = S.run_schema(pl)

    assert rec["error"] is None and rec["skipped"] is None and rec["fallback"] is None
    assert [r["reason"][:4] for r in rec["rejected"]] == ["data"]       # the unknown column, refused by the menu
    r1 = rec["rounds"][0]
    assert r1["bundle"]["exp_id"] == "s01" and r1["bundle"]["vs_floor"]["accept"]
    loo = {row["op"]: row for row in r1["loo"]}
    assert loo[1]["kept"] and loo[1]["loo_gain"] > 0.05                  # dropping the lookup hurts
    assert not loo[2]["kept"]                                            # the noise cross does not help
    assert r1["kept"]["exp_id"] == "s02"
    assert [o["op"] for o in r1["best"]["ops"]] == ["match_lookup"] or r1["best"]["exp_id"] == "s01"
    assert r1["hypothesis"]["status"] == "confirmed"
    assert pl.incumbent == r1["best"]["exp_id"] and rec["incumbent"] == pl.incumbent
    assert rec["stop"] == "round 2: no further ops"

    # leave-one-out runs stay out of the leaderboard; bundle and kept set are in it
    assert {r["exp_id"] for r in pl.leaderboard()} == {"floor", "s01", "s02"}
    assert (run / "screen" / "s01_loo01" / "cv.json").exists()
    hyps = {h["id"]: h for h in PL.hypotheses(run)}
    assert hyps["sh01"]["source"] == "schema" and hyps["sh01"]["status"] == "confirmed"
    assert "offer values name" in hyps["sh01"]["evidence"]

    # two pro calls, purpose schema; round 2 carries round 1's leave-one-out table
    calls = [c for c in read_jsonl(tmp_path / "task_ledger" / "llm_calls.jsonl") if c["status"] == "ok"]
    assert [c["purpose"] for c in calls] == ["schema", "schema"]
    r2 = stub.requests[1]["messages"]
    assert len(r2) == 4 and "loo_gain" in r2[-1]["content"] and "ROUND 1 RESULT" in r2[-1]["content"]
    first = stub.requests[0]["messages"][1]["content"]
    assert "LOOKUP CANDIDATES" in first and '"offer"' in first and "MatchLookupOp" in first
    assert "README" in first and "accepts the offer" in first and "GymPass: categorical" in first

    # once per run: a second call reads the record, no request, no experiment
    n = len(stub.requests)
    assert S.run_schema(_planner(tmp_path, run, stub)) == rec and len(stub.requests) == n


def test_crash_before_the_record_reruns_free(tmp_path, stub):
    """No record yet (crash mid-stage): the rerun replays the LLM from the cache and reuses finished runs."""
    run = _run_dir(tmp_path)
    stub.script = [_reply([LOOKUP]), _reply([])]
    rec = S.run_schema(_planner(tmp_path, run, stub))
    n_req = len(stub.requests)
    mtime = (run / "exps" / "s01" / "result.json").stat().st_mtime
    (run / "schema" / "schema.json").unlink()
    rec2 = S.run_schema(_planner(tmp_path, run, stub))
    assert len(stub.requests) == n_req                                    # cache replay
    assert (run / "exps" / "s01" / "result.json").stat().st_mtime == mtime   # run reused
    assert rec2["rounds"][0]["best"] == rec["rounds"][0]["best"]
    assert [h["status"] for h in read_jsonl(run / "hypotheses.jsonl")] == ["open", "confirmed"]  # not twice
    replays = [c for c in read_jsonl(tmp_path / "task_ledger" / "llm_calls.jsonl") if c["status"] == "replay"]
    assert len(replays) == 2


def test_meaningless_names_fall_back_to_statistical_crosses(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [_reply([], meaningful=False)]
    rec = S.run_schema(_planner(tmp_path, run, stub))
    assert rec["fallback"]["reason"] == "names carry no meaning"
    crosses = rec["fallback"]["crosses"]
    assert crosses and all(c["op"] == "cross" for c in crosses) and len(crosses) <= S.N_CROSSES
    # the joint value of the key and a named column carries the signal: that pair ranks first
    assert set(crosses[0]["cols"]) & {"offer"} and set(crosses[0]["cols"]) & {"GymPass", "BookClub"}
    assert rec["rounds"] and rec["rounds"][0]["bundle"]["status"] == "ok"
    assert len(stub.requests) == 1                                        # no second round after a fallback


def test_llm_failure_records_error_and_falls_back(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [(200, "not json", {"prompt_tokens": 10, "completion_tokens": 2}),
                   (200, "still not json", {"prompt_tokens": 10, "completion_tokens": 2})]
    rec = S.run_schema(_planner(tmp_path, run, stub))
    assert rec["error"].startswith("skipped:") and rec["fallback"]["reason"] == "LLM call failed"
    assert not rec.get("refused")


def test_refusal_is_flagged(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [(401, None, None)]
    rec = S.run_schema(_planner(tmp_path, run, stub))
    assert rec["refused"] is True and rec["fallback"]["reason"] == "LLM call failed"   # crosses need no LLM


def test_skipped_when_the_floor_takes_no_feature_ops(tmp_path, stub):
    run = _run_dir(tmp_path)
    cfg = run / "exps" / "floor" / "config.json"
    cfg.write_text(json.dumps({"family": "tfidf_linear"}), encoding="utf-8")
    rec = S.run_schema(_planner(tmp_path, run, stub))
    assert "takes no feature_ops" in rec["skipped"] and stub.requests == []


def test_time_share_bounds_the_stage(tmp_path, stub):
    """With no time left for the schema stage nothing runs and no call is made."""
    run = _run_dir(tmp_path)
    eng = S.SchemaEngineer(_planner(tmp_path, run, stub), share=0.0)
    rec = eng.run()
    assert rec["stop"] == "schema time share used" and stub.requests == [] and rec["rounds"] == []


def test_validate_ops_caps_and_dedupes(tmp_path):
    run = _run_dir(tmp_path)
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    base = {"family": "linear", "name": "floor_linear"}
    raw = [dict(LOOKUP), dict(LOOKUP, why="again")] + [
        {"op": "ordinal_map", "col": c, "order": FREQ} for c in ("GymPass", "BookClub")] + [
        {"op": "cross", "cols": list(p)} for p in
        [("noise1", "noise2"), ("noise1", "offer"), ("noise2", "offer"), ("GymPass", "offer"), ("BookClub", "offer"),
         ("GymPass", "BookClub"), ("noise1", "GymPass"), ("noise1", "BookClub"), ("noise2", "GymPass"),
         ("noise2", "BookClub"), ("noise1", "noise2", "offer")]]
    ops, whys, rej = S.validate_ops(raw, base, spec, run_dir=run, switches=SWITCHES)
    assert len(ops) == S.MAX_OPS
    reasons = [r["reason"] for r in rej]
    assert "duplicate of an earlier op" in reasons and any(r.startswith("beyond the first") for r in reasons)


def test_prompt_names_no_dataset_and_carries_no_paths(tmp_path, stub):
    run = _run_dir(tmp_path, readme="Data from C:\\sa_data\\tasks\\secret_task_name\\train.csv, see https://x.org/a")
    stub.script = [_reply([])]
    S.run_schema(_planner(tmp_path, run, stub))
    text = "\n".join(m["content"] for m in stub.requests[0]["messages"])
    assert "sa_data" not in text and "x.org" not in text and "<path>/train.csv" in text


def test_cli_hybrid_runs_the_schema_stage_before_the_planner(tmp_path, monkeypatch):
    from superagent import cli
    from test_llm_ledger import MODELS, PRICES_YAML
    from test_search import _task
    stub = Stub()
    parse = (200, json.dumps({"metric": "accuracy", "target": "label", "column_names": None}),
             {"prompt_tokens": 200, "completion_tokens": 20})
    stub.script = [parse,
                   _reply([{"op": "ordinal_map", "col": "lvl", "order": ["low", "mid", "high"], "why": "levels"}]),
                   _reply([])]
    stub.default = (200, json.dumps({"action": "stop", "evidence": "enough"}),
                    {"prompt_tokens": 100, "completion_tokens": 20})
    try:
        (tmp_path / "root").mkdir()
        (tmp_path / "root" / "prices.yaml").write_text(PRICES_YAML, encoding="utf-8")
        import superagent.menu as M
        monkeypatch.setattr(M, "ROOT", tmp_path / "root")
        cfg = cli.load_config()
        cfg["llm"]["models"] = dict(MODELS)
        monkeypatch.setattr(cli, "load_config", lambda: cfg)
        monkeypatch.setenv("SA_LLM_BASE_URL", stub.url)
        monkeypatch.setenv("SA_LLM_API_KEY", "k")
        monkeypatch.setenv("SA_LEDGER_ROOT", str(tmp_path / "ledgers"))
        task, run = _task(tmp_path / "task", n_train=300), tmp_path / "run"
        assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--budget-min", "4"]) == 0
        assert cli.main(["verify", str(run)]) == 0
        st = json.loads((run / "state.json").read_text(encoding="utf-8"))
        res = st["stages"]["search"]["result"]
        assert res["schema"]["rounds"] == 1 and res["schema"]["error"] is None
        rec = json.loads((run / "schema" / "schema.json").read_text(encoding="utf-8"))
        assert rec["rounds"][0]["bundle"]["status"] == "ok" and rec["rounds"][0]["hypothesis"]["id"] == "sh01"
        purposes = [c["purpose"] for c in read_jsonl(next((tmp_path / "ledgers").glob("t-*/llm_calls.jsonl")))
                    if c["status"] == "ok"]
        assert purposes[:4] == ["parse_check", "schema", "schema", "analyst"] and "planner" in purposes
        pc = json.loads((run / "parse_check.json").read_text(encoding="utf-8"))   # 2.3: agrees, no warning
        assert pc["agree"] == ["metric", "target"] and pc["warnings"] == [] and st["stages"]["load"]["result"][
            "warnings"] == []
    finally:
        stub.close()


def test_k7_hit_rule():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "scripts" / "k7_check.py"
    spec = importlib.util.spec_from_file_location("k7_check", p)
    k7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k7)
    cands = [{"key": "offer", "value_to_columns": {"Gym pass": ["GymPass"], "Book club": ["BookClub"]}}]
    assert k7.k7_hit([LOOKUP], cands)
    assert not k7.k7_hit([dict(LOOKUP, table={"Gym pass": "GymPass"})], cands)        # one value only
    assert not k7.k7_hit([dict(LOOKUP, key="noise1")], cands) and not k7.k7_hit([JUNK], cands)


def test_outage_writes_no_record_so_the_stage_is_retried(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [(503, None, None)] * 10
    pl = _planner(tmp_path, run, stub)
    pl.llm.backoff_s = 0.0
    rec = S.run_schema(pl)
    assert rec["transient"] is True and rec["fallback"] is None and rec["rounds"] == []
    assert not (run / "schema" / "schema.json").exists()
