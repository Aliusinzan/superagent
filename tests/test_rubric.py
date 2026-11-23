"""Module 4.5 rubric annotation, offline: the real LLMClient + ledger against a stub that writes a rubric and
scores items like an oracle reader, real experiments, real packaging.

Data: each text is one sentiment word plus two neutral words, all random strings drawn from large vocabularies,
so a TF-IDF floor sees almost every word once and stays near chance; the stub "reads" the sentiment word (it
knows the positive vocabulary) and scores attribute 1 high for it. The label follows the sentiment word (10%
noise). Rubric scores carry the signal the floor cannot learn.
"""
import json
import re
import subprocess
import sys
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from superagent import folds as F
from superagent import planner as PL
from superagent import rubric as R
from superagent.executor import run_experiment
from superagent.features import FeatureOps, rubric_items, rubric_key, set_rubric_scores
from superagent.ledger import Caps, Ledger, ledger_total, load_prices
from superagent.package import package
from superagent.state import read_jsonl
from superagent.task import TARGET_COL, TaskSpec
from test_llm_ledger import PRICES_YAML, Stub
from test_planner import SWITCHES, _client
from test_search import no_catboost  # noqa: F401  (fixture)

RNG = np.random.default_rng(3)


def _words(n):
    return ["".join(RNG.choice(list("abcdefghijklmnopqrstuvwxyz"), 7)) for _ in range(n)]


POS, NEG, NEUTRAL = _words(1500), _words(1500), _words(800)
POS_SET = set(POS)
ATTRS = [{"name": f"attr{i}", "question": f"question {i}?", "low": "low", "high": "high"} for i in range(6)]


def _frame(rng, m, with_num=False):
    pos = rng.random(m) < 0.5
    sent = np.where(pos, rng.choice(POS, m), rng.choice(NEG, m))
    text = [f"{s} {a} {b}" for s, a, b in zip(sent, rng.choice(NEUTRAL, m), rng.choice(NEUTRAL, m))]
    df = pd.DataFrame({"text": text})
    if with_num:
        df["x"] = rng.normal(size=m)
    y = np.where(rng.random(m) < 0.9, pos, ~pos).astype(int)
    return df, y


def _run_dir(tmp_path, n=600, n_test=60, with_num=False, floor=None):
    rng = np.random.default_rng(11)
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    (run / "sealed").mkdir()
    tr, y = _frame(rng, n, with_num)
    tr[TARGET_COL] = y
    tr.to_parquet(run / "data" / "train.parquet")
    te, y_te = _frame(rng, n_test, with_num)
    te.to_parquet(run / "sealed" / "test_X.parquet")
    feats = ["text"] + (["x"] if with_num else [])
    spec = TaskSpec(task_dir=str(tmp_path), modality="mixed" if with_num else "text", target="y", classes=[0, 1],
                    metric="accuracy", feature_cols=feats, text_cols=["text"], image_col=None, id_col=None,
                    has_val=False, n_rows={"train": n, "test": n_test}, readme="Is the short note positive?")
    (run / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    (run / "profile.json").write_text(json.dumps({"modality": spec.modality, "columns": {}}), encoding="utf-8")
    (run / "structure.json").write_text(json.dumps({"parallel": [], "entities": {"candidates": []}}),
                                        encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({"test_rows": n_test}), encoding="utf-8")
    F.save(F.make_folds(y, {"entities": {"candidates": []}}), run)
    res = run_experiment(run, "floor", floor or {"family": "tfidf_linear", "name": "floor_tfidf"}, timeout_s=300)
    assert res["status"] == "ok"
    return run, y_te


ITEM_RE = re.compile(r"\[(\d+)\]\n(.*?)(?=\n\n\[\d+\]\n|\Z)", re.S)


def oracle(body, bad_batches=()):
    """Stub reply: a rubric for the rubric call; oracle scores (attr 1 = 5 for a positive word) otherwise."""
    system = body["messages"][0]["content"]
    usage = {"prompt_tokens": 1200, "completion_tokens": 150}
    if system.startswith("You design an annotation rubric"):
        return 200, json.dumps({"attributes": ATTRS}), usage
    items = ITEM_RE.findall(body["messages"][1]["content"])
    oracle.calls += 1
    if oracle.calls in bad_batches:
        items = items[:-1]                                   # one item short: the batch fails validation
    scores = [[5 if t.split()[0] in POS_SET else 1, 3, 3, 2, 4, 3] for _, t in items]
    return 200, json.dumps({"scores": scores}), usage


@pytest.fixture
def stub():
    s = Stub()
    oracle.calls = 0
    s.responder = oracle
    yield s
    s.close()


def _planner(tmp_path, run, stub, caps=None, **kw):
    return PL.Planner(run, _client(tmp_path, stub, caps), t_budget_min=kw.pop("t_budget_min", 120),
                      switches=SWITCHES, timeout_s=300, **kw)


def _ledger_rows(tmp_path):
    return read_jsonl(tmp_path / "task_ledger" / "llm_calls.jsonl")


def test_text_floor_gets_member_and_stack_confirmed_then_test_scored_and_packaged(tmp_path, stub):
    run, y_te = _run_dir(tmp_path)
    pl = _planner(tmp_path, run, stub)
    rec = R.run_rubric(pl)

    assert rec["skipped"] is None and rec["stop"] is None and rec["error"] is None, rec
    assert [a["name"] for a in rec["attributes"]] == [a["name"] for a in ATTRS]
    assert rec["pilot"]["items"] == R.PILOT and rec["annotation"]["scored"] == rec["labelled_items"] == 600
    assert [e["exp_id"] for e in rec["experiments"]] == ["r01", "r02"]          # member, then the stack
    assert rec["hypothesis"]["status"] == "confirmed" and pl.incumbent == "r02" == rec["incumbent"]
    hyps = {h["id"]: h for h in PL.hypotheses(run)}
    assert hyps["rh01"]["source"] == "rubric" and hyps["rh01"]["status"] == "confirmed"
    assert (run / "rubric" / "scores.parquet").exists() and (run / "rubric" / "frozen_prompt.json").exists()

    # the prompts: the rubric call sees misclassified training items; no call ever contains a test item
    test_items = set(rubric_items(pd.read_parquet(run / "sealed" / "test_X.parquet"), ["text"]))
    sent = "\n".join(m["content"] for b in stub.requests for m in b["messages"])
    assert not any(t in sent for t in test_items)
    assert "misclassified" in stub.requests[0]["messages"][1]["content"]

    # the test rows' worst case is held: counted in the totals, not yet released
    rows = _ledger_rows(tmp_path)
    holds = [r for r in rows if r.get("role") == "hold"]
    assert [h["status"] for h in holds] == ["pending"] and Decimal(holds[0]["reserved_cny"]) > 0
    purposes = {r["purpose"] for r in rows if r["status"] == "ok"}
    assert purposes == {"rubric", "rubric_pilot"}

    # after the lock: a fresh client (another process), test rows scored with the frozen prompt, hold released
    client2 = _client(tmp_path, stub)
    n_before = len(stub.requests)
    out = R.prepare_test(run, "r02", client2)
    assert out["uses_rubric"] and out["hold_released"] and out["scored"] == out["items"]
    new = stub.requests[n_before:]
    assert all(b["messages"][0]["content"] == json.loads(
        (run / "rubric" / "frozen_prompt.json").read_text(encoding="utf-8"))["system"] for b in new)
    rows = _ledger_rows(tmp_path)
    assert [h["status"] for h in rows if h.get("role") == "hold"] == ["pending", "released"]
    assert {r["purpose"] for r in rows[-len(new):] if r["status"] == "ok"} == {"rubric_test"}
    assert ledger_total(tmp_path / "task_ledger" / "llm_calls.jsonl") == client2.ledger.spent()[0]

    info = package(run, "r02")                                   # standalone predict.py byte-identical inside
    assert info["standalone_identical"]
    assert (run / "final" / "solution" / "model" / "rubric_scores.parquet").exists()
    pred = pd.read_csv(run / "final" / "predictions.csv")["y"].to_numpy()
    assert (pred == y_te).mean() > 0.75                         # the floor alone is near chance here

    # the standalone predictor run on its own folder reads the shipped test scores
    out_csv = tmp_path / "again.csv"
    sol = run / "final" / "solution"
    subprocess.run([sys.executable, "-I", str(sol / "predict.py"), str(run / "sealed" / "test_X.parquet"),
                    str(out_csv)], cwd=str(sol), check=True, capture_output=True)
    assert out_csv.read_bytes() == (run / "final" / "predictions.csv").read_bytes()

    # once per run: a second call reads the record, no request
    n = len(stub.requests)
    assert R.run_rubric(pl)["hypothesis"]["status"] == "confirmed" and len(stub.requests) == n


def test_tabular_incumbent_gets_the_op_added_to_its_config(tmp_path, stub):
    run, _ = _run_dir(tmp_path, with_num=True, floor={"family": "gbdt", "n_estimators": 60, "name": "floor_gbdt"})
    pl = _planner(tmp_path, run, stub)
    rec = R.run_rubric(pl)
    assert [e["exp_id"] for e in rec["experiments"]] == ["r01"]
    cfg = json.loads((run / "exps" / "r01" / "config.json").read_text(encoding="utf-8"))
    assert cfg["family"] == "gbdt" and cfg["n_estimators"] == 60 and cfg["feature_ops"][-1]["op"] == "rubric"
    assert rec["hypothesis"]["status"] == "confirmed" and pl.incumbent == "r01"
    assert R.rubric_op_of(run, "r01")["attrs"] == 6 and R.rubric_op_of(run, "floor") is None


def test_cost_projection_stops_before_any_hold(tmp_path, stub):
    run, _ = _run_dir(tmp_path)
    pl = _planner(tmp_path, run, stub)
    rec = R.run_rubric(pl, cost_share=1e-9)
    assert rec["stop"].startswith("cost projection") and rec["hold"] is None
    assert "experiments" not in rec and pl.incumbent == "floor"
    assert not [r for r in _ledger_rows(tmp_path) if r.get("role") == "hold"]
    assert oracle.calls == R.PILOT // R.BATCH                    # the pilot only
    assert set(rec["projection"]) >= {"rest_cny", "test_hold_cny", "allowed_cny"}


def test_caller_cost_limit_stops_after_the_pilot(tmp_path, stub):
    """scripts/k9_check.py --max-cny: an absolute limit on pilot + projected rest, checked before the bulk."""
    run, _ = _run_dir(tmp_path)
    pl = _planner(tmp_path, run, stub)
    oracle.calls = 0
    rec = R.run_rubric(pl, cost_limit=1e-9)
    assert rec["stop"] == "cost projection above the caller's spend limit" and rec["hold"] is None
    assert oracle.calls == R.PILOT // R.BATCH and pl.incumbent == "floor"
    assert rec["projection"]["cost_limit_cny"] == "1E-9"


def test_failed_batch_leaves_its_items_unscored(tmp_path, stub):
    run, _ = _run_dir(tmp_path)
    stub.responder = lambda body: oracle(body, bad_batches=(2, 3))    # batch 2 and its repair both short
    pl = _planner(tmp_path, run, stub)
    rec = R.run_rubric(pl)
    assert rec["annotation"]["failed_batches"] == 1 and rec["annotation"]["scored"] == 600 - R.BATCH
    sc = pd.read_parquet(run / "rubric" / "scores.parquet")
    assert sc["a1"].isna().sum() == R.BATCH


def test_skips_without_text_or_llm_and_refuted_releases_the_hold(tmp_path, stub):
    run, _ = _run_dir(tmp_path)
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    pl = _planner(tmp_path, run, stub)
    pl.spec = TaskSpec(**{**spec.__dict__, "text_cols": []})
    assert R.RubricStage(pl).run()["skipped"] == "no text columns"
    (run / "rubric" / "rubric.json").unlink()
    pl.spec, pl.llm = spec, None
    assert R.RubricStage(pl).run()["skipped"] == "no LLM"
    (run / "rubric" / "rubric.json").unlink()

    # a useless rubric (constant scores): the stack is not confirmed and the hold goes back
    def constant(body):
        if body["messages"][0]["content"].startswith("You design"):
            return oracle(body)
        n = len(ITEM_RE.findall(body["messages"][1]["content"]))
        return 200, json.dumps({"scores": [[3] * 6] * n}), {"prompt_tokens": 900, "completion_tokens": 100}
    stub.responder = constant
    pl = _planner(tmp_path, run, stub)
    rec = R.run_rubric(pl)
    assert rec["hypothesis"] is None or rec["hypothesis"]["status"] != "confirmed"
    assert pl.incumbent == "floor" and rec["hold"]["released"]
    assert [h["status"] for h in _ledger_rows(tmp_path) if h.get("role") == "hold"] == ["pending", "released"]
    out = R.prepare_test(run, "floor", _client(tmp_path, stub))   # floor selected: nothing to score
    assert out == {"uses_rubric": False, "hold_released": False}


def test_outage_writes_no_record_so_the_stage_is_retried(tmp_path, stub):
    run, _ = _run_dir(tmp_path)
    stub.script = [(503, None, None)] * 4                        # every retry of the rubric call fails
    pl = _planner(tmp_path, run, stub)
    rec = R.run_rubric(pl)
    assert rec.get("transient") and not (run / "rubric" / "rubric.json").exists()
    rec = R.run_rubric(pl)                                       # after the outage
    assert rec["hypothesis"]["status"] == "confirmed"


def test_ledger_hold_survives_a_new_process_and_release_settles_it(tmp_path):
    p = tmp_path / "prices.yaml"
    p.write_text(PRICES_YAML, encoding="utf-8")
    caps = Caps(task=Decimal("2"), attempt=Decimal("2"))
    led = Ledger(tmp_path / "led", "a1", load_prices(p), caps)
    hid = led.hold(Decimal("1.5"), purpose="rubric_test_hold")
    assert led.spent() == (Decimal("1.5"), Decimal("1.5"))
    with pytest.raises(Exception):
        led.hold(Decimal("0.6"), purpose="x")                    # does not fit next to the first hold
    led2 = Ledger(tmp_path / "led", "a2", load_prices(p), caps)  # a restart: new attempt, same task ledger
    assert led2.spent()[0] == Decimal("1.5") and led2.spent()[1] == 0
    assert led2.release(hid) and not led2.release(hid)
    assert led2.spent() == (0, 0) and ledger_total(led.path) == 0
    rows = read_jsonl(led.path)
    assert [r["status"] for r in rows] == ["pending", "released"] and rows[1]["attempt"] == "a1"


def test_rubric_op_reads_its_table_then_the_predictors_test_scores(tmp_path):
    tr = pd.DataFrame({"text": ["good one", "bad one", "fine"], "x": [1.0, 2.0, 3.0]})
    keys = [rubric_key(t) for t in rubric_items(tr, ["text"])]
    R.write_scores(tmp_path / "s.parquet", {keys[0]: [5, 1], keys[1]: [1, 5]}, keys, 2)
    ops = FeatureOps([{"op": "rubric", "file": str(tmp_path / "s.parquet"), "cols": ["text"], "attrs": 2}], 2)
    T = ops.fit_transform(tr, np.array([1, 0, 1]))
    assert list(T.columns) == ["rubric#a1", "rubric#a2"] and T.iloc[0].tolist() == [5, 1]
    assert T.iloc[2].isna().all()                                 # unscored row
    te = pd.DataFrame({"text": ["new text"], "x": [0.0]})
    assert ops.transform(te).iloc[0].isna().all()                 # test row during the search: missing
    tk = [rubric_key(t) for t in rubric_items(te, ["text"])]
    R.write_scores(tmp_path / "t.parquet", {tk[0]: [2, 4]}, tk, 2)
    set_rubric_scores(tmp_path / "t.parquet")
    try:
        assert ops.transform(te).iloc[0].tolist() == [2, 4]       # the packaged predictor's test scores
    finally:
        set_rubric_scores(None)
    pair = pd.DataFrame({"a": ["x"], "b": [None]})
    assert rubric_items(pair, ["a", "b"]) == ["a: x\nb: "]


def test_cli_hybrid_runs_the_rubric_stage_and_packages_with_test_scores(tmp_path, monkeypatch, no_catboost):
    from superagent import cli
    from test_llm_ledger import MODELS
    rng = np.random.default_rng(5)
    task = tmp_path / "task"
    task.mkdir()

    def frame(m, target=True):
        df, y = _frame(rng, m)
        df["note"] = [t + " " + " ".join(rng.choice(NEUTRAL, 6)) for t in df.pop("text")]
        df.insert(0, "row_id", np.arange(m) + 1)
        if target:
            df["label"] = np.where(y == 1, "pos", "neg")
        return df
    frame(400).to_csv(task / "train.csv", index=False)
    frame(50, target=False).to_csv(task / "test.csv", index=False)
    (task / "README.md").write_text("Predict the target `label` from the note. Report accuracy.", encoding="utf-8")

    stub = Stub()
    oracle.calls = 0
    stop = (200, json.dumps({"action": "stop", "evidence": "enough"}), {"prompt_tokens": 100, "completion_tokens": 20})

    def respond(body):
        system = body["messages"][0]["content"]
        if system.startswith(("You design an annotation rubric", "You score text items")):
            return oracle(body)
        return stop
    stub.script = [(200, json.dumps({"metric": "accuracy", "target": "label", "column_names": None}),
                    {"prompt_tokens": 200, "completion_tokens": 20})]
    stub.responder = respond
    try:
        (tmp_path / "root").mkdir()
        (tmp_path / "root" / "prices.yaml").write_text(PRICES_YAML, encoding="utf-8")
        import superagent.menu as M
        monkeypatch.setattr(M, "ROOT", tmp_path / "root")
        cfg = cli.load_config()
        cfg["llm"]["models"] = dict(MODELS)
        cfg["rubric"] = {"enabled": True, "time_share": 0.5, "cost_share": 0.4}
        monkeypatch.setattr(cli, "load_config", lambda: cfg)
        monkeypatch.setenv("SA_LLM_BASE_URL", stub.url)
        monkeypatch.setenv("SA_LLM_API_KEY", "k")
        monkeypatch.setenv("SA_LEDGER_ROOT", str(tmp_path / "ledgers"))
        run = tmp_path / "run"
        assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--budget-min", "6"]) == 0
        assert cli.main(["verify", str(run)]) == 0
        st = json.loads((run / "state.json").read_text(encoding="utf-8"))
        res = st["stages"]["search"]["result"]
        assert res["rubric"]["error"] is None and res["rubric"]["hypothesis"]["status"] == "confirmed", res["rubric"]
        final = st["stages"]["select"]["result"]["final"]
        rows = read_jsonl(next((tmp_path / "ledgers").glob("t-*/llm_calls.jsonl")))
        assert [h["status"] for h in rows if h.get("role") == "hold"] == ["pending", "released"]
        purposes = [c["purpose"] for c in rows if c["status"] == "ok"]
        assert "rubric_pilot" in purposes and purposes.index("rubric_pilot") < purposes.index("planner")
        if R.rubric_op_of(run, final) is not None:
            assert "rubric_test" in purposes
            assert (run / "final" / "solution" / "model" / "rubric_scores.parquet").exists()
        else:
            assert "rubric_test" not in purposes
    finally:
        stub.close()
