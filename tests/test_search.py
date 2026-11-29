"""S13 wiring (offline) + 3.6: search stage, default ladder, final selection, invalid key -> valid submission."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superagent import cli
from superagent import selection as SEL
from superagent.executor import run_experiment
from superagent.ladder import LadderProposer, default_ladder
from superagent.state import append_jsonl, read_jsonl
from test_llm_ledger import MODELS, PRICES_YAML, Stub
from test_planner import _run_dir

RNG = np.random.default_rng(5)


def _spec(cols, text=()):
    return SimpleNamespace(feature_cols=list(cols), text_cols=list(text))


# ----------------------------------------------------------------------------- ladder

def test_ladder_rungs_follow_the_route_only():
    tab = default_ladder(_spec(["p", "q"]), {"ordinal": [{"column": "p", "order": ["lo", "hi"]},
                                                        {"column": "gone", "order": [1, 2]}]},
                         {"family": "gbdt", "name": "floor_gbdt", "encoding": "onehot"})
    names = [r["name"] for r in tab]
    assert names[0] == "ladder_1_floor_ordinals" and tab[0]["encoding"] == "onehot"
    assert tab[0]["feature_ops"] == [{"op": "ordinal_map", "col": "p", "order": ["lo", "hi"]}]  # unknown col dropped
    assert {r.get("backend", "lightgbm") for r in tab if r["family"] == "gbdt"} == {"lightgbm", "xgboost", "catboost"}
    assert tab[-1]["family"] == "linear"
    # no ordinals detected -> no ordinal rung; column names never change the rungs
    a = default_ladder(_spec(["x"]), {}, {"family": "gbdt"})
    b = default_ladder(_spec(["coupon", "venue"]), {}, {"family": "gbdt"})
    assert a == b and not any("ordinal" in r["name"] for r in a)
    pair = default_ladder(_spec(["l", "r"], ["l", "r"]), {}, {"family": "pair_tfidf", "a": "l", "b": "r"})
    assert {r["family"] for r in pair} == {"pairwise"} and all(r["a"] == "l" and r["b"] == "r" for r in pair)
    assert {r["family"] for r in default_ladder(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"})} == \
        {"tfidf_linear", "embed_linear", "finetune_text"}
    assert pair[-1]["base"]["family"] == "finetune_text" and pair[-1]["mode"] == "difference"   # slowest last
    img = default_ladder(_spec(["img"]), {}, {"family": "embed_image"})
    assert [r["family"] for r in img][-1] == "finetune_image"
    assert [r["family"] for r in default_ladder(_spec(["img"]), {}, {"family": "image_cnn"})] == ["image_cnn"]


def test_ladder_uses_only_cached_encoders(monkeypatch):
    """s78j: a machine with only the floor's weights (the rented 4090) got every image rung refused not_built and
    ran no ladder experiment. Rungs now come from the cached encoders, falling back to the floor's own encoder."""
    import superagent.encoders as E
    floor = {"family": "embed_image", "model": "facebook/dinov2-small", "name": "floor_embed_image"}
    monkeypatch.setattr(E, "available", lambda m: m == "facebook/dinov2-small")
    img = default_ladder(_spec(["img"]), {}, floor)
    assert [(r["family"], r["model"]) for r in img] == [("embed_image", "facebook/dinov2-small"),
                                                        ("finetune_image", "facebook/dinov2-small")]
    assert img[0]["size"] == 336 and img[0]["size"] % 14 == 0
    monkeypatch.setattr(E, "available", lambda m: m in ("facebook/dinov2-small", "openai/clip-vit-base-patch16"))
    img = default_ladder(_spec(["img"]), {}, floor)
    assert [r["model"] for r in img] == ["openai/clip-vit-base-patch16", "facebook/dinov2-small"]
    monkeypatch.setattr(E, "available", lambda m: True)
    assert [r["model"] for r in default_ladder(_spec(["img"]), {}, floor)] == [
        "facebook/dinov2-base", "openai/clip-vit-base-patch16", "timm/convnext_tiny.fb_in22k_ft_in1k",
        "timm/convnext_tiny.fb_in22k_ft_in1k"]
    # text: the smallest cached frozen-usable text encoder replaces a missing bge-small; none cached -> unchanged
    monkeypatch.setattr(E, "available", lambda m: m in ("intfloat/e5-large-v2", "microsoft/deberta-v3-base"))
    txt = default_ladder(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"})
    assert {r["model"] for r in txt if "model" in r} == {"intfloat/e5-large-v2"}
    monkeypatch.setattr(E, "available", lambda m: False)
    txt = default_ladder(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"})
    assert {r["model"] for r in txt if "model" in r} == {"BAAI/bge-small-en-v1.5"}


def test_heavy_rungs_by_route_and_admission():
    """s79c: pair-text route -> DeBERTa-v3-large difference + cross, lengths from the profile's token p95; e5-large
    difference only when no DeBERTa rung is admitted; other routes none. Column names never matter."""
    from superagent.ladder import HEAVY_PAIR_ENCODER, HEAVY_PAIR_FALLBACK, heavy_rungs
    prof = {"text_truncation": {"tokens_p95_per_column": 26, "tokens_p95": 49}}
    pair = {"family": "pair_tfidf", "a": "l", "b": "r"}
    allow = lambda raw: True  # noqa: E731
    h = heavy_rungs(_spec(["l", "r"], ["l", "r"]), {}, pair, prof, admit_fn=allow)
    assert [(r["mode"], r["base"]["model"], r["base"]["max_len"]) for r in h] == [
        ("difference", HEAVY_PAIR_ENCODER, 64), ("cross", HEAVY_PAIR_ENCODER, 128)]
    assert all(r["a"] == "l" and r["b"] == "r" and r["name"].startswith("heavy_") for r in h)
    renamed = heavy_rungs(_spec(["x", "y"], ["x", "y"]), {}, {**pair, "a": "x", "b": "y"}, prof, admit_fn=allow)
    assert [r["name"] for r in renamed] == [r["name"] for r in h]
    no_deb = heavy_rungs(_spec(["l", "r"]), {}, pair, prof,
                         admit_fn=lambda raw: raw["base"]["model"] != HEAVY_PAIR_ENCODER)
    assert [(r["mode"], r["base"]["model"]) for r in no_deb] == [("difference", HEAVY_PAIR_FALLBACK)]
    only_diff = heavy_rungs(_spec(["l", "r"]), {}, pair, prof, admit_fn=lambda raw: raw["mode"] == "difference")
    assert [r["mode"] for r in only_diff] == ["difference"]
    assert heavy_rungs(_spec(["l", "r"]), {}, pair, prof, admit_fn=lambda raw: False) == []
    long = heavy_rungs(_spec(["l", "r"]), {}, pair, {"text_truncation": {"tokens_p95_per_column": 400,
                                                                         "tokens_p95": 800}}, admit_fn=allow)
    assert [r["base"]["max_len"] for r in long] == [256, 512]
    img = heavy_rungs(_spec(["img"]), {}, {"family": "embed_image"}, prof, admit_fn=allow)
    assert [(r["family"], r["model"], r["lr"]) for r in img] == [
        ("finetune_image", "facebook/dinov2-base", 2e-5), ("finetune_image", "facebook/dinov2-large", 1e-5)]
    small_gpu = heavy_rungs(_spec(["img"]), {}, {"family": "embed_image"}, prof,
                            admit_fn=lambda raw: raw["model"] != "facebook/dinov2-large")
    assert [r["model"] for r in small_gpu] == ["facebook/dinov2-base"]
    assert heavy_rungs(_spec(["l", "r"]), {}, {"family": "image_cnn"}, prof, admit_fn=allow) == []


def test_heavy_rungs_single_text_and_tables():
    """s81: single text -> one DeBERTa-v3-large fine-tune (e5-large if not admitted), length from the token p95;
    tables get no heavy rungs (slow trees dropped). Column names never matter."""
    from superagent.ladder import HEAVY_TEXT_ENCODER, HEAVY_TEXT_FALLBACK, _model_ok, heavy_rungs
    allow = lambda raw: True  # noqa: E731
    prof = {"text_truncation": {"tokens_p95": 90}}
    t = heavy_rungs(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"}, prof, admit_fn=allow)
    assert [(r["family"], r["model"], r["max_len"]) for r in t] == [("finetune_text", HEAVY_TEXT_ENCODER, 256)]
    assert heavy_rungs(_spec(["body"], ["body"]), {}, {"family": "tfidf_linear"}, prof, admit_fn=allow) == t
    fb = heavy_rungs(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"}, prof,
                     admit_fn=lambda raw: raw["model"] != HEAVY_TEXT_ENCODER)
    assert [r["model"] for r in fb] == [HEAVY_TEXT_FALLBACK]
    assert heavy_rungs(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"}, {}, admit_fn=allow)[0]["max_len"] == 256
    assert heavy_rungs(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"}, prof, admit_fn=lambda r: False) == []
    for fam in ("gbdt", "mixed_gbdt"):
        assert heavy_rungs(_spec(["p", "q"]), {}, {"family": fam}, {}, admit_fn=allow) == []
    assert _model_ok({"family": "gbdt"}) is True                                   # trees need no weights


def test_heavy_probe_is_the_routes_frozen_ladder_rung():
    """s81 evidence gate: the probe is the route's cheap frozen-encoder ladder rung (same name: the ladder skips it)."""
    from superagent.ladder import heavy_probe
    pair = {"family": "pair_tfidf", "a": "l", "b": "r"}
    pr = heavy_probe(_spec(["l", "r"], ["l", "r"]), {}, pair)
    assert pr["family"] == "pairwise" and pr["mode"] == "difference" and pr["base"]["family"] == "embed_linear"
    assert pr in default_ladder(_spec(["l", "r"], ["l", "r"]), {}, pair)
    assert heavy_probe(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"})["family"] == "embed_linear"
    assert heavy_probe(_spec(["img"]), {}, {"family": "embed_image"})["family"] == "embed_image"
    assert heavy_probe(_spec(["p"]), {}, {"family": "gbdt"}) is None


def test_heavy_probe_finetune_is_the_routes_small_finetune_rung():
    """s81b: the second probe is the route's small fine-tune ladder rung (same name: the ladder skips it later)."""
    from superagent.ladder import heavy_probe_finetune
    pair = {"family": "pair_tfidf", "a": "l", "b": "r"}
    pr = heavy_probe_finetune(_spec(["l", "r"], ["l", "r"]), {}, pair)
    assert pr["family"] == "pairwise" and pr["mode"] == "difference" and pr["base"]["family"] == "finetune_text"
    assert pr in default_ladder(_spec(["l", "r"], ["l", "r"]), {}, pair)
    t = heavy_probe_finetune(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"})
    assert t["family"] == "finetune_text" and t in default_ladder(_spec(["t"], ["t"]), {}, {"family": "tfidf_linear"})
    assert heavy_probe_finetune(_spec(["img"]), {}, {"family": "embed_image"})["family"] == "finetune_image"
    assert heavy_probe_finetune(_spec(["p"]), {}, {"family": "gbdt"}) is None


def test_heavy_stage_escalates_on_the_finetune_probe_when_the_frozen_one_fails(tmp_path, monkeypatch):
    """p03 (s81): frozen probe below the floor, small fine-tune far above it. The fine-tune probe runs second and
    its pass escalates; gate.json lists both probes. A pass on the frozen probe never runs the second one."""
    import superagent.ladder as L
    ran = []

    class FakeHeavy:
        llm = SimpleNamespace(rungs=[{"name": "heavy_1_x"}])
        incumbent = "floor"

        def run(self):
            ran.append(self.incumbent)
            return {"rounds": 1, "stop_reason": "done", "incumbent": self.incumbent, "minutes_used": 0.1,
                    "hypotheses": []}

    trees = {"family": "gbdt", "n_estimators": 150, "num_leaves": 8}
    monkeypatch.setattr(L, "heavy_planner", lambda *a, **k: FakeHeavy())
    # frozen fails (duplicate of the floor: refused, no result), fine-tune passes
    run = _run_dir(tmp_path / "second", n=400)
    monkeypatch.setattr(L, "heavy_probe", lambda *a, **k: {"family": "linear", "name": "probe_dup_of_floor"})
    monkeypatch.setattr(L, "heavy_probe_finetune", lambda *a, **k: {**trees, "name": "probe_ft_trees"})
    out = L.heavy_stage(run, {"family": "linear"}, incumbent="floor", t_budget_min=60, t_start=None,
                        timeout_s=300, log=lambda m: None)
    gate = json.loads((run / "planner_heavy" / "gate.json").read_text(encoding="utf-8"))
    assert gate["escalate"] and [p["kind"] for p in gate["probes"]] == ["frozen", "finetune"]
    assert not gate["probes"][0]["escalate"] and gate["probes"][1]["escalate"]
    assert out["heavy"] is not None and len(ran) == 1
    assert any(h["id"].startswith("hf") for h in read_jsonl(run / "hypotheses.jsonl"))
    # frozen passes -> the fine-tune probe is never run
    run2 = _run_dir(tmp_path / "first", n=400)
    monkeypatch.setattr(L, "heavy_probe", lambda *a, **k: {**trees, "name": "probe_trees"})
    monkeypatch.setattr(L, "heavy_probe_finetune", lambda *a, **k: {"family": "linear", "C": 0.5,
                                                                   "name": "probe_ft_unused"})
    out2 = L.heavy_stage(run2, {"family": "linear"}, incumbent="floor", t_budget_min=60, t_start=None,
                         timeout_s=300, log=lambda m: None)
    assert out2["gate"]["escalate"] and [p["kind"] for p in out2["gate"]["probes"]] == ["frozen"]
    assert L._exp_by_name(run2, "probe_ft_unused") is None
    # both fail -> skipped, both listed
    run3 = _run_dir(tmp_path / "none", n=400)
    monkeypatch.setattr(L, "heavy_probe", lambda *a, **k: {"family": "linear", "name": "probe_dup_a"})
    monkeypatch.setattr(L, "heavy_probe_finetune", lambda *a, **k: {"family": "linear", "name": "probe_dup_b"})
    out3 = L.heavy_stage(run3, {"family": "linear"}, incumbent="floor", t_budget_min=60, t_start=None,
                         timeout_s=300, log=lambda m: None)
    assert not out3["gate"]["escalate"] and out3["heavy"] is None and len(out3["gate"]["probes"]) == 2
    assert len(ran) == 2


def _cv(run, exp, folds):
    d = run / "exps" / exp
    d.mkdir(parents=True, exist_ok=True)
    (d / "cv.json").write_text(json.dumps({"fold_scores": folds, "mean": float(np.mean(folds)), "se": 0.01,
                                           "metric": "accuracy"}), encoding="utf-8")


def test_escalation_gate_paired_folds(tmp_path):
    from superagent.ladder import escalation_gate
    run = tmp_path
    _cv(run, "floor", [0.68, 0.67, 0.69, 0.68, 0.68])
    _cv(run, "clear", [0.70, 0.70, 0.71, 0.70, 0.71])        # +2.4 points on every fold
    _cv(run, "noise", [0.69, 0.66, 0.70, 0.67, 0.68])        # +0 on average
    _cv(run, "worse", [0.60, 0.61, 0.60, 0.62, 0.61])
    g = escalation_gate(run, "clear")
    assert g["escalate"] and g["basis"] == "paired folds" and g["gain"] > 0.02 and "escalate" in g["reason"]
    assert not escalation_gate(run, "noise")["escalate"]
    assert not escalation_gate(run, "worse")["escalate"]
    assert escalation_gate(run, "worse", sign=-1.0)["escalate"]   # lower-is-better metric
    assert not escalation_gate(run, None)["escalate"] and not escalation_gate(run, "missing")["escalate"]


def test_heavy_stage_runs_heavy_only_when_the_probe_passes(tmp_path, monkeypatch):
    """The large rungs run after a passing probe and are skipped (reason logged, gate.json written) otherwise."""
    import superagent.ladder as L
    ran = []

    class FakeHeavy:
        llm = SimpleNamespace(rungs=[{"name": "heavy_1_x"}])
        incumbent = "floor"

        def run(self):
            ran.append(self.incumbent)
            return {"rounds": 1, "stop_reason": "done", "incumbent": self.incumbent, "minutes_used": 0.1,
                    "hypotheses": []}

    monkeypatch.setattr(L, "heavy_planner", lambda *a, **k: FakeHeavy())
    for probe, expect in (({"family": "gbdt", "n_estimators": 150, "num_leaves": 8, "name": "probe_trees"}, True),
                          ({"family": "linear", "name": "probe_dup_of_floor"}, False)):
        run = _run_dir(tmp_path / probe["name"], n=400)       # interaction task: trees beat the linear floor
        monkeypatch.setattr(L, "heavy_probe", lambda *a, _p=probe, **k: dict(_p))
        out = L.heavy_stage(run, {"family": "linear"}, incumbent="floor", t_budget_min=60, t_start=None,
                            timeout_s=300, log=lambda m: None)
        gate = json.loads((run / "planner_heavy" / "gate.json").read_text(encoding="utf-8"))
        assert gate["escalate"] is expect and out["gate"] == gate
        assert (out["heavy"] is not None) is expect
        assert any(h["id"].startswith("hg") for h in read_jsonl(run / "hypotheses.jsonl")) is expect  # dup: refused
        # resume: the probe is found by name and not re-run
        n_exps = len(list((run / "exps").glob("*")))
        L.heavy_stage(run, {"family": "linear"}, incumbent="floor", t_budget_min=60, t_start=None, timeout_s=300,
                      log=lambda m: None)
        assert len(list((run / "exps").glob("*"))) == n_exps
    assert len(ran) == 2                    # escalated case only, once per call (the fake has no resume state)


def test_heavy_planner_none_off_route_and_stack_name(tmp_path):
    from superagent.ladder import HEAVY_STACK, heavy_planner
    run = _run_dir(tmp_path, n=400)
    for fam in ("gbdt", "image_cnn"):
        assert heavy_planner(run, {"family": fam}, incumbent="floor", t_budget_min=60, t_start=0,
                             timeout_s=60) is None
    run_experiment(run, "x01", {"family": "linear", "name": "heavy_1_a"}, timeout_s=300)
    p = LadderProposer(run, [{"family": "linear", "name": "heavy_1_a"}], 1.0, subdir="planner_heavy",
                       stack_name=HEAVY_STACK)
    assert p.chat("pro", []).parsed.config["name"] == HEAVY_STACK
    assert "ladder_stack" not in p.used     # the ladder's own stack rung stays available afterwards


def test_ladder_proposer_skips_used_rungs_then_stacks_then_stops(tmp_path):
    run = _run_dir(tmp_path, n=400)
    rungs = [{"family": "gbdt", "n_estimators": 50, "name": "ladder_1_a"}, {"family": "linear", "name": "ladder_2_b"}]
    run_experiment(run, "l01", rungs[0], timeout_s=300)
    p = LadderProposer(run, rungs, metric_sign=1.0)
    assert p.chat("pro", []).parsed.config["name"] == "ladder_2_b"   # ladder_1_a already ran (resume)
    stack = p.chat("pro", []).parsed.config
    assert stack["family"] == "stack" and set(stack["members"]) == {"floor", "l01"}
    assert p.chat("pro", []).parsed.action == "stop"


# ----------------------------------------------------------------------------- selection

def _confirm(run, exp_id, hid):
    append_jsonl(run / "hypotheses.jsonl", {"id": hid, "status": "open", "exp_id": exp_id})
    append_jsonl(run / "hypotheses.jsonl", {"id": hid, "status": "confirmed", "exp_id": exp_id})


def test_selection_picks_confirmed_and_runs_the_holdout_guard(tmp_path):
    run = _run_dir(tmp_path)                       # linear floor on an interaction task (near chance)
    assert run_experiment(run, "p01", {"family": "gbdt", "n_estimators": 150, "num_leaves": 8},
                          timeout_s=300)["status"] == "ok"
    assert run_experiment(run, "p02", {"family": "gbdt", "n_estimators": 20, "num_leaves": 4},
                          timeout_s=300)["status"] == "ok"   # never confirmed -> never a candidate
    _confirm(run, "p01", "h01")
    sel = SEL.final_selection(run)
    assert [c["name"] for c in sel["candidates"]] == ["floor", "p01"]
    assert sel["pick"] == "p01" and sel["final"] == "p01"
    ho = sel["holdout"]
    assert ho["fallback"] is False and ho["holdout"] > ho["floor_holdout"]
    assert json.loads((run / "selection.json").read_text(encoding="utf-8"))["final"] == "p01"


def test_selection_keeps_pick_when_guard_cannot_run_and_scores_stacks(tmp_path, monkeypatch):
    run = _run_dir(tmp_path, n=500)
    run_experiment(run, "p01", {"family": "gbdt", "n_estimators": 150, "num_leaves": 8}, timeout_s=300)
    assert run_experiment(run, "p02", {"family": "stack", "members": ["floor", "p01"]})["status"] == "ok"
    # the stack holdout path: member refits + the stored meta-learner
    import superagent.folds as F
    from superagent.metrics import get_metric
    from superagent.task import TaskSpec
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    train = pd.read_parquet(run / "data" / "train.parquet")
    c = {"name": "p02", "cv_mean": 0.0, "cv_se": 0.0, "decision": None}
    h = SEL.holdout_score(run, c, spec, train, F.load(run), get_metric("accuracy"))
    assert 0.5 < h["holdout"] <= 1.0
    # a stack its own gate rejected is not a candidate
    cvp = run / "exps" / "p02" / "cv.json"
    cv = json.loads(cvp.read_text(encoding="utf-8"))
    cvp.write_text(json.dumps({**cv, "keep": False}), encoding="utf-8")
    _confirm(run, "p01", "h01")
    _confirm(run, "p02", "h02")
    assert [x["name"] for x in SEL.candidates(run)] == ["floor", "p01"]
    # broken guard: the gate-confirmed pick is kept, the error recorded
    monkeypatch.setattr(SEL, "_holdout_proba", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    sel = SEL.final_selection(run)
    assert sel["final"] == "p01" and "boom" in sel["holdout"]["error"]


# ----------------------------------------------------------------------------- CLI end to end

def _task(root, n_train=400, n_test=50):
    root.mkdir()

    def frame(n, target=True):
        x1, x2 = RNG.normal(size=n), RNG.normal(size=n)
        df = pd.DataFrame({"row_id": np.arange(n) + 1, "x1": x1, "x2": x2,
                           "lvl": RNG.choice(["low", "mid", "high"], n)})
        if target:
            df["label"] = np.where(x1 + 0.5 * x2 + RNG.normal(scale=0.7, size=n) > 0, "pos", "neg")
        return df
    frame(n_train).to_csv(root / "train.csv", index=False)
    frame(n_test, target=False).to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text("Predict the target `label`. Report accuracy.", encoding="utf-8")
    return root


@pytest.fixture
def no_catboost(monkeypatch):
    """CatBoost rungs cost ~2 min even on 400 rows (per-tree overhead); the CLI tests leave them out."""
    import superagent.ladder as L
    orig = L.default_ladder
    monkeypatch.setattr(L, "default_ladder", lambda *a, **k: [r for r in orig(*a, **k)
                                                             if r.get("backend") != "catboost"])


def _check_submission(run):
    st = json.loads((run / "state.json").read_text(encoding="utf-8"))
    assert [k for k in st["stages"]][-3:] == ["search", "select", "package"]
    assert all(s["status"] == "done" for s in st["stages"].values())
    assert st["stages"]["package"]["result"]["exp_id"] == st["stages"]["select"]["result"]["final"]
    assert cli.main(["verify", str(run)]) == 0
    assert "## Final selection" in (run / "final" / "run_report.md").read_text(encoding="utf-8")
    return st


def test_cli_ladder_runs_gates_and_selects(tmp_path, capsys, no_catboost):
    task, run = _task(tmp_path / "task"), tmp_path / "run"
    assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "ladder"]) == 0
    st = _check_submission(run)
    lad = st["stages"]["search"]["result"]["ladder"]
    assert lad["rounds"] >= 4 and lad["confirmed"] + lad["refuted"] + lad["inconclusive"] >= 3
    hyps = [h for h in read_jsonl(run / "hypotheses.jsonl") if h["status"] != "open"]
    assert hyps and all(h["id"].startswith("hl") and h["exp_id"].startswith("l") for h in hyps)
    assert any(json.loads((run / "exps" / e / "config.json").read_text(encoding="utf-8")).get("name") ==
               "ladder_stack" for e in [h["exp_id"] for h in hyps])
    # a re-run resumes: nothing is re-done
    capsys.readouterr()
    assert cli.main(["run", str(task), "--out", str(run)]) == 0
    assert capsys.readouterr().out.count("done earlier, skipped") == 10


def test_cli_hybrid_with_invalid_key_still_writes_a_valid_submission(tmp_path, monkeypatch, no_catboost):
    """3.6 acceptance: the API rejects the key -> the planner ends cleanly, the ladder runs, a valid file."""
    stub = Stub()
    stub.default = (401, None, None)
    try:
        (tmp_path / "root").mkdir()
        (tmp_path / "root" / "prices.yaml").write_text(PRICES_YAML, encoding="utf-8")
        import superagent.menu as M
        monkeypatch.setattr(M, "ROOT", tmp_path / "root")
        cfg = cli.load_config()
        cfg["llm"]["models"] = dict(MODELS)
        monkeypatch.setattr(cli, "load_config", lambda: cfg)
        monkeypatch.setenv("SA_LLM_BASE_URL", stub.url)
        monkeypatch.setenv("SA_LLM_API_KEY", "revoked")
        monkeypatch.setenv("SA_LEDGER_ROOT", str(tmp_path / "ledgers"))
        task, run = _task(tmp_path / "task", n_train=300), tmp_path / "run"
        assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5"]) == 0
        st = _check_submission(run)
        res = st["stages"]["search"]["result"]
        assert res["strategy"] == "hybrid+" and res["llm"]["available"] is True
        assert "AuthenticationError" in res["planner"]["llm_error"] and res["planner"]["rounds"] == 0
        assert res["planner"]["stop_reason"] == "LLM refused the parse-check call"   # the first call (2.3)
        assert res["ladder"]["rounds"] >= 3
        assert len(stub.requests) == 1                      # 401 is not retried
        led = read_jsonl(next((tmp_path / "ledgers").glob("t-*/llm_calls.jsonl")))
        assert [r["status"] for r in led if r["status"] != "pending"] == ["failed"]
    finally:
        stub.close()


def test_cli_hybrid_stops_waiting_when_the_llm_stays_down_and_the_ladder_is_done(tmp_path, monkeypatch, no_catboost):
    """s80: a lasting outage (every call 503) once the ladder has nothing left: the search gives up after the
    idle cap instead of retrying every few minutes until 80% of a 240-min budget, and still ships a valid file."""
    import superagent.llm as LLM
    stub = Stub()
    stub.default = (503, None, None)
    try:
        (tmp_path / "root").mkdir()
        (tmp_path / "root" / "prices.yaml").write_text(PRICES_YAML, encoding="utf-8")
        import superagent.menu as M
        monkeypatch.setattr(M, "ROOT", tmp_path / "root")
        cfg = cli.load_config()
        cfg["llm"]["models"] = dict(MODELS)
        cfg["llm"].update(outage_retry_min=0.02, max_idle_outage_min=0.05, max_idle_outage_share=0.0)
        monkeypatch.setattr(cli, "load_config", lambda: cfg)
        monkeypatch.setattr(LLM.time, "sleep", lambda s: None)     # no retry backoff inside one call
        monkeypatch.setenv("SA_LLM_BASE_URL", stub.url)
        monkeypatch.setenv("SA_LLM_API_KEY", "ok")
        monkeypatch.setenv("SA_LEDGER_ROOT", str(tmp_path / "ledgers"))
        task, run = _task(tmp_path / "task", n_train=300), tmp_path / "run"
        t0 = __import__("time").time()
        assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5"]) == 0
        assert __import__("time").time() - t0 < 600                 # not the old 192-min wait
        st = _check_submission(run)
        res = st["stages"]["search"]["result"]
        assert res["llm"]["available"] is True and res["llm"]["outages"] >= 2
        assert res["llm"]["gave_up"].startswith("LLM unreachable for") and "ladder exhausted" in res["llm"]["gave_up"]
        assert res["ladder"]["rounds"] >= 3
    finally:
        stub.close()


def test_cli_without_llm_config_falls_back_to_ladder(tmp_path, monkeypatch):
    monkeypatch.delenv("SA_LLM_API_KEY", raising=False)
    task, run = _task(tmp_path / "task", n_train=200, n_test=20), tmp_path / "run"
    assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--budget-min", "0.01"]) == 0
    st = _check_submission(run)
    res = st["stages"]["search"]["result"]
    assert res["llm"]["available"] is False and res["ladder"]["stop_reason"].startswith("80%")
    assert st["stages"]["package"]["result"]["exp_id"] == "floor"   # no time left: the floor ships
