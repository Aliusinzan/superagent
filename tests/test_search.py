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


def test_cli_without_llm_config_falls_back_to_ladder(tmp_path, monkeypatch):
    monkeypatch.delenv("SA_LLM_API_KEY", raising=False)
    task, run = _task(tmp_path / "task", n_train=200, n_test=20), tmp_path / "run"
    assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--budget-min", "0.01"]) == 0
    st = _check_submission(run)
    res = st["stages"]["search"]["result"]
    assert res["llm"]["available"] is False and res["ladder"]["stop_reason"].startswith("80%")
    assert st["stages"]["package"]["result"]["exp_id"] == "floor"   # no time left: the floor ships
