"""S20 (offline part): ablation arm 0 (naive floor), the ablation runner's no-LLM environment, make_report."""
import importlib.util
import json
from pathlib import Path

import pytest

from superagent import cli
from superagent.evaluate import route_floor, route_floor_naive
from superagent.task import TaskSpec
from test_search import _check_submission, _task

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _spec(modality, text_cols=(), image_col=None, feats=("a", "b")):
    return TaskSpec(task_dir="synthetic", modality=modality, target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=list(feats), text_cols=list(text_cols), image_col=image_col, id_col=None,
                    has_val=False, n_rows={"train": 100})


def test_naive_router_uses_modality_only():
    # a pair-of-texts task: the structure router picks the pairwise family, the naive one the plain text floor
    s = _spec("text", text_cols=("a", "b"))
    structure = {"parallel": [{"a": "a", "b": "b", "kind": "text"}], "antisymmetry": {"antisymmetric": True}}
    assert route_floor(s, structure)["family"] == "pair_tfidf"
    assert route_floor_naive(s)["family"] == "tfidf_linear"
    tab = route_floor_naive(_spec("tabular"))
    assert tab == {"family": "gbdt", "name": "floor_naive_gbdt", "encoding": "onehot"}  # library defaults
    assert route_floor_naive(_spec("mixed", text_cols=("a",)))["family"] == "mixed_gbdt"
    assert route_floor_naive(_spec("image", image_col="img", feats=("img",)))["family"] in ("embed_image", "image_cnn")


def test_cli_naive_strategy_runs_stratified_folds_and_no_search(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("SA_LLM_API_KEY", raising=False)
    import superagent.folds as F
    seen = []
    orig = F.make_folds
    monkeypatch.setattr(F, "make_folds", lambda y, structure, *a, **k: seen.append(structure) or orig(y, structure, *a, **k))
    task, run = _task(tmp_path / "task", n_train=300), tmp_path / "run"
    assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "naive"]) == 0
    st = _check_submission(run)
    assert seen == [{}]                                                 # folds ignore detected structure
    assert st["stages"]["floor"]["result"]["family"] == "gbdt"
    assert json.loads((run / "exps" / "floor" / "config.json").read_text(encoding="utf-8"))["name"] == "floor_naive_gbdt"
    res = st["stages"]["search"]["result"]
    assert res["strategy"] == "naive" and res["planner"] is None and res["ladder"] is None
    assert st["stages"]["select"]["result"]["final"] == "floor"
    assert not (tmp_path / "ledgers").exists()
    capsys.readouterr()
    assert cli.main(["run", str(task), "--out", str(run)]) == 0         # resumes, keeps the strategy
    assert capsys.readouterr().out.count("done earlier, skipped") == 10


def test_ablation_env_switches_the_llm_off(monkeypatch):
    abl = _load("ablation")
    monkeypatch.setenv("SA_LLM_BASE_URL", "http://x")
    monkeypatch.setenv("SA_LLM_API_KEY", "k")
    env = abl.no_llm_env()
    assert env["SA_LLM_BASE_URL"] == "" and env["SA_LLM_API_KEY"] == "" and env["SA_LLM_API_KEY_FILE"] == ""
    from superagent import llm
    with monkeypatch.context() as m:
        for k in ("SA_LLM_API_KEY", "SA_LLM_API_KEY_FILE"):
            m.setenv(k, env[k])
        assert llm.api_key() is None                                    # neither env nor key file gives a key
    assert set(abl.ARMS) == {"naive", "floor", "ladder", "random", "portfolio", "whitelist"}


def test_make_report_builds_the_table_from_run_folders(tmp_path, monkeypatch):
    monkeypatch.delenv("SA_LLM_API_KEY", raising=False)
    task = _task(tmp_path / "task", n_train=300)
    root = tmp_path / "abl"
    for arm, strat in (("naive", "naive"), ("floor", "floor")):
        run = root / "task" / arm
        assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", strat]) == 0
        (run / "verify.txt").write_text("verify ok\n", encoding="utf-8")
    rep = _load("make_report")
    assert rep.main([str(root)]) == 0
    rows = json.loads((root / "ablation.json").read_text(encoding="utf-8"))
    assert {r["arm"] for r in rows} == {"naive", "floor"}
    for r in rows:
        assert r["complete"] and r["verify"] == "ok" and r["final"] == "floor" and r["cv"] is not None
        assert r["folds"] == "stratified" and len(r["pred_hash"]) == 16
    md = (root / "ablation.md").read_text(encoding="utf-8")
    assert "| task | 0 naive | naive |" in md and "| task | 1 floor | floor |" in md
    assert "+0.00" in md                                                # arm 1 against itself


def test_make_report_prints_utf8_table_on_cp1252_console(tmp_path, monkeypatch):
    # The s31 report step exited 1 on gpu2: stdout was cp1252 and the table's
    # U+0394 / U+00B1 could not be encoded, though the files were written fine.
    import io
    import sys

    run = tmp_path / "abl" / "task" / "floor"
    (run / "exps" / "floor").mkdir(parents=True)
    (run / "final").mkdir()
    (run / "state.json").write_text(json.dumps({
        "strategy": "floor", "budget_min": 90.0,
        "stages": {
            "floor": {"status": "done", "seconds": 10,
                      "result": {"metric": "accuracy", "family": "gbdt", "cv": 0.7, "val": 0.71}},
            "search": {"status": "done", "seconds": 0, "result": {"strategy": "floor"}},
            "select": {"status": "done", "seconds": 0, "result": {"final": "floor"}},
            "package": {"status": "done", "seconds": 0, "result": {}},
            "folds": {"status": "done", "seconds": 0, "result": {"scheme": "stratified"}},
        },
    }), encoding="utf-8")
    (run / "exps" / "floor" / "cv.json").write_text(
        json.dumps({"mean": 0.7, "se": 0.01, "val_score": 0.71}), encoding="utf-8")
    (run / "exps" / "floor" / "config.json").write_text(
        json.dumps({"family": "gbdt"}), encoding="utf-8")
    (run / "final" / "hashes.json").write_text(
        json.dumps({"predictions.csv": "abcdef0123456789"}), encoding="utf-8")
    (run / "verify.txt").write_text("verify ok\n", encoding="utf-8")

    buf = io.BytesIO()
    cp1252 = io.TextIOWrapper(buf, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", cp1252)
    rep = _load("make_report")
    assert rep.main([str(run.parent.parent)]) == 0          # used to raise UnicodeEncodeError
    cp1252.flush()
    assert "Δ".encode("utf-8") in buf.getvalue()            # table emitted as UTF-8 bytes
