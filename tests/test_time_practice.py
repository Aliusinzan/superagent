import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("time_practice", ROOT / "scripts" / "time_practice.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["time_practice"] = m
    spec.loader.exec_module(m)
    return m


def test_collect_reads_stages_experiments_and_selection(tmp_path):
    tp = _mod()
    run = tmp_path / "r"
    (run / "exps" / "floor").mkdir(parents=True)
    (run / "exps" / "l01").mkdir(parents=True)
    (run / "state.json").write_text(json.dumps({"stages": {
        "load": {"seconds": 1.5, "result": {"modality": "text", "metric": "f1_macro",
                                             "n_rows": {"train": 10, "val": 2, "test": 3}}},
        "folds": {"seconds": 0.2}}}), encoding="utf-8")
    (run / "exps" / "floor" / "result.json").write_text(json.dumps(
        {"exp_id": "floor", "status": "ok", "minutes": 1.25, "config": {"family": "linear"}, "cv": {"mean": 0.5}}),
        encoding="utf-8")
    (run / "exps" / "l01" / "result.json").write_text(json.dumps(
        {"exp_id": "l01", "status": "timeout", "minutes": 2.0, "config": {"family": "finetune_text"}}),
        encoding="utf-8")
    (run / "selection.json").write_text(json.dumps({"final": "floor"}), encoding="utf-8")
    c = tp.collect(run)
    assert c["n_rows"]["train"] == 10 and c["stage_seconds"] == {"load": 1.5, "folds": 0.2}
    assert [e["exp"] for e in c["experiments"]] == ["floor", "l01"] and c["exp_minutes_total"] == 3.25
    assert c["experiments"][1]["cv"] is None and c["final"] == "floor"
    md = tp._md({"runs": {"x_floor": {"set": "x", "strategy": "floor", "rc": 0, "verify_rc": 0, "wall_min": 4,
                                      **c}}})
    assert "| x | floor | 10/2/3 | 4 | 2 | 3.25 | floor | 0 | 0 |" in md


def test_collect_tolerates_missing_run(tmp_path):
    c = _mod().collect(tmp_path / "missing")
    assert c["experiments"] == [] and c["n_rows"] is None
