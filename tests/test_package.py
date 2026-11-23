"""Packager: predictions.csv format, standalone predict.py byte-identical, run report."""
import json

import pandas as pd
import pytest

from superagent.executor import run_experiment
from superagent.package import PackageError, package
from superagent.task import TaskSpec
from test_executor import _run_dir


def test_package_standalone_identical(tmp_path):
    run, _ = _run_dir(tmp_path)
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    spec.classes = ["no", "yes"]                      # original labels must come back, not indices
    (run / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({"test_rows": 50}), encoding="utf-8")
    assert run_experiment(run, "floor", {"family": "gbdt", "encoding": "onehot"}, timeout_s=300)["status"] == "ok"

    info = package(run, "floor")
    assert info["standalone_identical"] and info["rows"] == 50
    final = run / "final"
    pred = pd.read_csv(final / "predictions.csv")
    assert list(pred.columns) == ["id", "y"] and pred["id"].tolist() == list(range(50))
    assert set(pred["y"]) <= {"no", "yes"}
    for f in ("solution/predict.py", "solution/meta.json", "solution/model/model.pkl",
              "solution/superagent/predict_core.py", "run_report.md"):
        assert (final / f).exists(), f
    assert "byte-identical: True" in (final / "run_report.md").read_text(encoding="utf-8")
    assert not (final / "predictions_standalone.csv").exists()
    assert not (final / "solution" / "superagent" / "llm.py").exists()   # no LLM client in the solution

    # a failed experiment cannot be packaged
    run_experiment(run, "bad", {"family": "gbdt", "encodng": "x"}, timeout_s=300)
    with pytest.raises(PackageError):
        package(run, "bad")


def test_standalone_predicts_from_a_native_npy_test_file(tmp_path):
    """Audit 2026-11-23: predict.py read only parquet/CSV. A task given as header-less .npy arrays must be
    predictable from its own raw test array (columns named from meta.json `array_columns`)."""
    import numpy as np
    from superagent.predict_core import predict_file
    run, _ = _run_dir(tmp_path)
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    spec.sources = {"array_columns": ["x", "c"]}
    (run / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({"test_rows": 50}), encoding="utf-8")
    assert run_experiment(run, "floor", {"family": "gbdt", "encoding": "onehot"}, timeout_s=300)["status"] == "ok"
    package(run, "floor")
    sol = run / "final" / "solution"
    assert json.loads((sol / "meta.json").read_text(encoding="utf-8"))["array_columns"] == ["x", "c"]
    test = pd.read_parquet(run / "sealed" / "test_X.parquet")
    raw = tmp_path / "X_test.npy"
    np.save(raw, test[["x", "c"]].to_numpy(dtype=object), allow_pickle=True)
    out = tmp_path / "pred_npy.csv"
    assert predict_file(sol, raw, out) == 50
    assert out.read_bytes() == (run / "final" / "predictions.csv").read_bytes()
