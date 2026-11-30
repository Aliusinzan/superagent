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


def _packaged(tmp_path):
    run, _ = _run_dir(tmp_path)
    (run / "manifest.json").write_text(json.dumps({"test_rows": 50}), encoding="utf-8")
    assert run_experiment(run, "floor", {"family": "gbdt", "encoding": "onehot"}, timeout_s=300)["status"] == "ok"
    return run


def test_standalone_check_retries_after_freeing_the_gpu(tmp_path, monkeypatch):
    """s83 headlines: the first standalone predict.py failed (run process still held the GPU) and the floor
    shipped. Now a failed first attempt is retried after _free_gpu, and the error is kept."""
    import superagent.package as pk
    run = _packaged(tmp_path)
    real, calls, freed = pk._run_predict, [], []
    monkeypatch.setattr(pk, "_free_gpu", lambda: freed.append(1))

    def flaky(sol, test_path, out, timeout_s, env):
        calls.append(env)
        if len(calls) == 1:
            import subprocess
            return subprocess.CompletedProcess([], 1, "", "Traceback ...\ntorch.OutOfMemoryError: CUDA out of memory")
        return real(sol, test_path, out, timeout_s, env)
    monkeypatch.setattr(pk, "_run_predict", flaky)
    info = package(run, "floor")
    assert info["standalone_identical"] and info["standalone_attempt"] == "gpu_retry" and freed
    assert "CUDA out of memory" in info["standalone_errors"][0] and calls == [None, None]


def test_standalone_check_falls_back_to_cpu_and_reports_the_end_of_the_error(tmp_path, monkeypatch):
    import subprocess
    import superagent.package as pk
    run = _packaged(tmp_path)
    real = pk._run_predict
    monkeypatch.setattr(pk, "_free_gpu", lambda: None)

    def gpu_broken(sol, test_path, out, timeout_s, env):
        if env is None:
            return subprocess.CompletedProcess([], 1, "", "x" * 5000 + "\nRuntimeError: CUDA error: the real cause")
        assert env == {"CUDA_VISIBLE_DEVICES": ""}
        return real(sol, test_path, out, timeout_s, env)
    monkeypatch.setattr(pk, "_run_predict", gpu_broken)
    info = package(run, "floor")
    assert info["standalone_attempt"] == "cpu"   # CPU-only host: identical; GPU host: agreement >= 0.99
    assert info["standalone_identical"] or info["standalone_cpu_agreement"] >= pk.CPU_MIN_AGREEMENT
    assert "CPU fallback" in (run / "final" / "run_report.md").read_text(encoding="utf-8")

    def all_broken(sol, test_path, out, timeout_s, env):
        return subprocess.CompletedProcess([], 1, "", "x" * 5000 + "\nRuntimeError: the real cause")
    monkeypatch.setattr(pk, "_run_predict", all_broken)
    with pytest.raises(PackageError) as e:
        package(run, "floor")
    assert str(e.value).count("RuntimeError: the real cause") == 3   # the exception line survives, every attempt
