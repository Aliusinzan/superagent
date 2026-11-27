"""CLI: run end to end, verify, resume after an interrupted stage, tamper detection, run-folder guard."""
import json

import numpy as np
import pandas as pd

from superagent.cli import main

RNG = np.random.default_rng(1)


def _task(root, n_train=300, n_test=60):
    root.mkdir()
    def frame(n, target=True):
        x = RNG.normal(size=n)
        df = pd.DataFrame({"row_id": np.arange(n) + 1000, "num": x, "cat": RNG.choice(["a", "b", "c"], n)})
        if target:
            df["outcome"] = np.where(x + RNG.normal(scale=0.5, size=n) > 0, "yes", "no")
        return df
    frame(n_train).to_csv(root / "train.csv", index=False)
    frame(n_test, target=False).to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text("Predict the target `outcome`. Report accuracy.", encoding="utf-8")
    return root


def _state(run):
    return json.loads((run / "state.json").read_text(encoding="utf-8"))


def test_run_verify_resume_tamper(tmp_path, capsys):
    task, run = _task(tmp_path / "task"), tmp_path / "run"
    assert main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "floor"]) == 0
    st = _state(run)
    assert all(s["status"] == "done" for s in st["stages"].values()) and len(st["stages"]) == 10
    pred = pd.read_csv(run / "final" / "predictions.csv")
    assert len(pred) == 60 and set(pred["outcome"]) <= {"yes", "no"}
    for f in ("spec.json", "structure.json", "profile.json", "folds.json", "manifest.json", "final/run_report.md"):
        assert (run / f).exists(), f
    assert main(["verify", str(run)]) == 0

    # interrupted during packaging: the stage is left "running"; a re-run redoes only that stage
    st["stages"]["package"] = {"status": "running"}
    (run / "state.json").write_text(json.dumps(st), encoding="utf-8")
    capsys.readouterr()
    assert main(["run", str(task), "--out", str(run)]) == 0
    out = capsys.readouterr().out
    assert out.count("done earlier, skipped") == 9 and "package ..." in out
    assert _state(run)["attempts"] == 2
    assert main(["verify", str(run)]) == 0

    # a tampered prediction file fails verify
    p = run / "final" / "predictions.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].rsplit(",", 1)[0] + ("," + ("no" if lines[1].endswith("yes") else "yes"))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert main(["verify", str(run)]) == 1
    assert "differs" in capsys.readouterr().err

    # the run folder of one task cannot be reused for another
    other = _task(tmp_path / "other")
    assert main(["run", str(other), "--out", str(run)]) == 1
    assert "another task" in capsys.readouterr().err


def test_verify_detects_changed_input(tmp_path, capsys):
    task, run = _task(tmp_path / "task", n_train=200, n_test=30), tmp_path / "run"
    assert main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "floor"]) == 0
    (task / "test.csv").write_text((task / "test.csv").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert main(["verify", str(run)]) == 1
    assert "changed: test.csv" in capsys.readouterr().err
