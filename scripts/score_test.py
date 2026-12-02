"""Score a locked final run against the held-out test labels, ONCE (run by the team after the model lock).

The development assistant never opens the label vault; this script is the only thing that reads it.

Usage (from the repo root, with the repo venv):
    python scripts/score_test.py <run_dir> --labels <label file> [--label-col NAME]
                                 [--check-features <task test file> <labelled test file>] [--force]

  <run_dir>        a finished run folder (the one holding final/predictions.csv + final/hashes.json)
  --labels         .npy (labels in test row order) or .csv (a column holding the label)
  --label-col      label column for a .csv label file (default: the prediction column name, e.g. label_pairwise)
  --check-features optional alignment check: the task's label-free test file and the labelled test file must hold
                   the same feature rows in the same order (.npy arrays or .csv files; for .csv, every column of the
                   task file is compared)
  --force          overwrite an existing final/../test_metrics.json (by default the script scores once and refuses)

Steps: 1) the run's final/hashes.json must still match (predictions + solution unchanged since packaging);
2) predictions ids must be 0..n-1 in order (= test row order); 3) label count must equal prediction count;
4) accuracy (+ normal-approximation SE, 95 % CI, confusion counts) is written to <run_dir>/test_metrics.json
next to the CV numbers from selection.json, with the SHA-256 of both input files.
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(values) -> list[str]:
    """Labels as comparable strings: 1, 1.0, '1', True -> '1'; other strings stripped as-is."""
    out = []
    for v in values:
        if isinstance(v, (bool, np.bool_)):
            v = int(v)
        try:
            f = float(v)
            out.append(str(int(f)) if f.is_integer() else repr(f))
        except (TypeError, ValueError):
            out.append(str(v).strip())
    return out


def load_table(path: Path):
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=True)
    return pd.read_csv(path)


def as_str(df: pd.DataFrame) -> np.ndarray:
    """Cells as strings with missing values as one fixed token. pandas >= 3 keeps NaN missing under astype(str),
    and NaN != NaN, so two identical files with any missing cell would otherwise never compare equal."""
    return df.astype(object).where(df.notna(), "<NA>").astype(str).to_numpy(dtype=object)


def check_features(task_file: Path, labelled_file: Path) -> str:
    a, b = load_table(task_file), load_table(labelled_file)
    if isinstance(a, np.ndarray) != isinstance(b, np.ndarray):
        raise SystemExit("--check-features: the two files must be the same kind (.npy/.npy or .csv/.csv)")
    if isinstance(a, np.ndarray):
        if a.shape != b.shape:
            raise SystemExit(f"--check-features: shapes differ {a.shape} vs {b.shape}")
        same = (as_str(pd.DataFrame(a)) == as_str(pd.DataFrame(b))).all()
    else:
        missing = [c for c in a.columns if c not in b.columns]
        if missing or len(a) != len(b):
            raise SystemExit(f"--check-features: rows {len(a)} vs {len(b)}, columns missing in labelled file: {missing}")
        same = (as_str(a) == as_str(b[list(a.columns)])).all()
    if not same:
        raise SystemExit("--check-features: feature rows differ (wrong label file or different row order); not scored")
    return f"ok ({len(a)} rows identical, same order)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--label-col")
    ap.add_argument("--check-features", nargs=2, type=Path, metavar=("TASK_TEST", "LABELLED_TEST"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    run, final = a.run_dir, a.run_dir / "final"
    out = run / "test_metrics.json"
    if out.exists() and not a.force:
        raise SystemExit(f"{out} already exists: this run was already scored once (use --force only to rewrite it)")

    from superagent.package import check_hashes
    problems = check_hashes(run)
    if problems:
        raise SystemExit("final/ changed since packaging, not scored:\n  " + "\n  ".join(problems))

    pred_path = final / "predictions.csv"
    pred = pd.read_csv(pred_path)
    if pred.columns[0] != "id" or len(pred.columns) != 2:
        raise SystemExit(f"unexpected predictions columns {list(pred.columns)} (want id,<label>)")
    pcol = pred.columns[1]
    if not (pred["id"].to_numpy() == np.arange(len(pred))).all():
        raise SystemExit("prediction ids are not 0..n-1 in order; row alignment unknown, not scored")

    if a.labels.suffix == ".npy":
        y = np.load(a.labels, allow_pickle=True).ravel()
        lcol = None
    else:
        lab = pd.read_csv(a.labels)
        lcol = a.label_col or pcol
        if lcol not in lab.columns:
            raise SystemExit(f"label column '{lcol}' not in {list(lab.columns)} (pass --label-col)")
        y = lab[lcol].to_numpy()
    if len(y) != len(pred):
        raise SystemExit(f"{len(y)} labels vs {len(pred)} predictions: wrong label file, not scored")

    feat = check_features(*a.check_features) if a.check_features else "not run"

    yt, yp = norm(y), norm(pred[pcol].to_numpy())
    unknown = sorted(set(yp) - set(yt))
    n = len(yt)
    correct = sum(t == p for t, p in zip(yt, yp))
    acc = correct / n
    se = math.sqrt(acc * (1 - acc) / n)
    classes = sorted(set(yt) | set(yp))
    confusion = {f"true={t}": {f"pred={p}": sum(1 for u, v in zip(yt, yp) if u == t and v == p) for p in classes}
                 for t in classes}

    sel_path = run / "selection.json"
    cv = {}
    if sel_path.exists():
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        best = {c["name"]: c for c in sel.get("candidates", [])}
        pick = best.get(sel.get("final"), {})
        floor = best.get("floor", {})
        cv = {"final_model": sel.get("final"), "cv_mean": pick.get("cv_mean"), "cv_se": pick.get("cv_se"),
              "family": pick.get("family"), "holdout": (sel.get("holdout") or {}).get("holdout"),
              "floor_cv_mean": floor.get("cv_mean")}

    result = {
        "metric": "accuracy",
        "test_accuracy": acc,
        "test_se": se,
        "test_ci95": [acc - 1.96 * se, acc + 1.96 * se],
        "n_test": n,
        "n_correct": correct,
        "prediction_column": pcol,
        "label_source": {"file_name": a.labels.name, "column": lcol, "sha256": sha256(a.labels)},
        "predictions_sha256": sha256(pred_path),
        "predicted_values_not_in_labels": unknown,
        "feature_alignment_check": feat,
        "hashes_check": "ok (final/ unchanged since packaging)",
        "confusion": confusion,
        "cv_reference": cv,
        "scored_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"test accuracy {acc:.4f} +/- {se:.4f} ({correct}/{n}); CV {cv.get('cv_mean')} ; written {out}")
    if unknown:
        print(f"WARNING: predicted values not present in the labels: {unknown}")


if __name__ == "__main__":
    main()
