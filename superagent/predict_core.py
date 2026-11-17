"""Prediction code shared by the packager and the standalone `solution/predict.py`.

Both write predictions.csv through `predict_file`, so the standalone re-run can be compared byte for byte.
Format: an ID column (the task's ID column, else `id` = test row position) and the target column holding
the original class labels.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def _read_test(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep=None, engine="python")


def predict_frame(solution_dir: Path, test: pd.DataFrame) -> pd.DataFrame:
    from .evaluate import apply_decision
    solution_dir = Path(solution_dir)
    meta = json.loads((solution_dir / "meta.json").read_text(encoding="utf-8"))
    # model.pkl is written by this agent's own packager (never an external file)
    with open(solution_dir / "model" / "model.pkl", "rb") as f:
        bundle = pickle.load(f)
    missing = [c for c in meta["feature_cols"] if c not in test.columns]
    if missing:
        raise ValueError(f"test input lacks feature columns: {missing}")
    enc_dir = solution_dir / "model" / "encoders"
    if enc_dir.is_dir():  # frozen encoders shipped with the solution (package.py) load from here, offline
        from .encoders import set_local_dir
        set_local_dir(enc_dir)
        try:
            proba = bundle["model"].predict_proba(test[meta["feature_cols"]])
        finally:
            set_local_dir(None)
    else:
        proba = bundle["model"].predict_proba(test[meta["feature_cols"]])
    idx = apply_decision(proba, bundle.get("decision"))
    labels = np.asarray(meta["classes"], dtype=object)[idx]
    bad = unreadable_mask(meta, test)
    if bad.any():  # unreadable test images keep their rows and get the training majority class
        labels[bad] = meta["majority_class"]
    id_col = meta.get("id_col")
    ids = test[id_col].to_numpy() if id_col and id_col in test.columns else np.arange(len(test))
    return pd.DataFrame({id_col or "id": ids, meta["target"]: labels})


def unreadable_mask(meta: dict, test: pd.DataFrame) -> np.ndarray:
    """Rows whose image cannot be decoded (image tasks with a stored majority class only)."""
    col = meta.get("image_col")
    if not col or col not in test.columns or meta.get("majority_class") is None:
        return np.zeros(len(test), dtype=bool)
    from .imgread import readable
    return ~readable(test[col].astype(str))


def predict_file(solution_dir: Path, test_path: Path, out_path: Path) -> int:
    out = predict_frame(solution_dir, _read_test(test_path))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, lineterminator="\n", encoding="utf-8")
    return len(out)
