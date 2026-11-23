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


def _read_test(path: Path, meta: dict | None = None) -> pd.DataFrame:
    """Test features: parquet, a native .npy/.npz array (the task's own format), else delimited text."""
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in {".npy", ".npz"}:
        return _read_array(path, meta or {})
    return pd.read_csv(path, sep=None, engine="python")


def _read_array(path: Path, meta: dict) -> pd.DataFrame:
    """Load a header-less array the way the task loader does (task._read_npy: a subprocess, since allow_pickle
    can run code) and name its columns positionally: the training array's names (`array_columns`, README names
    or c0..), without the target when the test array is one column narrower, else the feature columns."""
    from .task import _read_npy
    df = _read_npy(path)
    w = df.shape[1]
    names = list(meta.get("array_columns") or [])
    if len(names) != w:
        no_target = [c for c in names if c != meta.get("target")]
        feats = list(meta.get("feature_cols") or [])
        names = no_target if len(no_target) == w else feats if len(feats) == w else None
    if names is None:
        raise ValueError(f"{path.name}: {w} columns; the model expects {len(meta.get('feature_cols') or [])} "
                         "feature columns")
    return df.set_axis(names, axis=1)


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
    rubric = solution_dir / "model" / "rubric_scores.parquet"
    if rubric.exists():  # 4.5: the test rows' rubric scores, annotated after the model lock (package.py)
        from .features import set_rubric_scores
        set_rubric_scores(rubric)
    try:
        if enc_dir.is_dir():  # frozen encoders shipped with the solution (package.py) load from here, offline
            from .encoders import set_local_dir
            set_local_dir(enc_dir)
            try:
                proba = bundle["model"].predict_proba(test[meta["feature_cols"]])
            finally:
                set_local_dir(None)
        else:
            proba = bundle["model"].predict_proba(test[meta["feature_cols"]])
    finally:
        if rubric.exists():
            set_rubric_scores(None)
    idx = apply_decision(proba, bundle.get("decision"))
    labels = np.asarray(meta["classes"], dtype=object)[idx]
    bad = unreadable_mask(meta, test)
    if bad.any():  # unreadable test images keep their rows and get the training majority class
        labels[bad] = meta["majority_class"]
    id_col = meta.get("id_col")
    ids = test[id_col].to_numpy() if id_col and id_col in test.columns else np.arange(len(test))
    out = pd.DataFrame({id_col or "id": ids})
    for col, vals in render_labels(meta, labels).items():
        out[col] = vals
    return out


def output_columns(meta: dict) -> list[str]:
    ml = meta.get("multilabel") or {}
    tail = list(ml["columns"]) if ml.get("format") == "indicator" else [meta["target"]]
    return [meta.get("id_col") or "id"] + tail


def render_labels(meta: dict, labels: np.ndarray) -> dict:
    """Predicted classes in the task's own label format. Multilabel (4.6): a label set is written back as it
    was read: 0/1 indicator columns, a JSON list per row, or the labels joined by the task's separator."""
    ml = meta.get("multilabel")
    if not ml:
        return {meta["target"]: labels}
    sets = [[t for t in str(c).split(ml["sep"]) if t] for c in labels]
    if ml["format"] == "indicator":
        return {c: np.array([int(c in s) for s in sets], dtype=int) for c in ml["columns"]}
    if ml["format"] == "list":
        return {meta["target"]: np.array([json.dumps(s, ensure_ascii=False) for s in sets], dtype=object)}
    return {meta["target"]: labels}


def unreadable_mask(meta: dict, test: pd.DataFrame) -> np.ndarray:
    """Rows whose image cannot be decoded (image tasks with a stored majority class only)."""
    col = meta.get("image_col")
    if not col or col not in test.columns or meta.get("majority_class") is None:
        return np.zeros(len(test), dtype=bool)
    from .imgread import readable
    return ~readable(test[col].astype(str))


def predict_file(solution_dir: Path, test_path: Path, out_path: Path) -> int:
    meta = json.loads((Path(solution_dir) / "meta.json").read_text(encoding="utf-8"))
    out = predict_frame(solution_dir, _read_test(test_path, meta))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, lineterminator="\n", encoding="utf-8")
    return len(out)
