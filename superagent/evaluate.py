"""Evaluation (module 1.10 basic; the full selection rule arrives in 2.11).

cross_validate(): fit inside each fold, out-of-fold probabilities, per-fold scores, mean and SE,
plus a train -> val score when a validation split exists. Decision tuning (thresholds / class weights)
for label metrics is fitted on OOF predictions only.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .folds import FoldPlan
from .metrics import Metric
from .pipelines import build
from .task import TARGET_COL

TUNABLE = {"f1", "f1_macro", "f1_weighted", "mcc", "cohen_kappa", "quadratic_kappa", "balanced_accuracy"}


def cross_validate(config: dict, spec, train: pd.DataFrame, val: pd.DataFrame | None, plan: FoldPlan,
                   metric: Metric, repeat: int = 0, fit_log: list | None = None) -> dict:
    t0 = time.time()
    X = train[spec.feature_cols]
    y = train[TARGET_COL].to_numpy()
    k = spec.n_classes
    oof = np.full((len(y), k), np.nan)
    fold_scores = []
    for fi, (tr_idx, va_idx) in enumerate(plan.splits(repeat)):
        model = build(config, spec)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        if fit_log is not None:
            fit_log.append({"fold": fi, "fit_rows": tr_idx.copy(), "valid_rows": va_idx.copy()})
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])
        fold_scores.append(metric(y[va_idx], oof[va_idx]))
    fold_scores = np.asarray(fold_scores, dtype=float)
    res = {
        "fold_scores": fold_scores.tolist(),
        "mean": float(np.nanmean(fold_scores)),
        "se": float(np.nanstd(fold_scores, ddof=1) / np.sqrt(np.isfinite(fold_scores).sum())) if len(fold_scores) > 1 else 0.0,
        "oof": oof,
    }
    mask = ~plan.holdout_mask
    if metric.name in TUNABLE:
        dec = tune_decision(oof[mask], y[mask], metric)
        res["decision"] = dec
        res["mean_tuned_oof"] = float(metric(y[mask], oof[mask], pred=apply_decision(oof[mask], dec)))
    if val is not None:
        model = build(config, spec).fit(X.iloc[np.where(mask)[0]], y[mask])
        pv = model.predict_proba(val[spec.feature_cols])
        res["val_score"] = float(metric(val[TARGET_COL].to_numpy(), pv,
                                        pred=apply_decision(pv, res.get("decision"))))
        res["val_proba"] = pv
    res["minutes"] = round((time.time() - t0) / 60, 3)
    return res


def tune_decision(proba: np.ndarray, y: np.ndarray, metric: Metric) -> dict | None:
    """Binary: probability threshold. Multiclass: per-class multiplicative weights (coordinate ascent)."""
    k = proba.shape[1]
    base = metric(y, proba)
    if k == 2:
        best_t, best = 0.5, base
        for t in np.linspace(0.05, 0.95, 91):
            s = metric(y, proba, pred=(proba[:, 1] >= t).astype(int))
            if metric.better(s, best):
                best_t, best = float(t), s
        return {"type": "threshold", "t": best_t, "oof_gain": float(best - base)} if best_t != 0.5 else None
    w = np.ones(k)
    best = base
    for _ in range(3):
        for c in range(k):
            for f in [0.5, 0.7, 0.85, 1.2, 1.5, 2.0, 3.0]:
                w2 = w.copy(); w2[c] *= f
                s = metric(y, proba, pred=(proba * w2).argmax(1))
                if metric.better(s, best):
                    w, best = w2, s
    return {"type": "class_weights", "w": w.tolist(), "oof_gain": float(best - base)} if not np.allclose(w, 1) else None


def apply_decision(proba: np.ndarray, dec: dict | None) -> np.ndarray:
    if not dec:
        return proba.argmax(1)
    if dec["type"] == "threshold":
        return (proba[:, 1] >= dec["t"]).astype(int)
    return (proba * np.asarray(dec["w"])).argmax(1)


def route_floor(spec, structure: dict) -> dict:
    """Pick the floor config from structure first, modality second. No task identity involved."""
    anti = structure.get("antisymmetry") or {}
    pairs = structure.get("parallel") or []
    if pairs and pairs[0]["kind"] == "text" and anti.get("antisymmetric") and spec.n_classes == 2 \
            and set(spec.text_cols) == {pairs[0]["a"], pairs[0]["b"]} and len(spec.feature_cols) == 2:
        return {"family": "pair_tfidf", "a": pairs[0]["a"], "b": pairs[0]["b"], "name": "floor_pair_tfidf"}
    if spec.modality == "text":
        return {"family": "tfidf_linear", "name": "floor_tfidf_linear"}
    if spec.modality == "image":  # small CNN from scratch: beans val 94.7 vs 59.4 for image_hist (session 5 log)
        return {"family": "image_cnn", "name": "floor_image_cnn"}
    if spec.modality == "mixed" and spec.image_col is None:
        return {"family": "mixed_gbdt", "name": "floor_mixed_gbdt"}
    if spec.modality == "mixed":
        return {"family": "image_cnn", "name": "floor_image_cnn"}  # TODO Tier 2: image + tabular fusion
    # one-hot + mild subsampling beat native categoricals and CatBoost on the coupon practice task (session 2 log)
    return {"family": "gbdt", "name": "floor_gbdt", "encoding": "onehot", "n_estimators": 400, "learning_rate": 0.03,
            "colsample_bytree": 0.5, "subsample": 0.8, "min_child_samples": 10}
