"""Evaluation and the selection rule (module 1.10 basic, 2.11 full).

cross_validate(): fit inside each fold, out-of-fold probabilities, per-fold scores, mean and SE,
plus a train -> val score when a validation split exists. Decision tuning (thresholds / class weights)
for label metrics is fitted on OOF predictions only, unless the config says `threshold: off`.

Selection rule (2.11); every direction comes from the metric's greater_is_better flag:
  paired_gate()     nothing replaces the incumbent without a paired-fold win: the mean paired difference in
                    the better direction has an 80% one-sided t-interval whose lower bound is above zero.
  pick_final()      simplest candidate within one SE of the best (linear -> gbdt -> embed -> finetune -> stack).
  holdout_scores()  fit on non-holdout train rows, score the internal holdout once (final selection only).
  holdout_check()   overfit guard: if the pick drops more than two SE below its CV mean on the holdout and the
                    floor does at least as well there, fall back to the floor.
  final_fit_rows()  refit on all allowed labelled data (train incl. holdout; val only when pooling is allowed).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats

from .folds import FoldPlan
from .metrics import Metric
from .pipelines import build
from .task import TARGET_COL

TUNABLE = {"f1", "f1_macro", "f1_weighted", "mcc", "cohen_kappa", "quadratic_kappa", "balanced_accuracy"}


class ConstantModel:
    """Stand-in for a fit on a single-class training set (a class with one row leaves its fold's training rows
    with one class on binary data): predicts that class. Model families that need two classes (logistic
    regression, ...) would raise instead; GBDT already did this internally."""

    def __init__(self, cls: int, k: int):
        self.cls, self.k = int(cls), int(k)
        self.classes_ = np.array([self.cls])

    def predict_proba(self, X) -> np.ndarray:
        out = np.zeros((len(X), self.k))
        out[:, self.cls] = 1.0
        return out


def fit_fold(config: dict, spec, X, y: np.ndarray):
    """build(config).fit(X, y), or a ConstantModel when y holds a single class."""
    u = np.unique(y)
    if len(u) < 2:
        return ConstantModel(u[0], spec.n_classes)
    return build(config, spec).fit(X, y)


def cross_validate(config: dict, spec, train: pd.DataFrame, val: pd.DataFrame | None, plan: FoldPlan,
                   metric: Metric, repeat: int = 0, fit_log: list | None = None) -> dict:
    t0 = time.time()
    X = train[spec.feature_cols]
    y = train[TARGET_COL].to_numpy()
    k = spec.n_classes
    oof = np.full((len(y), k), np.nan)
    fold_scores = []
    for fi, (tr_idx, va_idx) in enumerate(plan.splits(repeat)):
        model = fit_fold(config, spec, X.iloc[tr_idx], y[tr_idx])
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
    if metric.name in TUNABLE and config.get("threshold", "auto") != "off":
        dec = tune_decision(oof[mask], y[mask], metric)
        res["decision"] = dec
        res["mean_tuned_oof"] = float(metric(y[mask], oof[mask], pred=apply_decision(oof[mask], dec)))
    if val is not None:
        model = fit_fold(config, spec, X.iloc[np.where(mask)[0]], y[mask])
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


# ----------------------------------------------------------------------------- selection rule (2.11)

GATE_CONFIDENCE = 0.80   # one-sided t-interval for the paired-fold gate
HOLDOUT_SE_MULT = 2.0    # overfit guard: a holdout drop beyond this many SE triggers the fallback check

# Complexity order for "simplest within one SE"; lower is simpler. Pairwise wrappers take their base's rank.
COMPLEXITY = {
    "linear": 0, "tfidf_linear": 0, "pair_tfidf": 0,
    "gbdt": 1, "mixed_gbdt": 1, "image_hist": 1,
    "embed_linear": 2, "embed_image": 2, "tabpfn": 2,
    "finetune_text": 3, "finetune_image": 3, "image_cnn": 3,
    "stack": 4,
}
UNKNOWN_RANK = 3.5       # generated / plugin families: above finetune, below stack


def complexity(config: dict) -> float:
    fam = config.get("family")
    if config.get("generated"):
        return UNKNOWN_RANK
    if fam == "pairwise":
        return complexity(config.get("base") or {})
    return float(COMPLEXITY.get(fam, UNKNOWN_RANK))


def paired_gate(candidate: list[float], incumbent: list[float], metric: Metric,
                confidence: float = GATE_CONFIDENCE) -> dict:
    """Paired-fold acceptance. Both score lists must come from the same fold plan and repeat.

    d_i = sign * (candidate_i - incumbent_i), so d > 0 means the candidate is better. Non-finite pairs are
    dropped. Accept when mean(d) - t_{confidence, n-1} * SE(d) > 0; zero spread accepts iff the gain is > 0.
    """
    c = np.asarray(candidate, dtype=float)
    i = np.asarray(incumbent, dtype=float)
    if c.shape != i.shape:
        raise ValueError(f"fold scores are not paired: {c.shape} vs {i.shape}")
    ok = np.isfinite(c) & np.isfinite(i)
    d = metric.sign * (c[ok] - i[ok])
    n = int(len(d))
    out = {"n_pairs": n, "dropped_pairs": int((~ok).sum()), "confidence": confidence,
           "mean_diff": float(d.mean()) if n else float("nan")}
    if n < 2:
        return {**out, "se": float("nan"), "lower": float("nan"), "accept": False,
                "reason": "fewer than 2 paired folds"}
    sd = float(np.std(d, ddof=1))
    if sd == 0.0:
        lower = float(d.mean())
        return {**out, "se": 0.0, "lower": lower, "accept": bool(lower > 0),
                "reason": "same gain on every fold" if lower > 0 else "no gain on any fold"}
    se = sd / np.sqrt(n)
    lower = float(d.mean() - stats.t.ppf(confidence, n - 1) * se)
    return {**out, "se": float(se), "lower": lower, "accept": bool(lower > 0),
            "reason": "lower bound above zero" if lower > 0 else "lower bound not above zero"}


def pick_final(candidates: list[dict], metric: Metric) -> dict:
    """Simplest candidate within one SE of the best.

    Each candidate: {"config": {...}, "fold_scores": [...], "name": optional}. Mean and SE come from the finite
    fold scores. The band is the best candidate's SE. Equal complexity: better mean, then earlier entry.
    """
    rows = []
    for idx, c in enumerate(candidates):
        f = np.asarray(c["fold_scores"], dtype=float)
        f = f[np.isfinite(f)]
        if len(f) == 0:
            continue
        rows.append({"idx": idx, "name": c.get("name") or c["config"].get("name") or c["config"]["family"],
                     "mean": float(f.mean()),
                     "se": float(np.std(f, ddof=1) / np.sqrt(len(f))) if len(f) > 1 else 0.0,
                     "complexity": complexity(c["config"])})
    if not rows:
        raise ValueError("no candidate has a finite fold score")
    best = max(rows, key=lambda r: (metric.sign * r["mean"], -r["idx"]))
    band = best["se"]
    within = [r for r in rows if metric.sign * (best["mean"] - r["mean"]) <= band]
    pick = min(within, key=lambda r: (r["complexity"], -metric.sign * r["mean"], r["idx"]))
    if pick["idx"] == best["idx"]:
        reason = "best is also the simplest within one SE"
    else:
        reason = (f"{pick['name']} (rank {pick['complexity']:g}) is simpler than {best['name']} "
                  f"(rank {best['complexity']:g}) and within one SE ({band:.4g}) of it")
    return {"pick": pick["idx"], "pick_name": pick["name"], "best": best["idx"], "best_name": best["name"],
            "band": band, "within_band": [r["idx"] for r in within], "reason": reason, "table": rows}


def bootstrap_se(y: np.ndarray, proba: np.ndarray, metric: Metric, decision: dict | None = None,
                 n_boot: int = 200, seed: int = 0) -> float:
    """SE of a holdout score from resampling holdout rows (fixed seed, so it is reproducible)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    proba = np.asarray(proba, dtype=float)
    pred = apply_decision(proba, decision)
    vals = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        v = metric(y[ix], proba[ix], pred=pred[ix])
        if np.isfinite(v):
            vals.append(v)
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


def holdout_check(pick: dict, floor: dict | None, metric: Metric, se_mult: float = HOLDOUT_SE_MULT) -> dict:
    """Overfit guard on the internal holdout (used once, at final selection).

    pick / floor: {"name", "cv_mean", "cv_se", "holdout", "holdout_se"}; floor None when the pick is the floor.
    drop = sign * (cv_mean - holdout) for the pick, judged against SE = sqrt(cv_se^2 + holdout_se^2).
    Fall back to the floor when the drop exceeds se_mult * SE and the floor scores at least as well as the pick
    on the holdout (a holdout that is harder for every model is not evidence of overfitting).
    """
    se = float(np.sqrt(np.nansum([pick.get("cv_se", 0.0) ** 2, pick.get("holdout_se", 0.0) ** 2])))
    drop = float(metric.sign * (pick["cv_mean"] - pick["holdout"]))
    overfit = bool(drop > se_mult * se) if se > 0 else bool(drop > 0)
    out = {"pick": pick["name"], "cv_mean": pick["cv_mean"], "holdout": pick["holdout"], "drop": drop,
           "se": se, "threshold": se_mult * se, "overfit": overfit}
    if floor is None or floor.get("name") == pick["name"]:
        return {**out, "fallback": False, "final": pick["name"], "reason": "pick is the floor"}
    floor_ok = not metric.better(pick["holdout"], floor["holdout"])
    fallback = overfit and floor_ok
    if fallback:
        reason = (f"holdout drop {drop:.4g} > {se_mult:g} SE ({se:.4g}) and the floor's holdout "
                  f"{floor['holdout']:.4g} is at least the pick's {pick['holdout']:.4g}: fall back to the floor")
    elif overfit:
        reason = "holdout drop beyond the guard, but the pick still beats the floor on the holdout: kept"
    else:
        reason = "holdout drop within the guard"
    return {**out, "floor": floor["name"], "floor_holdout": floor["holdout"], "fallback": fallback,
            "final": floor["name"] if fallback else pick["name"], "reason": reason}


def holdout_scores(config: dict, spec, train: pd.DataFrame, plan: FoldPlan, metric: Metric,
                   decision: dict | None = None) -> dict:
    """Fit on the non-holdout train rows and score the holdout rows once. Call only at final selection."""
    ho = plan.holdout_mask
    if not ho.any():
        raise ValueError("the fold plan has no holdout rows")
    X = train[spec.feature_cols]
    y = train[TARGET_COL].to_numpy()
    model = build(config, spec).fit(X.iloc[np.where(~ho)[0]], y[~ho])
    p = model.predict_proba(X.iloc[np.where(ho)[0]])
    return {"holdout": float(metric(y[ho], p, pred=apply_decision(p, decision))),
            "holdout_se": bootstrap_se(y[ho], p, metric, decision)}


def final_fit_rows(train: pd.DataFrame, val: pd.DataFrame | None, plan: FoldPlan) -> pd.DataFrame:
    """All labelled data the contract allows for the final refit: train incl. holdout; val only if pooled."""
    if val is not None and plan.pool_val:
        return pd.concat([train, val], ignore_index=True)
    return train


IMAGE_FLOOR_ENCODER = "facebook/dinov2-small"


def route_floor_naive(spec) -> dict:
    """Ablation arm 0: the floor as the Nov 6 plan wrote it. Modality only (no structure detectors), library
    defaults: tabular LightGBM defaults + one-hot, text TF-IDF (word 1-2 + char 3-5) + logistic regression,
    image frozen DINOv2-S + logistic regression, mixed LightGBM + TF-IDF SVD. The run's folds ignore structure too."""
    if spec.modality == "text":
        return {"family": "tfidf_linear", "name": "floor_naive_tfidf_linear"}
    if spec.image_col and spec.modality in ("image", "mixed"):
        from .encoders import available
        from .menu import load_switches
        if load_switches().get("embed_image", False) and available(IMAGE_FLOOR_ENCODER):
            return {"family": "embed_image", "model": IMAGE_FLOOR_ENCODER, "name": "floor_naive_embed_image"}
        return {"family": "image_cnn", "name": "floor_naive_image_cnn"}
    if spec.modality == "mixed":
        return {"family": "mixed_gbdt", "name": "floor_naive_mixed_gbdt"}
    return {"family": "gbdt", "name": "floor_naive_gbdt", "encoding": "onehot"}


def route_floor(spec, structure: dict) -> dict:
    """Pick the floor config from structure first, modality second. No task identity involved."""
    anti = structure.get("antisymmetry") or {}
    pairs = structure.get("parallel") or []
    if pairs and pairs[0]["kind"] == "text" and anti.get("antisymmetric") and spec.n_classes == 2 \
            and set(spec.text_cols) == {pairs[0]["a"], pairs[0]["b"]} and len(spec.feature_cols) == 2:
        return {"family": "pair_tfidf", "a": pairs[0]["a"], "b": pairs[0]["b"], "name": "floor_pair_tfidf"}
    if spec.modality == "text":
        return {"family": "tfidf_linear", "name": "floor_tfidf_linear"}
    if spec.image_col and spec.modality in ("image", "mixed"):
        # frozen DINOv2-S + logistic regression (spec 1.8; encoders allowed, TA Q1). Without its weights on this
        # machine, or with embed_image switched off in config.yaml: the small CNN from scratch (beans val 94.7
        # vs 59.4 for image_hist, session 5 log).
        # TODO Tier 2: image + tabular fusion for mixed tasks (both floors use the image column only)
        from .encoders import available
        from .menu import load_switches
        if load_switches().get("embed_image", False) and available(IMAGE_FLOOR_ENCODER):
            return {"family": "embed_image", "model": IMAGE_FLOOR_ENCODER, "name": "floor_embed_image"}
        return {"family": "image_cnn", "name": "floor_image_cnn"}
    if spec.modality == "mixed":
        return {"family": "mixed_gbdt", "name": "floor_mixed_gbdt"}
    # one-hot + mild subsampling beat native categoricals and CatBoost on the coupon practice task (session 2 log)
    return {"family": "gbdt", "name": "floor_gbdt", "encoding": "onehot", "n_estimators": 400, "learning_rate": 0.03,
            "colsample_bytree": 0.5, "subsample": 0.8, "min_child_samples": 10}
