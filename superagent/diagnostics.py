"""Failure signals for the incumbent (module 2.9).

diagnose() reads one experiment's out-of-fold predictions (non-holdout rows only; the holdout stays unseen) and
returns:
  per_class      recall, precision, F1 and support per class
  confusions     the most frequent (true, predicted) error pairs
  calibration    ECE over 10 confidence bins, Brier score, the bins themselves
  slices         accuracy (and the task metric where defined) per slice, with a z-score against the overall
                 accuracy; dimensions come from the data's structure, never from column names:
                   categorical value      tabular columns of kind categorical (top levels + other)
                   numeric quantile       tabular numeric columns (quartiles + missing)
                   length quantile        text columns, characters (quartiles)
                   pair similarity        parallel inputs from structure.json (text: word-set Jaccard with a
                                          near-duplicate bin; categorical: same/different; numeric: relative gap)
                   entity frequency       rows per entity (pair components or a recurring column)
  weak_slices    bins with n >= MIN_SLICE_N whose accuracy is more than WEAK_Z standard errors below overall,
                 ranked by excess errors
  noise_floor    errors forced by duplicate inputs with conflicting labels (a lower bound on label noise),
                 as a share of all errors
  learning       (optional, costs fits) learning curve at 25/50/100% of each fold's training rows and the
                 train-to-validation gap; plus CV-to-val gap when the run has a validation split
digest() turns the result into a short text block for the planner prompt.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import apply_decision
from .metrics import Metric
from .task import TARGET_COL

MIN_SLICE_N = 30          # smaller bins are reported but never flagged
WEAK_Z = 2.0              # flagged when accuracy is this many binomial SE below overall
MAX_LEVELS = 12           # categorical levels reported individually; the rest go to "(other)"
NEAR_DUP = 0.8            # word-set Jaccard at or above this is a near-duplicate pair
SIM_EDGES = [0.0, 0.2, 0.4, 0.6, NEAR_DUP, 1.0 + 1e-9]
CAL_BINS = 10


# ----------------------------------------------------------------------------- headline numbers

def per_class(y: np.ndarray, pred: np.ndarray, classes: list) -> list[dict]:
    from sklearn.metrics import precision_recall_fscore_support
    k = len(classes)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(k)), zero_division=0)
    return [{"class": str(classes[i]), "support": int(s[i]), "recall": round(float(r[i]), 4),
             "precision": round(float(p[i]), 4), "f1": round(float(f[i]), 4)} for i in range(k)]


def confusions(y: np.ndarray, pred: np.ndarray, classes: list, top: int = 5) -> list[dict]:
    err = y != pred
    n_err = int(err.sum())
    if not n_err:
        return []
    pairs = pd.Series(list(zip(y[err], pred[err]))).value_counts().head(top)
    return [{"true": str(classes[int(t)]), "pred": str(classes[int(p)]), "count": int(c),
             "share_of_errors": round(c / n_err, 4)} for (t, p), c in pairs.items()]


def calibration(y: np.ndarray, proba: np.ndarray, bins: int = CAL_BINS) -> dict:
    """Binary: P(class 1) against the outcome. Multiclass: top-class confidence against correctness."""
    k = proba.shape[1]
    if k == 2:
        conf, hit = proba[:, 1], (y == 1).astype(float)
    else:
        conf, hit = proba.max(1), (proba.argmax(1) == y).astype(float)
    onehot = np.eye(k)[y]
    brier = float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        gap = abs(float(conf[m].mean()) - float(hit[m].mean()))
        ece += m.mean() * gap
        rows.append({"lo": b / bins, "hi": (b + 1) / bins, "n": int(m.sum()), "mean_conf": round(float(conf[m].mean()), 4),
                     "observed": round(float(hit[m].mean()), 4)})
    return {"basis": "p(class 1)" if k == 2 else "top-class confidence", "ece": round(float(ece), 4),
            "brier": round(brier, 4), "bins": rows}


# ----------------------------------------------------------------------------- slices

def _kinds(spec, df: pd.DataFrame, profile: dict | None) -> dict[str, str]:
    pcols = (profile or {}).get("columns") or {}
    out = {}
    for c in spec.feature_cols:
        if c == spec.image_col:
            continue
        kind = (pcols.get(c) or {}).get("kind")
        if kind is None:
            if c in spec.text_cols:
                kind = "text"
            elif pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 10:
                kind = "numeric"
            else:
                kind = "categorical"
        out[c] = kind
    return out


def _bin_categorical(s: pd.Series) -> pd.Series:
    v = s.astype(object).where(s.notna(), "(missing)").astype(str)
    top = v.value_counts().index[:MAX_LEVELS]
    return v.where(v.isin(top), "(other)")


def _bin_quantile(x: pd.Series, q: int = 4, fmt: str = "{:.4g}") -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    out = pd.Series("(missing)", index=x.index, dtype=object)
    ok = x.notna()
    if ok.sum() == 0:
        return out
    try:
        cats = pd.qcut(x[ok], q=q, duplicates="drop")
    except ValueError:
        cats = pd.Series("all", index=x[ok].index)
    out[ok] = [f"[{fmt.format(c.left)}, {fmt.format(c.right)}]" if hasattr(c, "left") else str(c) for c in cats]
    return out


def _word_set(s: pd.Series) -> list[set]:
    return [set(str(t).lower().split()) if pd.notna(t) else set() for t in s]


def pair_similarity(a: pd.Series, b: pd.Series, kind: str) -> np.ndarray:
    """Text: word-set Jaccard in [0, 1]. Categorical: 1 if equal else 0. Numeric: 1 - |a-b| / (|a|+|b|)."""
    if kind == "text":
        sa, sb = _word_set(a), _word_set(b)
        return np.array([len(x & y) / len(x | y) if (x | y) else 1.0 for x, y in zip(sa, sb)])
    if kind == "numeric":
        x, z = pd.to_numeric(a, errors="coerce").to_numpy(float), pd.to_numeric(b, errors="coerce").to_numpy(float)
        den = np.abs(x) + np.abs(z)
        return np.where(den > 0, 1 - np.abs(x - z) / np.where(den > 0, den, 1), 1.0)
    return (a.astype(str).to_numpy() == b.astype(str).to_numpy()).astype(float)


def _bin_similarity(sim: np.ndarray, kind: str) -> pd.Series:
    if kind == "categorical":
        return pd.Series(np.where(sim >= 1, "same", "different"))
    labels = [f"[{SIM_EDGES[i]:.1f}, {min(SIM_EDGES[i + 1], 1.0):.1f}{']' if i == len(SIM_EDGES) - 2 else ')'}"
              for i in range(len(SIM_EDGES) - 1)]
    labels[-1] = f"near_duplicate [>= {NEAR_DUP}]"
    idx = np.clip(np.searchsorted(SIM_EDGES, sim, side="right") - 1, 0, len(labels) - 1)
    return pd.Series(np.asarray(labels, dtype=object)[idx])


def _bin_frequency(counts: np.ndarray) -> pd.Series:
    c = np.asarray(counts)
    lab = np.where(c <= 1, "1", np.where(c == 2, "2", np.where(c <= 4, "3-4", np.where(c <= 9, "5-9", "10+"))))
    return pd.Series(lab)


def _slice_table(dim: str, kind: str, bins: pd.Series, y, proba, pred, metric: Metric, overall_acc: float) -> dict:
    bins = pd.Series(np.asarray(bins, dtype=object))
    correct = pred == y
    n_err_total = max(1, int((~correct).sum()))
    rows = []
    for value, idx in bins.groupby(bins, sort=False).groups.items():
        ix = np.asarray(idx)
        n = len(ix)
        acc = float(correct[ix].mean())
        se = np.sqrt(max(overall_acc * (1 - overall_acc), 1e-12) / n)
        z = (acc - overall_acc) / se
        rec = {"value": str(value), "n": n, "accuracy": round(acc, 4), "z": round(float(z), 2),
               "errors": int((~correct[ix]).sum()), "share_of_errors": round(int((~correct[ix]).sum()) / n_err_total, 4),
               "excess_errors": round(float((overall_acc - acc) * n), 1)}
        if metric.name != "accuracy":
            try:
                with np.errstate(all="ignore"):
                    v = metric(y[ix], proba[ix], pred=pred[ix])
                rec["score"] = round(float(v), 4) if np.isfinite(v) else None
            except Exception:  # noqa: BLE001 - a metric undefined on one slice (single class) is not an error
                rec["score"] = None
        rec["weak"] = bool(n >= MIN_SLICE_N and z < -WEAK_Z)
        rows.append(rec)
    rows.sort(key=lambda r: r["value"])
    return {"dimension": dim, "kind": kind, "bins": rows}


def slices(spec, df: pd.DataFrame, y, proba, pred, metric: Metric, structure: dict | None = None,
           profile: dict | None = None, groups: np.ndarray | None = None) -> list[dict]:
    """df: the evaluated rows' features (same order as y / proba / pred). groups: entity id per row, if any."""
    df = df.reset_index(drop=True)
    acc = float((pred == y).mean())
    kinds = _kinds(spec, df, profile)
    out = []
    for c, kind in kinds.items():
        if kind == "categorical":
            out.append(_slice_table(f"categorical:{c}", "categorical value", _bin_categorical(df[c]), y, proba, pred,
                                    metric, acc))
        elif kind == "numeric":
            out.append(_slice_table(f"numeric:{c}", "numeric quantile", _bin_quantile(df[c]), y, proba, pred, metric, acc))
        elif kind == "text":
            out.append(_slice_table(f"length:{c}", "length quantile", _bin_quantile(df[c].fillna("").astype(str).str.len(),
                                                                                    fmt="{:.0f}"), y, proba, pred, metric, acc))
    for p in (structure or {}).get("parallel") or []:
        a, b = p["a"], p["b"]
        if a not in df.columns or b not in df.columns:
            continue
        kind = "text" if p.get("kind") == "text" else kinds.get(a, "categorical")
        sim = pair_similarity(df[a], df[b], kind)
        out.append(_slice_table(f"pair_similarity:{a}|{b}", "pair similarity", _bin_similarity(sim, kind), y, proba,
                                pred, metric, acc))
    if groups is not None:
        g = pd.Series(np.asarray(groups))
        out.append(_slice_table("entity_frequency:groups", "entity frequency", _bin_frequency(g.map(g.value_counts()).to_numpy()),
                                y, proba, pred, metric, acc))
    for cand in ((structure or {}).get("entities") or {}).get("candidates") or []:
        if cand.get("kind") != "column":
            continue
        c = cand["columns"][0]
        if c in df.columns:
            v = df[c].astype(str)
            out.append(_slice_table(f"entity_frequency:{c}", "entity frequency", _bin_frequency(v.map(v.value_counts()).to_numpy()),
                                    y, proba, pred, metric, acc))
    return out


def weak_slices(tables: list[dict], top: int = 10) -> list[dict]:
    rows = [{"dimension": t["dimension"], **b} for t in tables for b in t["bins"] if b["weak"]]
    rows.sort(key=lambda r: -r["excess_errors"])
    return rows[:top]


# ----------------------------------------------------------------------------- noise floor

def _row_hash(df: pd.DataFrame) -> np.ndarray:
    return np.array([hashlib.sha1("\x1f".join(map(str, r)).encode("utf-8")).hexdigest() for r in df.itertuples(index=False)])


def noise_floor(df: pd.DataFrame, y: np.ndarray, structure: dict | None = None) -> dict:
    """Errors no model can avoid: within a group of identical inputs, every row not carrying the group's majority
    label is wrong for any deterministic model. For an antisymmetric pair (a, b), the swapped row (b, a) with the
    flipped label counts as the same input."""
    df = df.reset_index(drop=True)
    y = np.asarray(y).copy()
    anti = (structure or {}).get("antisymmetry") or {}
    if anti.get("antisymmetric") and len(anti.get("pair") or []) == 2 and int(y.max(initial=0)) <= 1:
        a, b = anti["pair"]
        sa, sb = df[a].astype(str), df[b].astype(str)
        swap = (sa > sb).to_numpy()
        df = df.copy()
        df[a], df[b] = np.where(swap, sb, sa), np.where(swap, sa, sb)
        y = np.where(swap, 1 - y, y)
    key = _row_hash(df)
    t = pd.DataFrame({"k": key, "y": y})
    counts = t.groupby(["k", "y"]).size().unstack(fill_value=0)
    sizes = counts.sum(axis=1)
    multi = counts[sizes > 1]
    forced = int((multi.sum(axis=1) - multi.max(axis=1)).sum())
    conflicting = int((multi.gt(0).sum(axis=1) > 1).sum())
    return {"duplicate_groups": int(len(multi)), "conflicting_groups": conflicting, "forced_errors": forced}


# ----------------------------------------------------------------------------- learning curve

def learning_curve(config: dict, spec, train: pd.DataFrame, plan, metric: Metric, fracs=(0.25, 0.5, 1.0),
                   max_folds: int = 2, max_train_score_rows: int = 5000, seed: int = 0) -> dict:
    """Fit on a random fraction of each fold's training rows (first `max_folds` folds), score the fold's valid
    rows and a sample of the rows it was fitted on. Costs len(fracs) x max_folds fits."""
    from .pipelines import build
    X = train[spec.feature_cols]
    y = train[TARGET_COL].to_numpy()
    rng = np.random.default_rng(seed)
    per = {f: {"valid": [], "train": []} for f in fracs}
    t0 = time.time()
    for fi, (tr, va) in enumerate(plan.splits()):
        if fi >= max_folds:
            break
        perm = rng.permutation(tr)
        for f in fracs:
            sub = np.sort(perm[:max(2, int(round(f * len(tr))))])
            if len(np.unique(y[sub])) < 2:
                continue
            model = build(config, spec).fit(X.iloc[sub], y[sub])
            per[f]["valid"].append(metric(y[va], model.predict_proba(X.iloc[va])))
            ts = sub if len(sub) <= max_train_score_rows else np.sort(rng.choice(sub, max_train_score_rows, replace=False))
            per[f]["train"].append(metric(y[ts], model.predict_proba(X.iloc[ts])))
    points = [{"frac": f, "valid": round(float(np.mean(v["valid"])), 5) if v["valid"] else None,
               "train": round(float(np.mean(v["train"])), 5) if v["train"] else None} for f, v in per.items()]
    full, half = points[-1], (points[-2] if len(points) > 1 else None)
    out = {"points": points, "folds_used": min(max_folds, plan.n_folds), "minutes": round((time.time() - t0) / 60, 3)}
    if full["valid"] is not None and full["train"] is not None:
        out["train_valid_gap"] = round(metric.sign * (full["train"] - full["valid"]), 5)
    if half and half["valid"] is not None and full["valid"] is not None:
        out["gain_last_doubling"] = round(metric.sign * (full["valid"] - half["valid"]), 5)
        out["still_rising"] = bool(out["gain_last_doubling"] > 0.002)
    return out


# ----------------------------------------------------------------------------- entry points

def diagnose(spec, train: pd.DataFrame, oof: np.ndarray, metric: Metric, plan, decision: dict | None = None,
             structure: dict | None = None, profile: dict | None = None, cv: dict | None = None,
             learning: dict | None = None) -> dict:
    """train: the run's train frame (features + TARGET_COL), oof: the experiment's (n, k) OOF probabilities."""
    rows = np.where(~plan.holdout_mask & np.isfinite(oof).all(axis=1))[0]
    y = train[TARGET_COL].to_numpy()[rows]
    proba = oof[rows]
    pred = apply_decision(proba, decision)
    df = train.iloc[rows][[c for c in spec.feature_cols if c != spec.image_col]]
    groups = None
    if plan.groups is not None:
        groups = np.asarray(plan.groups)[rows]
    elif (structure or {}).get("entities", {}).get("groups") is not None:
        groups = np.asarray(structure["entities"]["groups"])[rows]
    acc = float((pred == y).mean())
    n_err = int((pred != y).sum())
    tables = slices(spec, df, y, proba, pred, metric, structure, profile, groups)
    nf = noise_floor(df, y, structure)
    nf["errors"] = n_err
    nf["share_of_errors"] = round(nf["forced_errors"] / n_err, 4) if n_err else 0.0
    out = {"rows": int(len(rows)), "metric": metric.name,
           "score": round(float(metric(y, proba, pred=pred)), 5), "accuracy": round(acc, 5),
           "per_class": per_class(y, pred, spec.classes), "confusions": confusions(y, pred, spec.classes),
           "calibration": calibration(y, proba), "slices": tables, "weak_slices": weak_slices(tables),
           "noise_floor": nf}
    gaps = {}
    if cv is not None and cv.get("val_score") is not None:
        gaps["cv_to_val"] = round(metric.sign * (cv["mean"] - cv["val_score"]), 5)
    if learning is not None:
        out["learning"] = learning
        if "train_valid_gap" in learning:
            gaps["train_to_valid"] = learning["train_valid_gap"]
    out["gaps"] = gaps
    return out


def diagnose_experiment(run_dir: Path, exp_id: str, learning: bool = False, max_folds: int = 2) -> dict:
    """Diagnose a finished experiment of a run; writes exps/<exp_id>/diagnostics.json."""
    from . import folds as F
    from .metrics import get_metric
    from .state import atomic_write_json
    from .task import TaskSpec

    run_dir = Path(run_dir)
    exp = run_dir / "exps" / exp_id
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    train = pd.read_parquet(run_dir / "data" / "train.parquet")
    plan = F.load(run_dir)
    metric = get_metric(spec.metric)
    rd = lambda n: json.loads((run_dir / n).read_text(encoding="utf-8")) if (run_dir / n).exists() else None  # noqa: E731
    cv = json.loads((exp / "cv.json").read_text(encoding="utf-8"))
    lc = None
    if learning:
        config = json.loads((exp / "config.json").read_text(encoding="utf-8"))
        if config.get("family") == "stack":
            lc = None  # a stack's learning curve is its members'
        else:
            from .executor import _META_KEYS
            lc = learning_curve({k: v for k, v in config.items() if k not in _META_KEYS}, spec, train, plan, metric,
                                max_folds=max_folds)
    d = diagnose(spec, train, np.load(exp / "oof.npy"), metric, plan, cv.get("decision"), rd("structure.json"),
                 rd("profile.json"), cv, lc)
    d["exp_id"] = exp_id
    atomic_write_json(exp / "diagnostics.json", d)
    return d


def digest(d: dict, max_slices: int = 6) -> str:
    """Compact text for the planner prompt."""
    lines = [f"OOF {d['metric']} {d['score']:.4f} (accuracy {d['accuracy']:.4f}) on {d['rows']} rows."]
    lines.append("Per class: " + "; ".join(f"{c['class']} recall {c['recall']:.3f} F1 {c['f1']:.3f} (n={c['support']})"
                                            for c in d["per_class"][:10]))
    if d["confusions"]:
        c = d["confusions"][0]
        lines.append(f"Top confusion: true {c['true']} -> predicted {c['pred']} ({c['count']}, "
                     f"{c['share_of_errors']:.0%} of errors).")
    cal = d["calibration"]
    lines.append(f"Calibration: ECE {cal['ece']:.3f}, Brier {cal['brier']:.3f}.")
    g = d.get("gaps") or {}
    if g:
        lines.append("Gaps: " + ", ".join(f"{k} {v:+.4f}" for k, v in g.items()) + " (positive = worse on held-out).")
    lc = d.get("learning")
    if lc:
        pts = ", ".join(f"{int(p['frac'] * 100)}%: {p['valid']}" for p in lc["points"])
        lines.append(f"Learning curve (valid): {pts}; " + ("still rising." if lc.get("still_rising") else "flat."))
    nf = d["noise_floor"]
    lines.append(f"Noise floor: {nf['forced_errors']} of {nf['errors']} errors ({nf['share_of_errors']:.1%}) come from "
                 f"{nf['conflicting_groups']} groups of identical inputs with conflicting labels.")
    ws = d["weak_slices"][:max_slices]
    if ws:
        lines.append("Weak slices (accuracy vs overall {:.3f}):".format(d["accuracy"]))
        for w in ws:
            lines.append(f"  {w['dimension']} = {w['value']}: n={w['n']}, accuracy {w['accuracy']:.3f} "
                         f"(z {w['z']:+.1f}, {w['excess_errors']:.0f} excess errors)")
    else:
        lines.append("No slice is more than 2 SE below overall accuracy.")
    return "\n".join(lines)
