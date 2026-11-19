"""Metric-specific post-processing (module 4.3, part of the whitelist mode S3).

Two steps, both after the search, both judged by the S7 paired gate:

  1. Seed averaging. The incumbent's config with `seed_avg: n` (n copies, probabilities averaged;
     pipelines.SeedAveraged) runs as one experiment through the planner loop (own folder `postprocess/`, exps
     `qNN`, hyps `hqNN`), so it enters selection only when the gate confirms it against the incumbent. Skipped
     when the config is deterministic for its seed (linear models, LightGBM / XGBoost without row or column
     subsampling) or the incumbent is a stack.
  2. Decision rule, for label metrics only (evaluate.TUNABLE). Candidates, all fitted on OOF predictions:
       argmax     the raw model
       tuned      evaluate.tune_decision: a probability threshold (binary) or per-class weights (multiclass)
       prior      prior correction: predicted class frequencies matched to the training prior
                  (kappa and MCC only; they reward a prediction distribution close to the label distribution)
     Each candidate is scored by cross-fitting: for every fold, the rule is fitted on the OOF rows of the other
     folds and scored on that fold, so the reported gain is never measured on the rows it was tuned on.
     The best candidate whose cross-fitted fold scores pass the paired gate against argmax is applied (refitted
     on all non-holdout OOF rows); if none passes, argmax is applied. The test set is never used.
     Applied to every selection candidate (floor + confirmed experiments): OOF only, no refits.
     The experiment's cv.json `decision`, model.pkl and test_label_idx.npy are rewritten together
     (`decision_before` keeps the old rule); `postprocess.json` in the experiment folder is written last and
     marks the step done (a resume recomputes from oof.npy and gets the same answer).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from .evaluate import TUNABLE, apply_decision, paired_gate, tune_decision
from .ladder import LadderProposer
from .state import atomic_write_json

PRIOR_METRICS = {"mcc", "cohen_kappa", "quadratic_kappa"}
SUBDIR = "postprocess"
EXP_PREFIX = "q"
HYP_PREFIX = "hq"
STOCHASTIC = {"finetune_text", "finetune_image", "image_cnn"}


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ----------------------------------------------------------------------------- decision rules

def prior_decision(proba: np.ndarray, prior: np.ndarray, iters: int = 200) -> dict | None:
    """Rule whose predicted class frequencies on `proba` match `prior`."""
    k = proba.shape[1]
    if k == 2:
        t = float(np.clip(np.quantile(proba[:, 1], 1.0 - prior[1]), 0.01, 0.99))
        return {"type": "threshold", "t": t}
    w = np.ones(k)
    best_w, best_d = w.copy(), np.inf
    for _ in range(iters):
        freq = np.bincount((proba * w).argmax(1), minlength=k) / len(proba)
        d = float(np.abs(freq - prior).sum())
        if d < best_d:
            best_w, best_d = w.copy(), d
        if d < 1e-3:
            break
        w = w * (np.maximum(prior, 1e-6) / np.maximum(freq, 1e-6)) ** 0.3
        w = w / w.mean()
    return None if np.allclose(best_w, 1) else {"type": "class_weights", "w": best_w.tolist()}


def candidate_names(metric) -> list[str]:
    if metric.name not in TUNABLE:
        return []
    return ["argmax", "tuned"] + (["prior"] if metric.name in PRIOR_METRICS else [])


def fit_rule(name: str, proba: np.ndarray, y: np.ndarray, metric, k: int) -> dict | None:
    if name == "argmax":
        return None
    if name == "tuned":
        d = tune_decision(proba, y, metric)
        return None if d is None else {kk: v for kk, v in d.items() if kk != "oof_gain"}
    if name == "prior":
        return prior_decision(proba, np.bincount(y, minlength=k) / len(y))
    raise ValueError(f"unknown decision rule {name!r}")


def cross_fit(name: str, oof: np.ndarray, y: np.ndarray, folds: list[np.ndarray], metric) -> list[float]:
    """Per-fold score of rule `name` fitted on the other folds' OOF rows."""
    k = oof.shape[1]
    out = []
    for i, va in enumerate(folds):
        tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
        tr = tr[np.isfinite(oof[tr]).all(1)]
        rule = fit_rule(name, oof[tr], y[tr], metric, k)
        out.append(float(metric(y[va], oof[va], pred=apply_decision(oof[va], rule))))
    return out


def choose_rule(oof: np.ndarray, y: np.ndarray, folds: list[np.ndarray], mask: np.ndarray, metric) -> dict:
    names = candidate_names(metric)
    if not names:
        return {"skipped": f"metric {metric.name} has no decision rule"}
    raw = cross_fit("argmax", oof, y, folds, metric)
    cands = {"argmax": {"fold_scores": raw, "mean": float(np.mean(raw))}}
    best = "argmax"
    for n in names[1:]:
        fs = cross_fit(n, oof, y, folds, metric)
        g = paired_gate(fs, raw, metric)
        cands[n] = {"fold_scores": fs, "mean": float(np.mean(fs)), "gate": g}
        if g["accept"] and metric.better(cands[n]["mean"], cands[best]["mean"]):
            best = n
    rows = np.where(mask & np.isfinite(oof).all(1))[0]
    rule = fit_rule(best, oof[rows], y[rows], metric, oof.shape[1])
    return {"metric": metric.name, "candidates": cands, "chosen": best if rule is not None else "argmax",
            "decision": rule, "gain_cross_fit": float(metric.sign * (cands[best]["mean"] - cands["argmax"]["mean"]))}


# ----------------------------------------------------------------------------- applying a rule to an experiment

def postprocess_exp(run_dir: Path, exp_id: str) -> dict:
    """Choose and apply the decision rule of one finished experiment (idempotent; see module doc)."""
    import pandas as pd

    from . import folds as F
    from .metrics import get_metric
    from .task import TARGET_COL, TaskSpec
    run_dir = Path(run_dir)
    d = run_dir / "exps" / exp_id
    done = _read(d / "postprocess.json")
    if done is not None:
        return done
    cv = _read(d / "cv.json")
    if cv is None or not (d / "oof.npy").exists():
        return {"exp_id": exp_id, "skipped": "no finished experiment"}
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    metric = get_metric(spec.metric)
    if metric.name not in TUNABLE:
        return {"exp_id": exp_id, "skipped": f"metric {metric.name} has no decision rule"}
    y =pd.read_parquet(run_dir / "data" / "train.parquet", columns=[TARGET_COL])[TARGET_COL].to_numpy().astype(int)
    oof = np.load(d / "oof.npy")
    plan = F.load(run_dir)
    folds = [va for _, va in plan.splits(0)]
    mask = ~plan.holdout_mask
    rec = {"exp_id": exp_id, **choose_rule(oof, y, folds, mask, metric)}
    before = cv.get("decision_before", cv.get("decision"))
    rule = rec["decision"]
    rec["decision_before"] = before

    with open(d / "model.pkl", "rb") as fh:  # this agent's own experiment file
        bundle = pickle.load(fh)
    bundle["decision"] = rule
    with open(d / "model.pkl", "wb") as fh:
        pickle.dump(bundle, fh)
    if (d / "test_pred.npy").exists():
        np.save(d / "test_label_idx.npy", apply_decision(np.load(d / "test_pred.npy"), rule))
    rows = np.where(mask & np.isfinite(oof).all(1))[0]
    cv.update(decision=rule, decision_before=before,
              mean_tuned_oof=float(metric(y[rows], oof[rows], pred=apply_decision(oof[rows], rule))),
              postprocess={"chosen": rec["chosen"], "gain_cross_fit": rec["gain_cross_fit"]})
    if (d / "val_proba.npy").exists() and (run_dir / "data" / "val.parquet").exists():
        yv = pd.read_parquet(run_dir / "data" / "val.parquet", columns=[TARGET_COL])[TARGET_COL].to_numpy()
        pv = np.load(d / "val_proba.npy")
        cv.setdefault("val_score_before", cv.get("val_score"))
        cv["val_score"] = float(metric(yv.astype(int), pv, pred=apply_decision(pv, rule)))
        rec["val_score_before"], rec["val_score"] = cv["val_score_before"], cv["val_score"]
    atomic_write_json(d / "cv.json", cv)
    atomic_write_json(d / "postprocess.json", rec)  # last: marks the step done
    return rec


# ----------------------------------------------------------------------------- seed averaging

def seed_sensitive(cfg: dict) -> bool:
    fam = cfg.get("family")
    if fam in STOCHASTIC:
        return True
    if fam in ("gbdt", "mixed_gbdt"):
        return (cfg.get("backend") == "catboost" or float(cfg.get("subsample", 1.0)) < 1.0
                or float(cfg.get("colsample_bytree", 1.0)) < 1.0)
    if fam == "pairwise":
        return seed_sensitive(cfg.get("base") or {})
    return False


def seed_avg_config(run_dir: Path, exp_id: str, n: int) -> tuple[dict | None, str]:
    res = _read(Path(run_dir) / "exps" / exp_id / "result.json") or {}
    cfg = {k: v for k, v in (res.get("config") or {}).items() if k not in ("plugin", "screen", "name", "hypothesis")}
    if not cfg:
        return None, f"no config for {exp_id}"
    if cfg.get("family") == "stack":
        return None, "incumbent is a stack"
    if cfg.get("generated"):
        return None, "incumbent is a generated config"
    if int(cfg.get("seed_avg", 1)) > 1:
        return None, "incumbent is already seed-averaged"
    if not seed_sensitive(cfg):
        return None, f"{cfg.get('family')} config is deterministic for its seed"
    return {**cfg, "seed_avg": int(n), "name": f"seed_avg{n}_{exp_id}"}, "ok"


class FixedProposer(LadderProposer):
    """Proposes its rungs once each, then stops (no stack)."""

    def __init__(self, run_dir: Path, rungs: list[dict], metric_sign: float, subdir: str = SUBDIR):
        super().__init__(run_dir, rungs, metric_sign, subdir=subdir)

    def next_config(self) -> dict | None:
        for r in self.rungs:
            if r["name"] not in self.used:
                return r
        return None


def run_postprocess(run_dir: Path, *, incumbent: str, t_budget_min: float, t_start: float, timeout_s: float,
                    seed_avg: int = 3, floor_exp: str = "floor", hw: dict | None = None,
                    switches: dict | None = None) -> dict:
    """Seed averaging of the incumbent (gated), then the decision rule of every selection candidate."""
    from .metrics import get_metric
    from .planner import Planner
    from .selection import candidates
    from .task import TaskSpec
    run_dir = Path(run_dir)
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    metric = get_metric(spec.metric)
    out: dict = {"incumbent_before": incumbent, "seed_avg": None, "decisions": {}}
    cfg, why = seed_avg_config(run_dir, incumbent, seed_avg) if seed_avg > 1 else (None, "seed_avg off")
    if cfg is None:
        out["seed_avg"] = {"skipped": why}
    else:
        prop = FixedProposer(run_dir, [cfg], metric.sign)
        pl = Planner(run_dir, prop, incumbent=incumbent, t_budget_min=t_budget_min, t_start=t_start,
                     max_rounds=2, diagnostics=False, timeout_s=timeout_s, slots=("A",), max_rejections=10_000,
                     max_empty_rounds=10_000, subdir=SUBDIR, exp_prefix=EXP_PREFIX, hyp_prefix=HYP_PREFIX, hw=hw,
                     switches=switches)
        pl.source = "postprocess"
        prop.planner = pl
        s = pl.run()
        hs = s.get("hypotheses") or []
        out["seed_avg"] = {"config": cfg["name"], "stop_reason": s.get("stop_reason"),
                           "status": [h.get("status") for h in hs], "failed": [f.get("reason") for f in pl.failed]}
        incumbent = s["incumbent"]
    out["incumbent"] = incumbent
    for c in candidates(run_dir, floor_exp):
        r = postprocess_exp(run_dir, c["name"])
        out["decisions"][c["name"]] = {k: r.get(k) for k in ("chosen", "gain_cross_fit", "skipped")}
    return out
