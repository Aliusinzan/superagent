"""Final selection (S13 wiring of the S7 rules): which experiment gets packaged.

Candidates: the floor plus every experiment whose hypothesis was `confirmed` by the paired gate (LLM planner or
default ladder). A stack is a candidate only if its own gate kept it. Among the candidates, `pick_final` takes the
simplest within one SE of the best (fold scores on the non-holdout folds). If the pick is not the floor, the
internal holdout is used once: the pick and the floor are refitted on the non-holdout train rows and scored on the
holdout rows, and `holdout_check` falls back to the floor on a drop beyond two SE when the floor does at least as
well there. If the holdout check itself fails to run, the pick is kept (it already passed the gate) and the error
is recorded. Result: `<run_dir>/selection.json`.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from .evaluate import apply_decision, bootstrap_se, holdout_check, pick_final
from .state import atomic_write_json

_META_KEYS = {"plugin"}


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def candidates(run_dir: Path, floor_exp: str = "floor") -> list[dict]:
    from .planner import hypotheses
    run_dir = Path(run_dir)
    ids = [floor_exp] + [h["exp_id"] for h in hypotheses(run_dir) if h.get("status") == "confirmed"]
    out = []
    for e in dict.fromkeys(ids):
        d = run_dir / "exps" / e
        res, cv = _read(d / "result.json"), _read(d / "cv.json")
        if not res or res.get("status") != "ok" or not cv or not (d / "model.pkl").exists():
            continue
        if cv.get("keep") is False:  # a stack its own gate rejected
            continue
        out.append({"name": e, "config": res["config"], "fold_scores": cv["fold_scores"],
                    "cv_mean": float(cv["mean"]), "cv_se": float(cv["se"]), "decision": cv.get("decision")})
    return out


def _holdout_proba(run_dir: Path, exp_id: str, spec, train, plan) -> np.ndarray:
    """Probabilities on the holdout rows from a model that never saw them."""
    from .pipelines import build
    from .task import TARGET_COL
    d = Path(run_dir) / "exps" / exp_id
    cfg = _read(d / "result.json")["config"]
    ho = plan.holdout_mask
    if cfg.get("family") == "stack":
        kept = _read(d / "cv.json")["stack"]["kept"]
        probas = [_holdout_proba(run_dir, m, spec, train, plan) for m in kept]
        with open(d / "model.pkl", "rb") as fh:  # written by this agent's own stacker
            model = pickle.load(fh)["model"]
        return model.predict_from_probas(probas)
    X = train[spec.feature_cols]
    y = train[TARGET_COL].to_numpy()
    model = build({k: v for k, v in cfg.items() if k not in _META_KEYS}, spec)
    model.fit(X.iloc[np.where(~ho)[0]], y[~ho])
    return model.predict_proba(X.iloc[np.where(ho)[0]])


def holdout_score(run_dir: Path, cand: dict, spec, train, plan, metric) -> dict:
    from .task import TARGET_COL
    y = train[TARGET_COL].to_numpy()[plan.holdout_mask]
    p = _holdout_proba(run_dir, cand["name"], spec, train, plan)
    return {"name": cand["name"], "cv_mean": cand["cv_mean"], "cv_se": cand["cv_se"],
            "holdout": float(metric(y, p, pred=apply_decision(p, cand["decision"]))),
            "holdout_se": bootstrap_se(y, p, metric, cand["decision"])}


def final_selection(run_dir: Path, floor_exp: str = "floor") -> dict:
    import pandas as pd

    from . import folds as F
    from .metrics import get_metric
    from .task import TaskSpec

    run_dir = Path(run_dir)
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    metric = get_metric(spec.metric)
    cands = candidates(run_dir, floor_exp)
    if not cands or cands[0]["name"] != floor_exp:
        raise RuntimeError(f"the floor experiment {floor_exp!r} is not packageable")
    pf = pick_final(cands, metric)
    pick = cands[pf["pick"]]
    out = {"candidates": [{k: c[k] for k in ("name", "cv_mean", "cv_se")} | {"family": c["config"].get("family")}
                          for c in cands],
           "pick_final": {k: pf[k] for k in ("pick_name", "best_name", "band", "reason")},
           "pick": pick["name"], "final": pick["name"], "holdout": None}
    if pick["name"] != floor_exp:
        try:
            plan = F.load(run_dir)
            if not plan.holdout_mask.any():
                raise ValueError("the fold plan has no holdout rows")
            train = pd.read_parquet(run_dir / "data" / "train.parquet")
            hp = holdout_score(run_dir, pick, spec, train, plan, metric)
            hf = holdout_score(run_dir, cands[0], spec, train, plan, metric)
            chk = holdout_check(hp, hf, metric)
            out["holdout"] = {**chk, "pick_holdout_se": hp["holdout_se"], "floor_holdout_se": hf["holdout_se"]}
            out["final"] = chk["final"]
        except Exception as e:  # noqa: BLE001 - the pick passed the gate; a broken guard must not lose it
            out["holdout"] = {"error": f"{type(e).__name__}: {str(e)[:500]}", "fallback": False,
                              "reason": "holdout check could not run; gate-confirmed pick kept"}
    atomic_write_json(run_dir / "selection.json", out)
    return out
