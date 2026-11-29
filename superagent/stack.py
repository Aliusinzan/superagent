"""Out-of-fold stacker (module 2.12), the final step of a run.

Members are finished experiments of one run, so their out-of-fold probabilities (`oof.npy`) come from the same
fold plan. The stacker is a logistic regression on the members' logits (binary: log p1/p0; multiclass: centred
log-probabilities). Two levels of out-of-fold:
  * level 1: every member prediction the meta-learner sees for a row comes from a model that never saw that row;
  * level 2: the stack's own CV refits the meta-learner per fold on the other folds' rows only, so the stack's
    fold scores pair with the members' (and the incumbent's) fold scores for the S7 gate.
The final meta-learner is fitted on all non-holdout OOF rows (never on in-sample predictions).
Not fully nested: a member's OOF prediction for a row in fold j came from a model that saw fold k's labels, so
the level-2 score of fold k is optimistic by a second-order amount (a handful of meta weights). Recorded here.

Member selection: members are ranked by CV mean in the metric's better direction; a member is dropped when its
logits correlate above `drop_corr_above` (0.98) with an already kept member. Fewer than two kept -> no stack.
Kept only if it passes the paired-fold gate against the incumbent (default: the best member).

run_stack_experiment() writes a normal experiment folder (cv.json, oof.npy, val_proba.npy, model.pkl,
result.json), so packaging and the leaderboard treat a stack like any other. No test predictions: the packager
predicts the test set once, through the StackModel, after the model lock.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from .evaluate import TUNABLE, apply_decision, paired_gate, tune_decision
from .folds import FoldPlan
from .metrics import Metric

EPS = 1e-6
DROP_CORR_ABOVE = 0.98


def member_logits(proba: np.ndarray) -> np.ndarray:
    """(n, k) probabilities -> (n, 1) logit for binary, (n, k) centred log-probabilities for multiclass."""
    p = np.clip(np.asarray(proba, dtype=np.float64), EPS, 1.0)
    if p.shape[1] == 2:
        p1 = np.clip(p[:, 1], EPS, 1 - EPS)
        return np.log(p1 / (1 - p1)).reshape(-1, 1)
    lp = np.log(p)
    return lp - lp.mean(axis=1, keepdims=True)


def stack_features(probas: list[np.ndarray]) -> np.ndarray:
    return np.hstack([member_logits(p) for p in probas])


def _meta(C: float, seed: int = 0):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=5000, random_state=seed)


def _full_proba(meta, Z: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(Z), k))
    out[:, meta.classes_.astype(int)] = meta.predict_proba(Z)
    return out


class StackModel:
    """Fitted member models + meta-learner. predict_proba(X) runs every member, then the meta-learner.

    In an experiment folder `members` is None: the stack only names its members (exp ids), whose own model.pkl
    files hold the fitted models. Pickling copies of the members into every stack made each stack of two
    DeBERTa fine-tunes 1.7-5 GB, and a search of ~20 stacks filled a 194 GB disk (s81 headlines, ENOSPC).
    resolve() loads the members (recursively, for stacks of stacks); the packager ships the resolved model."""

    def __init__(self, members: list | None, names: list[str], meta, n_classes: int):
        self.members, self.names, self.meta, self.n_classes = members, names, meta, n_classes

    def predict_from_probas(self, probas: list[np.ndarray]) -> np.ndarray:
        return _full_proba(self.meta, stack_features(probas), self.n_classes)

    def predict_proba(self, X):
        if self.members is None:
            raise RuntimeError("stack members are references; call stack.resolve(model, run_dir) first")
        return self.predict_from_probas([m.predict_proba(X) for m in self.members])


def resolve(model, run_dir: Path, _seen: tuple = ()):
    """A stack whose members are references -> the same stack with its members' fitted models loaded from
    run_dir/exps/<id>/model.pkl (members that are stacks are resolved too). Any other model is returned as is."""
    if not isinstance(model, StackModel) or model.members is not None:
        return model
    members = []
    for name in model.names:
        if name in _seen:
            raise ValueError(f"stack member cycle through {name!r}")
        p = Path(run_dir) / "exps" / name / "model.pkl"
        if not p.exists():
            raise FileNotFoundError(f"stack member {name!r} has no model.pkl in {p.parent}")
        with open(p, "rb") as fh:  # written by this agent's own worker
            members.append(resolve(pickle.load(fh)["model"], run_dir, _seen + (name,)))
    return StackModel(members, list(model.names), model.meta, model.n_classes)


def select_members(members: list[dict], metric: Metric, drop_corr_above: float = DROP_CORR_ABOVE) -> dict:
    """members: [{"name", "oof", "mean"}]. Greedy by CV mean (better first); drop near-copies of kept members."""
    order = sorted(range(len(members)), key=lambda i: (-metric.sign * members[i]["mean"], i))
    rows = np.ones(len(members[0]["oof"]), dtype=bool)
    for m in members:
        rows &= np.isfinite(m["oof"]).all(axis=1)
    sig = {i: member_logits(members[i]["oof"][rows]).ravel() for i in order}
    kept, dropped = [], []
    for i in order:
        worst = None
        for j in kept:
            a, b = sig[i], sig[j]
            c = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 1.0
            if worst is None or c > worst[1]:
                worst = (j, c)
        if worst is not None and worst[1] > drop_corr_above:
            dropped.append({"name": members[i]["name"], "corr": round(worst[1], 5),
                            "with": members[worst[0]]["name"], "reason": f"corr > {drop_corr_above}"})
        else:
            kept.append(i)
    return {"kept": kept, "dropped": dropped}


def cross_validate_stack(oofs: list[np.ndarray], y: np.ndarray, plan: FoldPlan, metric: Metric, C: float = 1.0,
                         repeat: int = 0, tune: bool = True) -> dict:
    """Level-2 CV on the members' OOF probabilities, same folds as the members."""
    Z = stack_features(oofs)
    k = oofs[0].shape[1]
    oof = np.full((len(y), k), np.nan)
    scores = []
    for tr, va in plan.splits(repeat):
        u = np.unique(y[tr])
        if len(u) < 2:  # single-class training fold (a one-row class): predict it, as evaluate.fit_fold does
            oof[va] = 0.0
            oof[va, int(u[0])] = 1.0
        else:
            meta = _meta(C).fit(Z[tr], y[tr])
            oof[va] = _full_proba(meta, Z[va], k)
        scores.append(metric(y[va], oof[va]))
    scores = np.asarray(scores, dtype=float)
    fin = np.isfinite(scores)
    res = {"fold_scores": scores.tolist(), "mean": float(np.nanmean(scores)),
           "se": float(np.nanstd(scores, ddof=1) / np.sqrt(fin.sum())) if fin.sum() > 1 else 0.0, "oof": oof}
    mask = ~plan.holdout_mask
    if metric.name in TUNABLE and tune:
        dec = tune_decision(oof[mask], y[mask], metric)
        res["decision"] = dec
        res["mean_tuned_oof"] = float(metric(y[mask], oof[mask], pred=apply_decision(oof[mask], dec)))
    return res


def build_stack(members: list[dict], y: np.ndarray, plan: FoldPlan, metric: Metric,
                incumbent: dict | None = None, C: float = 1.0, drop_corr_above: float = DROP_CORR_ABOVE,
                y_val: np.ndarray | None = None, tune: bool = True) -> dict:
    """members: [{"name", "oof", "fold_scores", optional "val_proba", "model"}].
    incumbent: {"name", "fold_scores"}; default the best kept member. Returns the stack record; `keep` says
    whether it passed the gate. `model` (a StackModel) is set when every kept member carries a fitted model."""
    if len(members) < 2:
        raise ValueError("a stack needs at least two members")
    n = {len(m["fold_scores"]) for m in members}
    if len(n) != 1 or {len(m["oof"]) for m in members} != {len(y)}:
        raise ValueError("members do not share one fold plan (fold or row counts differ)")
    for m in members:
        f = np.asarray(m["fold_scores"], dtype=float)
        m["mean"] = float(np.nanmean(f))
    sel = select_members(members, metric, drop_corr_above)
    kept = [members[i] for i in sel["kept"]]
    out = {"members": [m["name"] for m in members], "kept": [m["name"] for m in kept], "dropped": sel["dropped"],
           "C": C, "drop_corr_above": drop_corr_above}
    if len(kept) < 2:
        return {**out, "keep": False, "reason": "fewer than two members left after the correlation filter"}
    cv = cross_validate_stack([m["oof"] for m in kept], y, plan, metric, C, tune=tune)
    inc = incumbent or {"name": kept[0]["name"], "fold_scores": kept[0]["fold_scores"]}
    gate = paired_gate(cv["fold_scores"], inc["fold_scores"], metric)
    mask = ~plan.holdout_mask
    meta = _meta(C).fit(stack_features([m["oof"][mask] for m in kept]), y[mask])
    k = kept[0]["oof"].shape[1]
    out.update(cv=cv, gate={**gate, "incumbent": inc["name"]}, keep=bool(gate["accept"]),
               reason=f"gate vs {inc['name']}: {gate['reason']}",
               weights=np.round(meta.coef_, 6).tolist(), intercept=np.round(meta.intercept_, 6).tolist())
    if all(m.get("val_proba") is not None for m in kept):
        pv = _full_proba(meta, stack_features([m["val_proba"] for m in kept]), k)
        out["val_proba"] = pv
        if y_val is not None:
            out["val_score"] = float(metric(y_val, pv, pred=apply_decision(pv, cv.get("decision"))))
    if all(m.get("model") is not None for m in kept):
        out["model"] = StackModel([m["model"] for m in kept], [m["name"] for m in kept], meta, k)
    elif all(m.get("has_model") for m in kept):  # experiment folders: members by reference (see StackModel)
        out["model"] = StackModel(None, [m["name"] for m in kept], meta, k)
    return out


# ----------------------------------------------------------------------------- as an experiment

def _load_member(run_dir: Path, exp_id: str) -> dict:
    d = Path(run_dir) / "exps" / exp_id
    if not (d / "cv.json").exists() or not (d / "oof.npy").exists():
        raise FileNotFoundError(f"stack member {exp_id!r} has no finished experiment in {d}")
    cv = json.loads((d / "cv.json").read_text(encoding="utf-8"))
    m = {"name": exp_id, "oof": np.load(d / "oof.npy"), "fold_scores": cv["fold_scores"]}
    if (d / "val_proba.npy").exists():
        m["val_proba"] = np.load(d / "val_proba.npy")
    m["has_model"] = (d / "model.pkl").exists()  # loaded only when the stack is packaged (resolve)
    return m


def run_stack_experiment(run_dir: Path, exp_id: str, config: dict) -> dict:
    """config: {"family": "stack", "members": [exp ids], "C", "drop_corr_above", optional "incumbent": exp id}.
    Runs in-process (a logistic regression on a few columns). Writes the experiment folder and result.json;
    status "ok" with cv["keep"] telling whether the stack passed the gate."""
    import pandas as pd

    from . import folds as F
    from .metrics import get_metric
    from .state import atomic_write_json
    from .task import TARGET_COL, TaskSpec

    t0 = time.time()
    run_dir = Path(run_dir)
    exp_dir = run_dir / "exps" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    for f in ("error.json", "cv.json"):
        (exp_dir / f).unlink(missing_ok=True)
    atomic_write_json(exp_dir / "config.json", config)
    result = {"exp_id": exp_id, "config": config, "attempts": [{"attempt": 0, "config": config}]}
    try:
        spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
        y = pd.read_parquet(run_dir / "data" / "train.parquet", columns=[TARGET_COL])[TARGET_COL].to_numpy()
        vp = run_dir / "data" / "val.parquet"
        y_val = pd.read_parquet(vp, columns=[TARGET_COL])[TARGET_COL].to_numpy() if vp.exists() else None
        plan = F.load(run_dir)
        metric = get_metric(spec.metric)
        members = [_load_member(run_dir, m) for m in config["members"]]
        inc = None
        if config.get("incumbent"):
            ic = json.loads((run_dir / "exps" / config["incumbent"] / "cv.json").read_text(encoding="utf-8"))
            inc = {"name": config["incumbent"], "fold_scores": ic["fold_scores"]}
        st = build_stack(members, y, plan, metric, incumbent=inc, C=float(config.get("C", 1.0)),
                         drop_corr_above=float(config.get("drop_corr_above", DROP_CORR_ABOVE)), y_val=y_val,
                         tune=config.get("threshold", "auto") != "off")
        if "cv" not in st:
            raise ValueError(st["reason"])
        cv = st["cv"]
        np.save(exp_dir / "oof.npy", cv.pop("oof"))
        if "val_proba" in st:
            np.save(exp_dir / "val_proba.npy", st.pop("val_proba"))
        if "model" in st:
            with open(exp_dir / "model.pkl", "wb") as fh:
                pickle.dump({"config": config, "model": st.pop("model"), "decision": cv.get("decision")}, fh)
        cv_rec = {**cv, "metric": metric.name, "val_score": st.pop("val_score", None),
                  "stack": {k: v for k, v in st.items() if k != "cv"}, "keep": st["keep"]}
        atomic_write_json(exp_dir / "cv.json", cv_rec)
        result.update(status="ok", cv=cv_rec)
    except Exception as e:  # noqa: BLE001 - recorded like a failed worker
        err = {"kind": "error", "type": type(e).__name__, "message": str(e)[:2000]}
        atomic_write_json(exp_dir / "error.json", err)
        result.update(status="failed:error", error=err)
    result["minutes"] = round((time.time() - t0) / 60, 3)
    result["attempts"][0]["status"] = result["status"]
    atomic_write_json(exp_dir / "result.json", result)
    return result
