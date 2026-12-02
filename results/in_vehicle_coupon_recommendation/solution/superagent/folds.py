"""Split-mirroring folds, holdout and the data-split contract (module 1.7).

Rule: internal validation must look like the real train -> test relationship.
  * If the given validation split shares (almost) no entities with train, entities are unseen at
    test time too, so folds are GROUPED by entity (no group in two folds).
  * Otherwise folds are stratified random.
The internal holdout (10%, 15% under 5k rows) is carved first with the same scheme and is never
seen by experiments or the planner; it is used once, at final selection.

Data-split contract:
  train   : fit (through folds), select (through folds), final refit
  val     : pool_val=False: selection only (a fixed extra score), never fitted
            pool_val=True (TA, 2026-11-19; config.yaml `pool_val`): appended to train at seal time, so it is
            fitted and selected through the folds, may land in the holdout, and joins the final refit
  holdout : carved from the data allowed for fitting; nothing until the final check; then in the final refit
  test    : predicted once, after the model lock
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HOLDOUT = -1
OVERLAP_UNSEEN = 0.10    # val rows sharing an entity with train below this -> entities are unseen
MIN_FOLD_ROWS = 2        # a tiny class keeps at least this many rows out of the holdout (2 folds need 2)


@dataclass
class FoldPlan:
    scheme: str                       # "grouped" | "stratified"
    reason: str
    n_folds: int
    seeds: list[int]
    fold_of: np.ndarray               # (n_repeats, n_train) ints; HOLDOUT for holdout rows
    groups: np.ndarray | None = None
    group_source: str | None = None
    pool_val: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def holdout_mask(self) -> np.ndarray:
        return self.fold_of[0] == HOLDOUT

    def splits(self, repeat: int = 0):
        """Yield (train_idx, valid_idx) over non-holdout rows."""
        f = self.fold_of[repeat]
        for k in range(self.n_folds):
            yield np.where((f != k) & (f != HOLDOUT))[0], np.where(f == k)[0]

    def summary(self) -> dict:
        f = self.fold_of[0]
        return {"scheme": self.scheme, "reason": self.reason, "n_folds": self.n_folds, "seeds": self.seeds,
                "n_repeats": int(self.fold_of.shape[0]), "holdout_rows": int((f == HOLDOUT).sum()),
                "fold_sizes": [int((f == k).sum()) for k in range(self.n_folds)],
                "group_source": self.group_source, "n_groups": None if self.groups is None else int(len(np.unique(self.groups))),
                "pool_val": self.pool_val, "notes": self.notes}


def choose_groups(structure: dict, n_rows: int) -> tuple[np.ndarray | None, str | None, str]:
    ent = structure.get("entities", {}) or {}
    cands = ent.get("candidates", [])
    pc = next((c for c in cands if c["kind"] == "pair_components"), None)
    if pc is not None and ent.get("groups") is not None:
        ov = pc.get("val_row_overlap")
        src = ent.get("group_source", "pair_components")
        extra = f" ({ent['note']})" if ent.get("note") else ""
        if ov is None:
            if pc["recurring_values"] > 0:
                return np.asarray(ent["groups"]), src, \
                    "no validation split to compare; pair members recur, so grouped (conservative)" + extra
        elif ov < OVERLAP_UNSEEN:
            return np.asarray(ent["groups"]), src, \
                f"val shares {ov:.1%} of rows' entities with train (< {OVERLAP_UNSEEN:.0%}): entities unseen at test time" + extra
    return None, None, (f"val shares {ent.get('val_rows_seen_in_train', 'n/a')} of full rows with train; "
                        "no recurring entity that is unseen in val: stratified random folds")


def _small_class_holdout(y: np.ndarray, holdout_frac: float, seed: int) -> np.ndarray:
    """Stratified holdout for data with tiny classes: each class gives round(count * frac) rows, but always
    leaves MIN_FOLD_ROWS rows for the folds (a class of 1-2 rows never enters the holdout), so every class
    stays learnable in CV. Unstratified draws could take a 2-row class's only fold partner (audit 2026-11-23)."""
    rng = np.random.default_rng(seed)
    ho = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        take = min(int(round(len(idx) * holdout_frac)), max(0, len(idx) - MIN_FOLD_ROWS))
        if take > 0:
            ho.append(rng.choice(idx, size=take, replace=False))
    return np.sort(np.concatenate(ho)) if ho else np.array([], dtype=int)


def make_folds(y: np.ndarray, structure: dict, n_folds: int = 5, seeds: list[int] | None = None,
               holdout_frac: float | None = None, n_repeats: int = 1, pool_val: bool = False) -> FoldPlan:
    """y covers every row allowed for fitting (train, plus val when pool_val). pool_val only records the fact."""
    y = np.asarray(y).astype(int)
    n = len(y)
    seeds = list(seeds or [42])
    base = seeds[0]
    if holdout_frac is None:
        holdout_frac = 0.15 if n < 5000 else 0.10
    groups, gsrc, reason = choose_groups(structure, n)
    if groups is not None and len(groups) != n:  # e.g. train-only groups with val pooled in (structure.py)
        raise ValueError(f"entity groups cover {len(groups)} rows but there are {n} labelled rows to fold")
    min_class = int(np.unique(y, return_counts=True)[1].min())   # present classes only
    notes = []

    # --- holdout, carved with the same scheme
    n_ho_splits = max(2, int(round(1 / holdout_frac)))
    if groups is not None:
        ho = next(StratifiedGroupKFold(n_ho_splits, shuffle=True, random_state=base).split(np.zeros(n), y, groups))[1]
    else:
        if min_class >= n_ho_splits:
            ho = next(StratifiedKFold(n_ho_splits, shuffle=True, random_state=base).split(np.zeros(n), y))[1]
        else:
            ho = _small_class_holdout(y, holdout_frac, base)
            notes.append(f"holdout drawn per class (a class is too small); classes keep >= {MIN_FOLD_ROWS} rows "
                         "for the folds")
    rest = np.setdiff1d(np.arange(n), ho)

    # rare classes: never ask for more folds than the smallest class left for the folds allows
    min_rest = int(np.unique(y[rest], return_counts=True)[1].min()) if len(rest) else 0
    k = max(2, min(n_folds, min_rest))
    if k != n_folds:
        notes.insert(0, f"n_folds reduced to {k}: smallest class has {min_rest} rows outside the holdout")
    if min_rest < 2:
        notes.append("a class has one row: the fold that validates it trains without it "
                     "(single-class fits predict a constant, evaluate.fit_fold)")

    fold_of = np.full((n_repeats, n), HOLDOUT, dtype=int)
    for r in range(n_repeats):
        seed = base + r
        if groups is not None:
            sp = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(rest)), y[rest], groups[rest])
        else:
            sp = StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(rest)), y[rest])
        for fi, (_, va) in enumerate(sp):
            fold_of[r, rest[va]] = fi
    return FoldPlan(scheme="grouped" if groups is not None else "stratified", reason=reason, n_folds=k,
                    seeds=[base + r for r in range(n_repeats)], fold_of=fold_of, groups=groups,
                    group_source=gsrc, pool_val=pool_val, notes=notes)


def check_contract(plan: FoldPlan) -> list[str]:
    """Problems with a fold plan (empty = valid). Run as a unit test and at runtime."""
    problems = []
    if plan.groups is not None and len(plan.groups) != plan.fold_of.shape[1]:
        return ["groups do not cover every fold row"]
    ho = plan.holdout_mask
    for r in range(plan.fold_of.shape[0]):
        if not np.array_equal(plan.fold_of[r] == HOLDOUT, ho):
            problems.append(f"repeat {r} has a different holdout")
        for tr, va in plan.splits(r):
            if ho[tr].any() or ho[va].any():
                problems.append("holdout row inside a fold")
            if len(np.intersect1d(tr, va)):
                problems.append("row in both train and valid of a fold")
            if plan.groups is not None and len(np.intersect1d(plan.groups[tr], plan.groups[va])):
                problems.append("a group appears on both sides of a fold")
    if plan.groups is not None and len(np.intersect1d(plan.groups[ho], plan.groups[~ho])):
        problems.append("a group is split between holdout and folds")
    return sorted(set(problems))


def save(plan: FoldPlan, run_dir) -> dict:
    from pathlib import Path
    from .state import atomic_write_json
    run_dir = Path(run_dir)
    np.save(run_dir / "folds.npy", plan.fold_of)
    if plan.groups is not None:
        np.save(run_dir / "groups.npy", plan.groups)
    s = plan.summary()
    atomic_write_json(run_dir / "folds.json", s)
    return s


def load(run_dir) -> FoldPlan:
    import json
    from pathlib import Path
    run_dir = Path(run_dir)
    s = json.loads((run_dir / "folds.json").read_text(encoding="utf-8"))
    g = run_dir / "groups.npy"
    return FoldPlan(scheme=s["scheme"], reason=s["reason"], n_folds=s["n_folds"], seeds=s["seeds"],
                    fold_of=np.load(run_dir / "folds.npy"), groups=np.load(g) if g.exists() else None,
                    group_source=s["group_source"], pool_val=s["pool_val"], notes=s["notes"])
