"""Portfolio, halving and stacking (module 4.4, strategy S5, ablation arm 8): `superagent run --strategy portfolio`.

The arm answers "does adaptive search beat a fixed, well-chosen portfolio under the same budget?".

  1. Screen. The six fixed pipelines of the floor's route (`portfolio.yaml`; the route comes from data structure
     and modality via the floor, never from task identity) each pass `menu.admit` and run on a subsample of the
     training rows, scored on the first three folds of the run's own fold plan (grouped folds stay grouped, the
     holdout is never touched). Screens run in the executor's sandbox like any experiment, but in
     `<run>/screen/<id>/`, so they never enter the leaderboard, the duplicate check or selection.
     Halving share: 25% of the rows, or 50% when the floor's learning curve is steep (validation gain from 50%
     to 100% of the rows >= `screen.steep_gain`); never fewer than `screen.min_rows` rows.
  2. Prune. Keep the best screened pipeline of each role (one linear, one tree, one neural where possible), then
     fill up to `keep` (3) by screen score.
  3. Full data. The kept pipelines run on all rows with the run's five folds, through the same planner loop as
     the ladder (admit, duplicate and time checks, `hypotheses.jsonl`, S7 paired gate against the incumbent).
  4. Stack. One `stack` experiment over the full-data members that finished (the Tier 2 stacker, unchanged),
     gated like any other. Final selection (selection.py) is unchanged.

LLM calls: none. The spec allows three (prune, continue, report); this build makes the prune and continue
decisions with the fixed rules above, so the arm stays LLM-free and repeatable. Time: screens and the full stage
share the run's budget and stop at the planner's 80% line; a screen or rung estimated past the minutes left is
skipped. Resume: a screen with a result.json is not re-run; the full stage resumes like the ladder.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .ladder import LadderProposer

PORTFOLIO_YAML = Path(__file__).resolve().parents[1] / "portfolio.yaml"
SUBDIR = "planner_portfolio"
SCREEN_DIR = "screen"
EXP_PREFIX = "o"
HYP_PREFIX = "ho"
ROLES = ("linear", "tree", "neural")
STACK_NAME = "portfolio_stack"


def load_portfolio(path: Path | None = None) -> dict:
    import yaml
    return yaml.safe_load(Path(path or PORTFOLIO_YAML).read_text(encoding="utf-8")) or {}


def route_of(floor_cfg: dict) -> str:
    fam = floor_cfg.get("family")
    return "image" if fam in ("image_cnn", "embed_image") else str(fam)


def _subst(obj, a, b):
    if isinstance(obj, dict):
        return {k: _subst(v, a, b) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_subst(v, a, b) for v in obj]
    return {"$a": a, "$b": b}.get(obj, obj) if isinstance(obj, str) else obj


def entries(floor_cfg: dict, pf: dict) -> list[dict]:
    """The route's entries with pair columns filled in; [] for a route the portfolio does not cover."""
    out = []
    for e in (pf.get("routes") or {}).get(route_of(floor_cfg)) or []:
        if e.get("role") not in ROLES:
            raise ValueError(f"portfolio entry {e.get('name')!r}: role must be one of {ROLES}")
        cfg = _subst(dict(e["config"]), floor_cfg.get("a"), floor_cfg.get("b"))
        out.append({"name": e["name"], "role": e["role"], "config": cfg})
    return out


# ----------------------------------------------------------------------------- screening (runs in the worker)

def screen_rows(y: np.ndarray, plan, frac: float, seed: int = 0) -> np.ndarray:
    """Sorted row indices of a `frac` subsample of the non-holdout rows: whole groups when the plan is grouped,
    else per class (every class keeps at least two rows when it has them)."""
    rng = np.random.default_rng(seed)
    rows = np.where(~plan.holdout_mask)[0]
    if frac >= 1.0:
        return rows
    target = int(round(frac * len(rows)))
    if plan.groups is not None:
        g = np.asarray(plan.groups)[rows]
        uniq = np.unique(g)
        picked, n = [], 0
        sizes = {k: int(c) for k, c in zip(*np.unique(g, return_counts=True))}
        for k in rng.permutation(uniq):
            if n >= target:
                break
            picked.append(k)
            n += sizes[k]
        return np.sort(rows[np.isin(g, picked)])
    out = []
    yr = y[rows]
    for c in np.unique(yr):
        rc = rows[yr == c]
        k = min(len(rc), max(2, int(round(frac * len(rc)))))
        out.append(rng.choice(rc, k, replace=False))
    return np.sort(np.concatenate(out))


def screen_cv(config: dict, spec, train, plan, metric, screen: dict) -> dict:
    """Score `config` on the screen subsample: fit on the subsample rows outside fold k, score its rows in fold k,
    for the first `screen['folds']` folds of the run's plan. No decision tuning, no val fit, no test predictions."""
    from .evaluate import cross_validate
    from .folds import FoldPlan
    from .task import TARGET_COL
    idx = screen_rows(train[TARGET_COL].to_numpy(), plan, float(screen["frac"]), int(screen.get("seed", 0)))
    sub = train.iloc[idx].reset_index(drop=True)
    sp = FoldPlan(scheme=plan.scheme, reason="portfolio screen", n_folds=min(int(screen["folds"]), plan.n_folds),
                  seeds=list(plan.seeds), fold_of=plan.fold_of[:1, idx],
                  groups=None if plan.groups is None else np.asarray(plan.groups)[idx])
    res = cross_validate({**config, "threshold": "off"}, spec, sub, None, sp, metric)
    res.pop("oof", None)
    res["rows"] = int(len(idx))
    return res


# ----------------------------------------------------------------------------- prune

def prune(screens: list[dict], keep: int, sign: float) -> list[dict]:
    """Best screened entry of each role first, then the best of the rest up to `keep`; ordered by screen score."""
    ok = sorted((s for s in screens if s.get("status") == "ok" and s.get("mean") is not None),
                key=lambda s: (-sign * s["mean"], s["name"]))
    chosen = []
    for role in ROLES:
        best = next((s for s in ok if s["role"] == role), None)
        if best is not None:
            chosen.append(best)
    chosen = sorted(chosen, key=ok.index)[:keep]
    for s in ok:
        if len(chosen) >= keep:
            break
        if s not in chosen:
            chosen.append(s)
    return sorted(chosen, key=ok.index)


# ----------------------------------------------------------------------------- full-data stage

class PortfolioProposer(LadderProposer):
    """The ladder's proposer over the kept pipelines; its stack takes exactly the kept members that finished."""

    def __init__(self, run_dir: Path, rungs: list[dict], metric_sign: float):
        super().__init__(run_dir, rungs, metric_sign, subdir=SUBDIR)

    def next_config(self) -> dict | None:
        for r in self.rungs:
            if r["name"] not in self.used:
                return r
        if STACK_NAME in self.used:
            return None
        from .planner import normalised_keys
        fin = {e for e, _ in self._finished()}
        cfgs = {}
        for e in fin:
            try:
                cfgs[e] = json.loads((self.run_dir / "exps" / e / "config.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
        members = set()
        for r in self.rungs:
            # its own run, else the experiment it duplicates (e.g. a kept pipeline equal to the floor's config)
            own = [e for e, c in cfgs.items() if c.get("name") == r["name"]]
            keys = normalised_keys(r)
            same = own or sorted(e for e, c in cfgs.items() if keys & normalised_keys(c))
            if same:
                members.add(same[0])
        members = sorted(members)
        if len(members) < 2:
            return None
        cfg = {"family": "stack", "members": members, "name": STACK_NAME}
        inc = getattr(self.planner, "incumbent", None)
        if inc in members:
            cfg["incumbent"] = inc
        return cfg


class Portfolio:
    def __init__(self, run_dir: Path, floor_cfg: dict, *, incumbent: str, t_budget_min: float, t_start: float,
                 timeout_s: float, seed: int = 42, hw: dict | None = None, switches: dict | None = None,
                 clock=time.time, pf: dict | None = None, floor_exp: str = "floor"):
        from .metrics import get_metric
        from .task import TaskSpec
        self.run_dir = Path(run_dir)
        self.floor_cfg, self.incumbent, self.floor_exp = floor_cfg, incumbent, floor_exp
        self.t_budget_min, self.t_start, self.timeout_s = float(t_budget_min), float(t_start), float(timeout_s)
        self.seed, self.hw, self.switches, self.clock = int(seed), hw, switches, clock
        self.pf = pf if pf is not None else load_portfolio()
        self.scfg = {"folds": 3, "frac": 0.25, "frac_steep": 0.5, "steep_gain": 0.01, "min_rows": 1500,
                     **(self.pf.get("screen") or {})}
        self.spec = TaskSpec.from_json((self.run_dir / "spec.json").read_text(encoding="utf-8"))
        self.metric = get_metric(self.spec.metric)
        self.dir = self.run_dir / SUBDIR
        self.dir.mkdir(parents=True, exist_ok=True)

    def _read(self, name: str):
        p = self.run_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _save(self, rec: dict) -> None:
        from .state import atomic_write_json
        atomic_write_json(self.dir / "portfolio.json", rec)

    def minutes_left(self) -> float:
        from .planner import TIME_FRACTION
        return TIME_FRACTION * self.t_budget_min - (self.clock() - self.t_start) / 60.0

    # ---- halving share ----------------------------------------------------------------------
    def fraction(self) -> dict:
        """Screen share from the floor's learning curve (2 folds, 50% and 100% of the rows); 25% when it fails."""
        import pandas as pd

        from . import folds as F
        from .diagnostics import learning_curve
        from .executor import _META_KEYS
        n = int((~F.load(self.run_dir).holdout_mask).sum())
        info: dict = {"rows": n}
        try:
            fcfg = (self._read(f"exps/{self.floor_exp}/result.json") or {}).get("config") or self.floor_cfg
            train = pd.read_parquet(self.run_dir / "data" / "train.parquet")
            lc = learning_curve({k: v for k, v in fcfg.items() if k not in _META_KEYS}, self.spec, train,
                                F.load(self.run_dir), self.metric, fracs=(0.5, 1.0), max_folds=2,
                                seed=self.seed)
            info["gain_last_doubling"] = lc.get("gain_last_doubling")
            info["lc_minutes"] = lc.get("minutes")
        except Exception as e:  # noqa: BLE001 - the default share still screens
            info["lc_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        g = info.get("gain_last_doubling")
        info["steep"] = bool(g is not None and g >= float(self.scfg["steep_gain"]))
        frac = float(self.scfg["frac_steep"] if info["steep"] else self.scfg["frac"])
        info["frac_rule"] = frac
        info["frac"] = round(min(1.0, max(frac, float(self.scfg["min_rows"]) / max(n, 1))), 4)
        return info

    # ---- stages ---------------------------------------------------------------------------
    def _screen(self, i: int, e: dict, frac: float) -> dict:
        from .executor import run_experiment
        from .menu import MenuRejected, admit
        sid = f"s{i:02d}"
        row = {"id": sid, "name": e["name"], "role": e["role"]}
        res = self._read(f"{SCREEN_DIR}/{sid}/result.json")
        if res is None:
            try:
                adm = admit(e["config"], self.spec, run_dir=self.run_dir, hw=self.hw, switches=self.switches,
                            profile=self._read("profile.json"))
            except MenuRejected as ex:
                return {**row, "status": "refused", "reason": str(ex)[:300]}
            full_min = adm.estimate.get("minutes")
            est = None if full_min is None else full_min * frac * float(self.scfg["folds"]) / max(self.spec_folds, 1)
            row["estimate_min"] = None if est is None else round(est, 2)
            if est is not None and est > self.minutes_left():
                return {**row, "status": "skipped:time"}
            if self.minutes_left() <= 0:
                return {**row, "status": "skipped:time"}
            screen = {"frac": frac, "folds": int(self.scfg["folds"]), "seed": self.seed}
            res = run_experiment(self.run_dir, sid, {**adm.runner, "name": f"screen_{e['name']}", "screen": screen},
                                 timeout_s=self.timeout_s, subdir=SCREEN_DIR)
        cv = res.get("cv") or {}
        return {**row, "status": res.get("status"), "mean": cv.get("mean"), "se": cv.get("se"),
                "rows": cv.get("rows"), "minutes": res.get("minutes")}

    def run(self) -> dict:
        from . import folds as F
        from .planner import Planner
        rec = self._read(f"{SUBDIR}/portfolio.json") or {}
        ents = entries(self.floor_cfg, self.pf)
        rec.update(route=route_of(self.floor_cfg), entries=[{k: e[k] for k in ("name", "role")} for e in ents])
        if not ents:
            rec["stop_reason"] = f"no portfolio for route {rec['route']!r}"
            self._save(rec)
            return {"rounds": 0, "stop_reason": rec["stop_reason"], "incumbent": self.incumbent,
                    "minutes_used": round((self.clock() - self.t_start) / 60, 2), "hypotheses": [], **rec}
        if "halving" not in rec:
            rec["halving"] = self.fraction()
            self._save(rec)
        frac = float(rec["halving"]["frac"])
        self.spec_folds = F.load(self.run_dir).n_folds
        screens = []
        for i, e in enumerate(ents, 1):
            screens.append(self._screen(i, e, frac))
            rec["screens"] = screens
            self._save(rec)
        kept = prune(screens, int(self.pf.get("keep", 3)), self.metric.sign)
        rec["kept"] = [s["name"] for s in kept]
        self._save(rec)
        by_name = {e["name"]: e for e in ents}
        rungs = [{**by_name[s["name"]]["config"], "name": f"portfolio_{s['name']}"} for s in kept]
        prop = PortfolioProposer(self.run_dir, rungs, self.metric.sign)
        pl = Planner(self.run_dir, prop, incumbent=self.incumbent, t_budget_min=self.t_budget_min,
                     t_start=self.t_start, max_rounds=len(rungs) + 3, diagnostics=False, timeout_s=self.timeout_s,
                     slots=("A",), max_rejections=10_000, max_empty_rounds=10_000, subdir=SUBDIR, exp_prefix=EXP_PREFIX,
                     hyp_prefix=HYP_PREFIX, hw=self.hw, switches=self.switches, clock=self.clock)
        pl.source = "portfolio"
        prop.planner = pl
        s = pl.run()
        rec["full"] = {"stop_reason": s.get("stop_reason"), "incumbent": s.get("incumbent")}
        self._save(rec)
        return {**s, "screens": screens, "kept": rec["kept"], "halving": rec["halving"]}
