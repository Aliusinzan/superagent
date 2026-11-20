"""Schema engineer (module 2.8, strategy S7).

Before the planner's first round, one `pro` call reads the column names, the README and each column's top
values and returns typed feature ops (features.py; schemas in menu.py). The ops are validated one by one through
the menu against the task's data, capped at MAX_OPS, added to the floor's config and tested:

  1. the bundle (floor config + every valid op) runs as an ordinary experiment `sNN`;
  2. leave-one-out: the bundle without op i runs once per op (in `<run>/screen/`, out of the leaderboard and
     selection); op i is kept when the bundle beats the bundle without it by more than LOO_KEEP_SE paired
     standard errors (mean paired fold difference in the metric's direction; > 0 when the spread is zero), so an
     op that only adds fold noise is dropped; ops the time share cannot test are kept untested;
  3. when that drops some ops but not all, the kept set runs as a further experiment `sNN`;
  4. the better of bundle and kept set is one hypothesis (`source: "schema"`) against the incumbent, closed by
     the same paired gate as every planner hypothesis. A confirmed one becomes the incumbent.

A second round (MAX_ROUNDS = 2) shows the model round 1's leave-one-out table and asks for a revised list; it is
tested the same way. When the model says the names carry no meaning, proposes ops of which none is valid, or the
call fails (not an outage: that is left to the planner's outage handling), statistical crosses (pairs of categorical columns whose joint value tells more about the label than either
alone, on the training rows) are tested instead, once, with no LLM.

Bounds: at most MAX_OPS ops per round, two rounds, SHARE of the planner's time left. The base is the floor's
own config and must be a feature-op family (gbdt, mixed_gbdt, linear); otherwise the stage is skipped.
Fold revision by a verified entity key is not done here (folds.py picks grouped folds from the structure check).

Runs once per run: `schema/schema.json` records the outcome (also on failure, except an outage before anything
ran: then no record is written and cli.search treats it like a planner outage, ladder meanwhile, retry later). A crash before it is written
re-runs the stage at no extra cost: LLM replies replay from the cache and finished experiments with the same
config are reused. A refusal (401/403, `refused: true`) ends the LLM for the run, as in the analyst.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from .evaluate import paired_gate
from .ledger import BudgetExceeded
from .llm import LLMError
from .state import append_jsonl, atomic_write_json, read_jsonl

SUBDIR = "schema"
RECORD = "schema.json"
SCREEN_DIR = "screen"
EXP_PREFIX = "s"
HYP_PREFIX = "sh"
MAX_OPS = 12
MAX_ROUNDS = 2
LOO_KEEP_SE = 1.0       # an op is kept when leaving it out costs more than this many paired SEs (> 0 at zero spread)
FLOOR_TIME_FACTOR = 2.0 # a schema run is estimated at this multiple of the floor's measured minutes
SHARE = 0.25            # share of the planner's minutes left that the schema stage may use
MAX_TOKENS = 2500
TEMPERATURE = 0.3
N_CROSSES = 6           # statistical fallback: crosses tested
CROSS_MAX_LEVELS = 50   # categorical columns considered for crosses (levels)
CROSS_MAX_COLS = 30     # at most this many columns enter the pair search (best single-column MI first)
README_CHARS = 4000
TOP_VALUES = 12
FEATURE_OP_FAMILIES = ("gbdt", "mixed_gbdt", "linear")

SYSTEM_PROMPT = """You are the schema engineer of an AutoML agent for one classification task.
Read the column names, the README and the top values of each column, and propose typed feature operations
that put the meaning of the data into features a tree or linear model cannot find on its own: interactions
the names suggest (cross), ordered levels written as text (ordinal_map), keys that identify a recurring
entity (entity_key, entity_rate), and columns whose values name other columns (match_lookup).

Your ops are added to the floor model's config and tested on the same cross-validation folds: first all of
them together against the floor, then each one left out in turn; an op whose removal does not hurt is dropped.

Rules:
- At most {max_ops} ops. Only the op types and fields listed under OPS. Every column must be one of the
  listed columns, spelled exactly; values in `order` and the keys of `table` exactly as in the top values.
- Each op carries a short `why` that cites the names, the README or the values.
- If the column names and values carry no meaning (e.g. f0, f1, ... or coded numbers), set
  "names_meaningful" to false; statistical crosses are then tested instead.

Reply with only a JSON object:
{{"names_meaningful": true, "ops": [{{"op": "...", "why": "...", ...}}, ...]}}
"""

ROUND2_NOTE = """ROUND {prev} RESULT (paired folds; "loo_gain" = bundle minus bundle-without-this-op, positive =
the op helps, in metric units; "kept" = survives leave-one-out):
{result}

Revise the op list for round {round}: keep what helped, drop what did not, and add ops the result suggests
(for example a different `order`, another key column, or a cross of columns the kept ops point at). Reply with
the full list (at most {max_ops} ops) in the same JSON form, or with "ops": [] if round {prev}'s kept set is
final."""


class SchemaReply(BaseModel):
    names_meaningful: bool = True
    ops: list[dict] = Field(default_factory=list, max_length=2 * MAX_OPS)


def _op_key(op: dict) -> str:
    return json.dumps(op, sort_keys=True, default=str)


def _clean(op: dict) -> tuple[dict, str]:
    """(op without its `why`, the why)."""
    op = dict(op)
    why = str(op.pop("why", "") or "")[:300]
    return op, why


def tabular_cols(spec) -> list[str]:
    drop = set(spec.text_cols) | ({spec.image_col} if spec.image_col else set())
    return [c for c in spec.feature_cols if c not in drop]


def eligible(base_cfg: dict | None, spec) -> str | None:
    """None when the schema stage can run on this base config, else the reason it is skipped."""
    if not base_cfg:
        return "no floor config"
    if base_cfg.get("family") not in FEATURE_OP_FAMILIES:
        return f"floor family {base_cfg.get('family')!r} takes no feature_ops"
    if len(tabular_cols(spec)) < 2:
        return "fewer than two tabular columns"
    return None


def columns_text(spec, profile: dict | None) -> str:
    """One line per tabular column: name, kind, levels, missing, and its top values (with the training rows'
    target mean when the profile has it)."""
    cols = (profile or {}).get("columns") or {}
    lines = []
    for c in tabular_cols(spec):
        info = cols.get(c) or {}
        head = f"- {c}: {info.get('kind', '?')}"
        if info.get("n_unique") is not None:
            head += f", {info['n_unique']} levels"
        if info.get("missing"):
            head += f", {info['missing']} missing"
        tops = info.get("top_values") or []
        if tops:
            vals = []
            for tv in tops[:TOP_VALUES]:
                s = json.dumps(str(tv.get("value"))[:40])
                extra = [str(tv["count"])] if tv.get("count") is not None else []
                if tv.get("target_mean") is not None:
                    extra.append(f"mean {tv['target_mean']}")
                vals.append(s + (f" ({', '.join(extra)})" if extra else ""))
            head += "; values: " + ", ".join(vals) + (" ..." if len(tops) > TOP_VALUES else "")
        lines.append(head)
    return "\n".join(lines)


def ops_digest(switches=None, spec=None, profile=None) -> str:
    """The menu digest's feature-op lines (field list plus what each op computes)."""
    from .planner import menu_digest
    return "\n".join(ln for ln in menu_digest(switches, spec, profile).splitlines()
                     if ln.split(":")[0].endswith("Op"))


def validate_ops(raw_ops: list[dict], base_cfg: dict, spec, *, run_dir=None, profile=None, hw=None,
                 switches=None) -> tuple[list[dict], list[str], list[dict]]:
    """(valid ops, their whys, rejected [{op, reason}]). Each op is admitted alone on the base config, duplicates
    dropped, at most MAX_OPS kept."""
    from .menu import MenuRejected, admit
    ops, whys, rejected, seen = [], [], [], set()
    for raw in raw_ops:
        if not isinstance(raw, dict):
            rejected.append({"op": raw, "reason": "not an object"})
            continue
        op, why = _clean(raw)
        if len(ops) >= MAX_OPS:
            rejected.append({"op": op, "reason": f"beyond the first {MAX_OPS} valid ops"})
            continue
        try:
            adm = admit({**_base_raw(base_cfg), "feature_ops": [op]}, spec, run_dir=run_dir, hw=hw,
                        switches=switches, profile=profile)
        except MenuRejected as e:
            rejected.append({"op": op, "reason": f"{e.stage}: {e.reason}"[:300]})
            continue
        canon = adm.runner["feature_ops"][0]
        k = _op_key(canon)
        if k in seen:
            rejected.append({"op": op, "reason": "duplicate of an earlier op"})
            continue
        seen.add(k)
        ops.append(canon)
        whys.append(why)
    return ops, whys, rejected


def _base_raw(base_cfg: dict) -> dict:
    return {k: v for k, v in base_cfg.items() if k not in ("name", "hypothesis", "feature_ops")}


def statistical_crosses(run_dir: Path, spec, profile: dict | None, k: int = N_CROSSES) -> list[dict]:
    """Up to k crosses of two categorical columns, ranked by the mutual information the joint value adds over
    the better single column, on the training rows. Used when names carry no meaning or the call fails."""
    import pandas as pd
    from sklearn.metrics import mutual_info_score

    from .task import TARGET_COL
    path = Path(run_dir) / "data" / "train.parquet"
    if not path.exists():
        return []
    cols_info = (profile or {}).get("columns") or {}
    df = pd.read_parquet(path)
    y = df[TARGET_COL].astype(str).to_numpy()
    cands = []
    for c in tabular_cols(spec):
        if c not in df.columns:
            continue
        info = cols_info.get(c) or {}
        n = info.get("n_unique") if info.get("n_unique") is not None else df[c].nunique(dropna=False)
        kind = info.get("kind") or ("categorical" if df[c].dtype == object or n <= CROSS_MAX_LEVELS else "numeric")
        if kind == "categorical" and 2 <= n <= CROSS_MAX_LEVELS:
            cands.append(c)
    if len(cands) < 2:
        return []
    vals = {c: df[c].astype(str).fillna("<NA>").to_numpy() for c in cands}
    mi1 = {c: mutual_info_score(y, vals[c]) for c in cands}
    cands = sorted(cands, key=lambda c: -mi1[c])[:CROSS_MAX_COLS]
    scored = []
    for a, b in itertools.combinations(cands, 2):
        joint = np.char.add(np.char.add(vals[a].astype(str), "|"), vals[b].astype(str))
        gain = mutual_info_score(y, joint) - max(mi1[a], mi1[b])
        scored.append((gain, a, b))
    scored.sort(key=lambda t: -t[0])
    return [{"op": "cross", "cols": [a, b]} for g, a, b in scored[:k] if g > 0]


class SchemaEngineer:
    """The schema stage, run through a constructed Planner (its run dir, LLM client, spec, profile, incumbent,
    clock and time budget)."""

    def __init__(self, planner, base_exp: str = "floor", share: float = SHARE, max_rounds: int = MAX_ROUNDS):
        self.pl = planner
        self.run_dir = Path(planner.run_dir)
        self.dir = self.run_dir / SUBDIR
        self.base_exp = base_exp
        self.max_rounds = int(max_rounds)
        self.t_end = planner.minutes_used() + max(0.0, float(share) * planner.minutes_left())
        self.n_exp = 0
        cfg_path = self.run_dir / "exps" / base_exp / "config.json"
        self.base_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else None

    # ---- helpers ------------------------------------------------------------------------
    def minutes_left(self) -> float:
        return self.t_end - self.pl.minutes_used()

    def _scores(self, exp_id: str, subdir: str = "exps") -> list[float] | None:
        p = self.run_dir / subdir / exp_id / "cv.json"
        return json.loads(p.read_text(encoding="utf-8"))["fold_scores"] if p.exists() else None

    def _admit(self, ops: list[dict], name: str):
        from .menu import admit
        return admit({**_base_raw(self.base_cfg), "feature_ops": ops, "name": name}, self.pl.spec,
                     run_dir=self.run_dir, hw=self.pl.hw, switches=self.pl.switches, profile=self.pl.profile or None)

    def _run(self, exp_id: str, ops: list[dict], name: str, subdir: str = "exps") -> dict:
        """Run (or reuse after a crash) one config; returns {status, cv, se, scores, minutes} or a skip."""
        from .executor import run_experiment
        from .planner import config_key
        try:
            adm = self._admit(ops, name)
        except Exception as e:  # noqa: BLE001 - a bundle the menu refuses is not run
            return {"exp_id": exp_id, "status": "refused", "reason": f"{type(e).__name__}: {str(e)[:300]}"}
        minutes = self._estimate(adm)
        if minutes > self.minutes_left():
            return {"exp_id": exp_id, "status": "time",
                    "reason": f"estimate {minutes:.1f} min > {self.minutes_left():.1f} min left for the schema stage"}
        prev_p = self.run_dir / subdir / exp_id / "result.json"
        prev = json.loads(prev_p.read_text(encoding="utf-8")) if prev_p.exists() else None
        if prev and prev.get("status") == "ok" and config_key(prev.get("config", {})) == config_key(adm.runner):
            res = prev
        else:
            res = run_experiment(self.run_dir, exp_id, adm.runner, timeout_s=self.pl.timeout_s, subdir=subdir)
        out = {"exp_id": exp_id, "status": res["status"], "minutes": res.get("minutes"), "config": adm.runner}
        if res["status"] == "ok":
            out.update(cv=res["cv"]["mean"], se=res["cv"]["se"], scores=res["cv"]["fold_scores"])
        else:
            out["reason"] = ((res.get("error") or {}).get("message") or "")[:300]
        return out

    def _estimate(self, adm) -> float:
        """Minutes for one schema run: every run is the floor config plus feature ops, so the floor's measured
        time (times FLOOR_TIME_FACTOR for the ops) beats the menu's generic estimate; the latter only without it."""
        p = self.run_dir / "exps" / self.base_exp / "result.json"
        floor_min = json.loads(p.read_text(encoding="utf-8")).get("minutes") if p.exists() else None
        if floor_min:
            return FLOOR_TIME_FACTOR * float(floor_min)
        return float(adm.estimate.get("minutes") or 1.0)

    def _next_exp(self) -> str:
        self.n_exp += 1
        return f"{EXP_PREFIX}{self.n_exp:02d}"

    def _better(self, a: dict | None, b: dict | None) -> dict | None:
        ok = [r for r in (a, b) if r and r.get("status") == "ok"]
        if not ok:
            return None
        return max(ok, key=lambda r: self.pl.metric.sign * r["cv"])

    # ---- the LLM ------------------------------------------------------------------------
    def messages(self, round_no: int, prev: dict | None = None) -> list[dict]:
        from .menu import admissible_hints
        from .profile import _structure_digest
        spec, prof = self.pl.spec, self.pl.profile or {}
        hints = admissible_hints(spec, prof or None).get("lookup_candidates")
        task = {"metric": self.pl.metric.name, "greater_is_better": self.pl.metric.sign > 0,
                "modality": spec.modality, "n_classes": spec.n_classes, "rows": spec.n_rows,
                "floor": {"config": _base_raw(self.base_cfg),
                          "cv": (json.loads((self.run_dir / "exps" / self.base_exp / "cv.json").read_text(
                              encoding="utf-8")) or {}).get("mean")
                          if (self.run_dir / "exps" / self.base_exp / "cv.json").exists() else None}}
        parts = [f"TASK:\n{json.dumps(task, default=str)}",
                 f"OPS (op: field: type = default -- what it computes):\n{ops_digest(self.pl.switches, spec, prof or None)}",
                 f"COLUMNS (tabular inputs):\n{columns_text(spec, prof)}"]
        if self.pl.structure:
            parts.append(f"STRUCTURE:\n{json.dumps(_structure_digest(self.pl.structure), default=str)[:3000]}")
        if hints:
            parts.append(f"LOOKUP CANDIDATES (key columns whose values name other columns):\n{json.dumps(hints)}")
        readme = (spec.readme or "").strip()
        if readme:
            parts.append(f"README (first {README_CHARS} characters):\n{readme[:README_CHARS]}")
        msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(max_ops=MAX_OPS)},
                {"role": "user", "content": "\n\n".join(parts)}]
        if prev is not None:
            msgs += [{"role": "assistant", "content": json.dumps(prev["reply"], default=str)},
                     {"role": "user", "content": ROUND2_NOTE.format(prev=round_no - 1, round=round_no, max_ops=MAX_OPS,
                                                                   result=json.dumps(prev["summary"], default=str))}]
        return msgs

    def _ask(self, round_no: int, prev: dict | None, rec: dict) -> SchemaReply | None:
        msgs = self.messages(round_no, prev)
        atomic_write_json(self.dir / "prompts" / f"{round_no:02d}_schema.json", msgs)
        try:
            res = self.pl.llm.chat("pro", msgs, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, purpose="schema",
                                   schema=SchemaReply)
        except BudgetExceeded as e:
            rec["error"] = f"budget: {e}"
            return None
        except LLMError as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rec["refused"] = not e.transient
            rec["transient"] = bool(e.transient)
            return None
        except Exception as e:  # noqa: BLE001 - the planner starts without the schema stage
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            return None
        if res.parsed is None:
            rec["error"] = f"skipped: {res.error}"
            return None
        atomic_write_json(self.dir / f"reply_{round_no:02d}.json", res.parsed.model_dump())
        return res.parsed

    # ---- one round ----------------------------------------------------------------------
    def test_ops(self, ops: list[dict], whys: list[str], round_no: int) -> dict:
        """Bundle, leave-one-out, kept set. Returns the round's record (`best` = the better of bundle / kept)."""
        base_scores = self._scores(self.base_exp)
        bundle = self._run(self._next_exp(), ops, f"schema_r{round_no}_bundle")
        rnd = {"round": round_no, "ops": [{"op": o, "why": w} for o, w in zip(ops, whys)], "bundle": _brief(bundle),
               "loo": [], "kept": None, "best": None}
        if bundle["status"] != "ok":
            return rnd
        if base_scores is not None:
            rnd["bundle"]["vs_floor"] = _gate_brief(paired_gate(bundle["scores"], base_scores, self.pl.metric))
        keep = []
        for i, op in enumerate(ops):
            if len(ops) < 2:
                keep = [True]
                break
            loo = self._run(f"{bundle['exp_id']}_loo{i + 1:02d}", ops[:i] + ops[i + 1:],
                            f"schema_r{round_no}_loo{i + 1}", subdir=SCREEN_DIR)
            row = {"op": i + 1, "status": loo["status"]}
            if loo["status"] == "ok":
                g = paired_gate(bundle["scores"], loo["scores"], self.pl.metric)
                row.update(loo_gain=round(float(g["mean_diff"]), 5), loo_se=_round(g["se"]) if np.isfinite(g["se"])
                           else None, cv_without=round(loo["cv"], 5))
                margin = LOO_KEEP_SE * g["se"] if np.isfinite(g.get("se", float("nan"))) else 0.0
                keep.append(bool(np.isfinite(g["mean_diff"]) and g["mean_diff"] > margin))
            else:
                row["reason"] = loo.get("reason")
                keep.append(True)   # untested ops stay in
            row["kept"] = keep[-1]
            rnd["loo"].append(row)
        kept_ops = [o for o, k in zip(ops, keep) if k]
        best = bundle
        if kept_ops and len(kept_ops) < len(ops):
            kept = self._run(self._next_exp(), kept_ops, f"schema_r{round_no}_kept")
            rnd["kept"] = _brief(kept)
            if kept["status"] == "ok" and base_scores is not None:
                rnd["kept"]["vs_floor"] = _gate_brief(paired_gate(kept["scores"], base_scores, self.pl.metric))
            best = self._better(bundle, kept) or bundle
        rnd["best"] = {"exp_id": best["exp_id"], "ops": best["config"].get("feature_ops", []), "cv": best["cv"],
                       "scores": best["scores"]}
        return rnd

    def close_hypothesis(self, rnd: dict, source_detail: str) -> dict | None:
        """The round's best candidate against the incumbent: one hypothesis, open + close lines."""
        best = rnd.get("best")
        if not best:
            return None
        hid = f"{HYP_PREFIX}{rnd['round']:02d}"
        path = self.run_dir / "hypotheses.jsonl"
        inc = self.pl.incumbent
        inc_scores = self._scores(inc)
        n_ops = len(best["ops"])
        text = (f"schema round {rnd['round']} ({source_detail}): {n_ops} feature op(s) added to the floor config "
                f"beat the incumbent")
        if not any(h.get("id") == hid for h in read_jsonl(path)):
            cfg = json.loads((self.run_dir / "exps" / best["exp_id"] / "config.json").read_text(encoding="utf-8"))
            append_jsonl(path, {"id": hid, "status": "open", "round": 0, "exp_id": best["exp_id"], "incumbent": inc,
                                "hypothesis": text, "evidence": "; ".join(
                                    f"{o['op'].get('op')}: {o['why']}" for o in rnd["ops"] if o["why"])[:2000],
                                "predicted_gain": None, "config": cfg, "source": "schema",
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if inc_scores is None:
            return None
        g = paired_gate(best["scores"], inc_scores, self.pl.metric)
        if g["accept"]:
            status = "confirmed"
        elif not np.isfinite(g["mean_diff"]) or g["mean_diff"] <= 0:
            status = "refuted"
        else:
            status = "inconclusive"
        close = {"id": hid, "exp_id": best["exp_id"], "incumbent": inc, "status": status, "gate": g,
                 "observed_gain": g["mean_diff"], "cv": best["cv"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if not any(h.get("id") == hid and h.get("status") != "open" for h in read_jsonl(path)):
            append_jsonl(path, close)
        led = self.pl._ledger()
        if led is not None and hasattr(led, "experiment") and getattr(led, "run_dir", None) is not None:
            for key in ("bundle", "kept"):
                r = rnd.get(key)
                if r and r.get("exp_id") and not any(e.get("exp_id") == r["exp_id"]
                                                     for e in read_jsonl(self.run_dir / "experiments.jsonl")):
                    led.experiment({"exp_id": r["exp_id"], "round": 0, "status": r["status"],
                                    "hypothesis": hid if r["exp_id"] == best["exp_id"] else None,
                                    "outcome": status if r["exp_id"] == best["exp_id"] else "schema_screen",
                                    "minutes": r.get("minutes"), "cv": r.get("cv"), "source": "schema"})
        if status == "confirmed":
            self.pl.incumbent = best["exp_id"]
        return {"id": hid, "status": status, "observed_gain": round(float(g["mean_diff"]), 5)
                if np.isfinite(g["mean_diff"]) else None}

    # ---- the stage ----------------------------------------------------------------------
    def run(self) -> dict:
        path = self.dir / RECORD
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        self.dir.mkdir(parents=True, exist_ok=True)
        t0 = self.pl.minutes_used()
        rec: dict = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "base": self.base_exp, "rounds": [],
                     "rejected": [], "fallback": None, "error": None, "skipped": None,
                     "incumbent_before": self.pl.incumbent}
        why = eligible(self.base_cfg, self.pl.spec)
        if why is None and self.pl.round > 0:
            why = f"planner already at round {self.pl.round}"
        if why:
            rec["skipped"] = why
            rec["incumbent"] = self.pl.incumbent
            atomic_write_json(path, rec)
            return rec
        prev = None
        for rno in range(1, self.max_rounds + 1):
            if self.minutes_left() <= 0:
                rec["stop"] = "schema time share used"
                break
            reply = self._ask(rno, prev, rec)
            if reply is None:
                if rno == 1 and not rec.get("transient"):  # an outage: the planner's outage handling takes over
                    self._fallback(rec, "LLM call failed")
                break
            ops, whys, rejected = validate_ops(reply.ops, self.base_cfg, self.pl.spec, run_dir=self.run_dir,
                                               profile=self.pl.profile or None, hw=self.pl.hw, switches=self.pl.switches)
            rec["rejected"] += [{"round": rno, **r} for r in rejected]
            if rno == 1 and not reply.names_meaningful:
                self._fallback(rec, "names carry no meaning")
                break
            if rno == 1 and reply.ops and not ops:
                self._fallback(rec, "no valid op")
                break
            if not ops:
                rec["stop"] = f"round {rno}: no further ops"
                break
            if prev is not None and {_op_key(o) for o in ops} == {_op_key(o) for o in prev["tested"]}:
                rec["stop"] = f"round {rno}: same op set as round {rno - 1}"
                break
            rnd = self.test_ops(ops, whys, rno)
            rnd["hypothesis"] = self.close_hypothesis(rnd, "LLM ops")
            rec["rounds"].append(_strip_scores(rnd))
            if not rnd.get("best"):
                break
            loo = {r["op"]: r for r in rnd["loo"]}
            prev = {"reply": reply.model_dump(), "tested": ops,
                    "summary": {"floor_cv": _round(self._cv_mean(self.base_exp)),
                                "bundle": {k: rnd["bundle"].get(k) for k in ("cv", "se", "vs_floor")},
                                "kept_set": {k: (rnd.get("kept") or {}).get(k) for k in ("cv", "se", "vs_floor")}
                                if rnd.get("kept") else None,
                                "ops": [{**o["op"], **{k: v for k, v in loo.get(i + 1, {}).items() if k != "op"}}
                                        for i, o in enumerate(rnd["ops"])],
                                "rejected": rejected[:8]}}
        rec["incumbent"] = self.pl.incumbent
        rec["minutes"] = round(self.pl.minutes_used() - t0, 3)
        if rec.get("transient") and not rec["rounds"]:
            return rec  # an outage before anything ran: no record, so the stage is asked again after the outage
        atomic_write_json(path, rec)
        return rec

    def _cv_mean(self, exp_id: str) -> float | None:
        p = self.run_dir / "exps" / exp_id / "cv.json"
        return json.loads(p.read_text(encoding="utf-8"))["mean"] if p.exists() else None

    def _fallback(self, rec: dict, reason: str) -> None:
        crosses = statistical_crosses(self.run_dir, self.pl.spec, self.pl.profile or None)
        ops, whys, rejected = validate_ops(crosses, self.base_cfg, self.pl.spec, run_dir=self.run_dir,
                                           profile=self.pl.profile or None, hw=self.pl.hw, switches=self.pl.switches)
        rec["fallback"] = {"reason": reason, "crosses": ops, "rejected": rejected}
        if not ops:
            return
        rnd = self.test_ops(ops, ["statistical cross (mutual information on the training rows)"] * len(ops), 1)
        rnd["hypothesis"] = self.close_hypothesis(rnd, "statistical crosses")
        rec["rounds"].append(_strip_scores(rnd))


def _round(x):
    return None if x is None else round(float(x), 5)


def _gate_brief(g: dict) -> dict:
    return {"mean_diff": _round(g["mean_diff"]) if np.isfinite(g["mean_diff"]) else None,
            "lower": _round(g["lower"]) if np.isfinite(g["lower"]) else None, "accept": bool(g["accept"])}


def _brief(r: dict) -> dict:
    out = {k: r.get(k) for k in ("exp_id", "status", "minutes", "reason") if r.get(k) is not None}
    if r.get("status") == "ok":
        out.update(cv=_round(r["cv"]), se=_round(r["se"]))
    return out


def _strip_scores(rnd: dict) -> dict:
    out = dict(rnd)
    if out.get("best"):
        out["best"] = {k: v for k, v in out["best"].items() if k != "scores"}
    return out


def run_schema(planner, **kw) -> dict:
    """Run the schema stage once for this run (see the module docstring)."""
    return SchemaEngineer(planner, **kw).run()
