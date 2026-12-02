"""Rubric annotation of free-text rows (module 4.5, strategy S8, knowledge injection).

TA ruling 2026-11-20 (Q4): allowed as label-free rubric features, written and kept or dropped on train/val CV
only, test rows scored after the model lock with the same frozen rubric and prompt, the test cost reserved in
advance and counted toward the task budget, no zero-/few-shot labelling of test rows, and everything done
autonomously inside the run. So there is no zero-shot pilot here; only the rubric.

One stage per hybrid+ run (switch `rubric.enabled` in config.yaml; K9 decides whether it ships on), after the
schema engineer and the analyst, before the planner's rounds:

  1. Rubric: one `pro` call reads the task, the README, the incumbent's error digest (its confusions on the
     training rows' out-of-fold predictions and a few misclassified training items) and a few training items,
     and writes N_ATTR attributes, each a question about the text scored 1 to 5 with anchors for 1 and 5. The
     prompt forbids attributes that restate the label. The rubric and the annotation prompt are frozen here
     (`rubric/rubric.json`); test rows are later scored with exactly the same messages.
  2. Pilot: PILOT unique labelled items (seeded sample) are scored by `flash` in batches of BATCH (compact reply:
     one list of N_ATTR integers per item). Cost projection: the pilot's measured cost per item (the worst-case
     reservation per batch when the pilot was a cache replay) for the remaining labelled items, plus the
     worst-case reservation for every test row. It must fit in COST_SHARE of the task budget left, and the
     projected annotation time in the stage's time share; otherwise the stage stops (recorded).
  3. The test rows' worst-case cost is held in the ledger (`Ledger.hold`) from here until the package stage.
  4. The remaining labelled items are scored; `rubric/scores.parquet` maps a hash of each item's text to its
     scores. Rows whose batch failed stay missing; more than MAX_FAILED of them stops the stage.
  5. Test of the features against the incumbent (same folds, same paired gate as every hypothesis):
     * incumbent of a feature-op family (gbdt, mixed_gbdt, linear): its config plus the `rubric` feature op;
     * otherwise: a member `rNN` (gbdt on the rubric scores and any tabular columns) and a stack of the
       incumbent and that member (stack.py, its own gate inside).
     One hypothesis `rhNN` (`source: "rubric"`); confirmed -> incumbent.

After the lock (`prepare_test`, called by the package stage): when the selected experiment uses the rubric op
(itself or as a stack member) the hold is released and the test items are scored with the frozen messages into
`rubric/test_scores.parquet`, which the packager ships as `solution/model/rubric_scores.parquet`; otherwise the
hold is released unused. A failure there raises, and the package stage falls back to the floor.

Runs once per run (`rubric/rubric.json`, also when skipped or stopped). LLM replies replay from the cache on a
re-run, finished experiments with the same config are reused. An outage before anything was scored writes no
record (cli treats it like a planner outage); a refusal (401/403) ends the LLM for the run.
"""
from __future__ import annotations

import json
import re
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from .evaluate import paired_gate
from .features import rubric_items, rubric_key
from .state import append_jsonl, atomic_write_json, read_jsonl

SUBDIR = "rubric"
RECORD = "rubric.json"
SCORES = "scores.parquet"
TEST_SCORES = "test_scores.parquet"
EXP_PREFIX = "r"
HYP_PREFIX = "rh"
N_ATTR = 6
BATCH = 20
PILOT = 300
MAX_ITEMS = 20_000        # unique labelled items above which the stage is skipped
MAX_FAILED = 0.2          # share of items left unscored (failed batches) above which the stage stops
SHARE = 0.25              # share of the planner's minutes left the stage may use
COST_SHARE = 0.4          # share of the task budget left that labelled + test annotation may use
TEST_MARGIN = Decimal("1.0")  # the test hold is already the worst case per batch
RUBRIC_TOKENS = 1500
ANNOT_TOKENS = 40 + 18 * BATCH  # compact reply: ~15 tokens per item of six digits
TEMPERATURE = 0.3
README_CHARS = 2000
N_ERRORS = 8
N_EXAMPLES = 8
EXAMPLE_CHARS = 300
FLOOR_TIME_FACTOR = 2.0
FEATURE_OP_FAMILIES = ("gbdt", "mixed_gbdt", "linear")
MEMBER = {"family": "gbdt", "n_estimators": 200, "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 20}

RUBRIC_SYSTEM = """You design an annotation rubric for one text classification task of an AutoML agent.
A cheaper model will read each text item and score it on your attributes; the scores become extra input
features next to the agent's own models, so they help only when they capture meaning those models miss
(the error digest shows where the current model goes wrong).

Write exactly {n} attributes. Each one:
- asks about a property of the text itself that a careful reader can judge from the item alone
  (tone, stance, specificity, topic, register, claims, ...), scored 1 (low) to 5 (high);
- has anchors that say what a 1 and a 5 look like;
- must NOT restate or guess the label, the classes or the outcome to be predicted: no "how likely is class X"
  and no attribute named after a class. Scores must be label-free.

Reply with only a JSON object:
{{"attributes": [{{"name": "short_name", "question": "...", "low": "what a 1 means", "high": "what a 5 means"}}, ...]}}
"""

ANNOTATE_SYSTEM = """You score text items on a fixed rubric. For every item give {n} integers from 1 to 5,
one per attribute, in the order listed. Judge only what each attribute asks, from the item's text alone; do not
guess any label, category or outcome.

RUBRIC:
{rubric}

Reply with only a JSON object holding one list per item, in item order:
{{"scores": [[s1, ..., s{n}], ...]}}
"""


ITEM_COUNT_RE = re.compile(r"^ITEMS \((\d+)\):")


class Attribute(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    question: str = Field(min_length=1, max_length=400)
    low: str = Field(default="", max_length=300)
    high: str = Field(default="", max_length=300)


class RubricReply(BaseModel):
    attributes: list[Attribute] = Field(min_length=N_ATTR, max_length=N_ATTR)


class ScoresReply(BaseModel):
    scores: list[list[int]] = Field(min_length=1, max_length=BATCH)

    @field_validator("scores")
    @classmethod
    def _range(cls, v):
        for row in v:
            if len(row) != N_ATTR or any(not 1 <= s <= 5 for s in row):
                raise ValueError(f"each item needs {N_ATTR} integers from 1 to 5, got {row}")
        return v


_SCORE_MODELS: dict[int, type] = {}


def scores_model(n: int) -> type:
    """ScoresReply with exactly n items, so a reply with the wrong count gets the client's one repair."""
    if n not in _SCORE_MODELS:
        from pydantic import create_model
        _SCORE_MODELS[n] = create_model(f"Scores{n}", __base__=ScoresReply,
                                        scores=(list[list[int]], Field(min_length=n, max_length=n)))
    return _SCORE_MODELS[n]


class RubricError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- shared helpers

def rubric_text(attrs: list[dict]) -> str:
    return "\n".join(f"{i + 1}. {a['name']}: {a['question']} (1 = {a.get('low') or 'low'}; "
                     f"5 = {a.get('high') or 'high'})" for i, a in enumerate(attrs))


def batch_messages(attrs: list[dict], items: list[str]) -> list[dict]:
    """The frozen annotation prompt for one batch (the same for labelled and test items)."""
    body = "\n\n".join(f"[{i + 1}]\n{t}" for i, t in enumerate(items))
    return [{"role": "system", "content": ANNOTATE_SYSTEM.format(n=len(attrs), rubric=rubric_text(attrs))},
            {"role": "user", "content": f"ITEMS ({len(items)}):\n\n{body}"}]


def annotate(client, attrs: list[dict], items: dict[str, str], *, purpose: str) -> tuple[dict, dict]:
    """Score unique items {key: text} in batches. Returns ({key: [scores]}, stats). A batch whose reply fails
    validation (wrong count, out of range, after one repair) leaves its items unscored. Budget and LLM errors
    propagate."""
    keys = list(items)
    out: dict[str, list[int]] = {}
    stats = {"batches": 0, "failed_batches": 0, "items": len(keys)}
    for b in range(0, len(keys), BATCH):
        chunk = keys[b:b + BATCH]
        res = client.chat("flash", batch_messages(attrs, [items[k] for k in chunk]), max_tokens=ANNOT_TOKENS,
                          temperature=0.0, purpose=purpose, schema=scores_model(len(chunk)))
        stats["batches"] += 1
        if res.parsed is None or len(res.parsed.scores) != len(chunk):
            stats["failed_batches"] += 1
            continue
        for k, s in zip(chunk, res.parsed.scores):
            out[k] = list(s)
    stats["scored"] = len(out)
    return out, stats


def worst_case_batch_cny(client, attrs: list[dict], items: list[str]) -> Decimal:
    """The ledger's reservation for one full batch like `items` (flash, ANNOT_TOKENS)."""
    from .ledger import estimate_prompt_tokens
    led = client.ledger
    model = led.model_for("flash", client.models)
    return led.price(model).cost(estimate_prompt_tokens(batch_messages(attrs, items)), ANNOT_TOKENS)


def write_scores(path: Path, scores: dict[str, list[int]], keys: list[str], n_attr: int) -> None:
    arr = np.full((len(keys), n_attr), np.nan, dtype="float32")
    for i, k in enumerate(keys):
        if k in scores:
            arr[i] = scores[k]
    df = pd.DataFrame(arr, columns=[f"a{j + 1}" for j in range(n_attr)])
    df.insert(0, "key", keys)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def rubric_op_of(run_dir: Path, exp_id: str, _depth: int = 0) -> dict | None:
    """The rubric feature op the experiment uses (itself, or any stack member, recursively), else None."""
    p = Path(run_dir) / "exps" / exp_id / "config.json"
    if not p.exists() or _depth > 4:
        return None
    cfg = json.loads(p.read_text(encoding="utf-8"))
    for op in cfg.get("feature_ops") or []:
        if op.get("op") == "rubric":
            return op
    if cfg.get("family") == "stack":
        for m in cfg.get("members") or []:
            op = rubric_op_of(run_dir, m, _depth + 1)
            if op is not None:
                return op
    return None


def _labelled_frames(run_dir: Path) -> list[pd.DataFrame]:
    run_dir = Path(run_dir)
    frames = [pd.read_parquet(run_dir / "data" / "train.parquet")]
    if (run_dir / "data" / "val.parquet").exists():
        frames.append(pd.read_parquet(run_dir / "data" / "val.parquet"))
    return frames


def unique_items(frames: list[pd.DataFrame], cols: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for df in frames:
        for t in rubric_items(df, cols):
            out.setdefault(rubric_key(t), t)
    return out


# ----------------------------------------------------------------------------- the stage

class RubricStage:
    """Run through a constructed Planner (run dir, LLM client, spec, incumbent, clock, time budget)."""

    def __init__(self, planner, share: float = SHARE, cost_share: float = COST_SHARE, seed: int = 42,
                 cost_limit: float | None = None):
        self.pl = planner
        # optional absolute CNY limit on the stage's labelled-side spend (pilot + rest), checked with the
        # projection before the bulk; used by scripts/k9_check.py to keep a paid check under a spend cap
        self.cost_limit = None if cost_limit is None else Decimal(str(cost_limit))
        self.run_dir = Path(planner.run_dir)
        self.dir = self.run_dir / SUBDIR
        self.cost_share = float(cost_share)
        self.seed = int(seed)
        self.t_end = planner.minutes_used() + max(0.0, float(share) * planner.minutes_left())

    def minutes_left(self) -> float:
        return self.t_end - self.pl.minutes_used()

    # ---- prompts ---------------------------------------------------------------------------
    def error_digest(self, frames: list[pd.DataFrame], cols: list[str]) -> dict:
        """The incumbent's out-of-fold confusions on the training rows and a few misclassified items."""
        from .task import TARGET_COL
        inc = self.pl.incumbent
        p = self.run_dir / "exps" / inc / "oof.npy"
        train = frames[0]
        y = train[TARGET_COL].to_numpy()
        classes = [str(c) for c in self.pl.spec.classes]
        out: dict = {"model": inc}
        if not p.exists():
            return out
        oof = np.load(p)
        ok = ~np.isnan(oof).any(axis=1) if oof.ndim == 2 else np.zeros(len(y), bool)
        if not ok.any() or len(oof) != len(y):
            return out
        pred = oof[ok].argmax(axis=1)
        yy = y[ok].astype(int)
        out["oof_accuracy"] = round(float((pred == yy).mean()), 4)
        conf: dict[str, int] = {}
        for a, b in zip(yy, pred):
            if a != b:
                k = f"{classes[a]} -> {classes[b]}"
                conf[k] = conf.get(k, 0) + 1
        out["top_confusions"] = dict(sorted(conf.items(), key=lambda kv: -kv[1])[:6])
        rng = np.random.default_rng(self.seed)
        wrong = np.flatnonzero(ok)[pred != yy]
        items = rubric_items(train, cols)
        pick = rng.choice(wrong, size=min(N_ERRORS, len(wrong)), replace=False) if len(wrong) else []
        out["misclassified"] = [{"text": items[i][:EXAMPLE_CHARS], "true": classes[int(y[i])],
                                 "predicted": classes[int(oof[i].argmax())]} for i in pick]
        return out

    def rubric_messages(self, frames: list[pd.DataFrame], cols: list[str]) -> list[dict]:
        spec = self.pl.spec
        task = {"metric": self.pl.metric.name, "modality": spec.modality, "classes": [str(c) for c in spec.classes],
                "text_columns": cols, "labelled_rows": int(sum(len(f) for f in frames))}
        items = rubric_items(frames[0], cols)
        rng = np.random.default_rng(self.seed + 1)
        ex = rng.choice(len(items), size=min(N_EXAMPLES, len(items)), replace=False)
        parts = [f"TASK:\n{json.dumps(task, default=str)}",
                 f"ERROR DIGEST (current best model, out-of-fold on the training rows):\n"
                 f"{json.dumps(self.error_digest(frames, cols), default=str, ensure_ascii=False)}",
                 "EXAMPLE ITEMS (training rows, no labels):\n" + "\n\n".join(
                     f"- {items[i][:EXAMPLE_CHARS]}" for i in ex)]
        readme = (spec.readme or "").strip()
        if readme:
            parts.append(f"README (first {README_CHARS} characters):\n{readme[:README_CHARS]}")
        return [{"role": "system", "content": RUBRIC_SYSTEM.format(n=N_ATTR)},
                {"role": "user", "content": "\n\n".join(parts)}]

    # ---- experiments -----------------------------------------------------------------------
    def _scores(self, exp_id: str) -> list[float] | None:
        p = self.run_dir / "exps" / exp_id / "cv.json"
        return json.loads(p.read_text(encoding="utf-8"))["fold_scores"] if p.exists() else None

    def _estimate(self) -> float:
        p = self.run_dir / "exps" / "floor" / "result.json"
        m = json.loads(p.read_text(encoding="utf-8")).get("minutes") if p.exists() else None
        return FLOOR_TIME_FACTOR * float(m or 0.5)

    def _run(self, exp_id: str, cfg: dict) -> dict:
        from .executor import run_experiment
        from .planner import config_key
        prev_p = self.run_dir / "exps" / exp_id / "result.json"
        prev = json.loads(prev_p.read_text(encoding="utf-8")) if prev_p.exists() else None
        if prev and prev.get("status") == "ok" and config_key(prev.get("config", {})) == config_key(cfg):
            return prev
        if cfg.get("family") != "stack" and self._estimate() > self.minutes_left():
            return {"exp_id": exp_id, "status": "time",
                    "error": {"message": f"estimate {self._estimate():.1f} min > {self.minutes_left():.1f} left"}}
        return run_experiment(self.run_dir, exp_id, cfg, timeout_s=self.pl.timeout_s)

    def candidate_configs(self, op: dict) -> list[tuple[str, dict]]:
        """[(exp_id, config)] in run order; the last one is the hypothesis' candidate."""
        inc = self.pl.incumbent
        cfg = json.loads((self.run_dir / "exps" / inc / "config.json").read_text(encoding="utf-8"))
        if cfg.get("family") in FEATURE_OP_FAMILIES and not cfg.get("generated") and not self.pl.spec.multilabel:
            base = {k: v for k, v in cfg.items() if k not in ("name", "hypothesis")}
            return [(f"{EXP_PREFIX}01", {**base, "feature_ops": list(base.get("feature_ops") or []) + [op],
                                         "name": "rubric_augmented"})]
        member = {**MEMBER, "feature_ops": [op], "name": "rubric_member"}
        return [(f"{EXP_PREFIX}01", member),
                (f"{EXP_PREFIX}02", {"family": "stack", "members": [inc, f"{EXP_PREFIX}01"], "incumbent": inc,
                                     "name": "rubric_stack"})]

    def test_features(self, op: dict, rec: dict) -> None:
        inc = self.pl.incumbent
        runs = []
        res = None
        for exp_id, cfg in self.candidate_configs(op):
            res = self._run(exp_id, cfg)
            brief = {"exp_id": exp_id, "status": res.get("status"), "minutes": res.get("minutes")}
            if res.get("status") == "ok":
                brief.update(cv=round(float(res["cv"]["mean"]), 5), se=round(float(res["cv"]["se"]), 5))
                if res["cv"].get("keep") is False:
                    brief["stack_gate"] = "rejected"
            else:
                brief["reason"] = ((res.get("error") or {}).get("message") or "")[:300]
            runs.append(brief)
            if res.get("status") != "ok":
                break
        rec["experiments"] = runs
        last = runs[-1] if runs else None
        if not last or last["status"] != "ok":
            return
        rec["hypothesis"] = self.close_hypothesis(last["exp_id"], inc, rec)

    def close_hypothesis(self, exp_id: str, inc: str, rec: dict) -> dict | None:
        hid = f"{HYP_PREFIX}01"
        path = self.run_dir / "hypotheses.jsonl"
        if not any(h.get("id") == hid for h in read_jsonl(path)):
            cfg = json.loads((self.run_dir / "exps" / exp_id / "config.json").read_text(encoding="utf-8"))
            names = ", ".join(a["name"] for a in rec.get("attributes") or [])
            append_jsonl(path, {"id": hid, "status": "open", "round": 0, "exp_id": exp_id, "incumbent": inc,
                                "hypothesis": f"LLM rubric scores ({names}) added to the incumbent beat it",
                                "evidence": "rubric written from the incumbent's error digest"[:2000],
                                "predicted_gain": None, "config": cfg, "source": "rubric",
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        cand, inc_scores = self._scores(exp_id), self._scores(inc)
        if cand is None or inc_scores is None:
            return None
        g = paired_gate(cand, inc_scores, self.pl.metric)
        cv = json.loads((self.run_dir / "exps" / exp_id / "cv.json").read_text(encoding="utf-8"))
        if g["accept"] and cv.get("keep") is not False:
            status = "confirmed"
        elif not np.isfinite(g["mean_diff"]) or g["mean_diff"] <= 0:
            status = "refuted"
        else:
            status = "inconclusive"
        if not any(h.get("id") == hid and h.get("status") != "open" for h in read_jsonl(path)):
            append_jsonl(path, {"id": hid, "exp_id": exp_id, "incumbent": inc, "status": status, "gate": g,
                                "observed_gain": g["mean_diff"], "cv": cv.get("mean"),
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        led = self.pl._ledger()
        if led is not None and getattr(led, "run_dir", None) is not None:
            for r in rec.get("experiments") or []:
                if not any(e.get("exp_id") == r["exp_id"] for e in read_jsonl(self.run_dir / "experiments.jsonl")):
                    led.experiment({"exp_id": r["exp_id"], "round": 0, "status": r["status"],
                                    "hypothesis": hid if r["exp_id"] == exp_id else None,
                                    "outcome": status if r["exp_id"] == exp_id else "rubric_member",
                                    "minutes": r.get("minutes"), "cv": r.get("cv"), "source": "rubric"})
        if status == "confirmed":
            self.pl.incumbent = exp_id
        return {"id": hid, "exp_id": exp_id, "status": status,
                "observed_gain": round(float(g["mean_diff"]), 5) if np.isfinite(g["mean_diff"]) else None}

    # ---- the stage -------------------------------------------------------------------------
    def run(self) -> dict:
        path = self.dir / RECORD
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        self.dir.mkdir(parents=True, exist_ok=True)
        t0 = self.pl.minutes_used()
        rec: dict = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "incumbent_before": self.pl.incumbent,
                     "skipped": None, "stop": None, "error": None, "attributes": None, "hold": None}
        try:
            self._run_stage(rec)
        except _Transient:
            rec["incumbent"] = self.pl.incumbent
            return rec  # outage before anything was scored: no record, retried after the outage
        rec["incumbent"] = self.pl.incumbent
        rec["minutes"] = round(self.pl.minutes_used() - t0, 3)
        atomic_write_json(path, rec)
        return rec

    def _llm_error(self, rec: dict, e: Exception, *, early: bool) -> None:
        from .ledger import BudgetExceeded
        from .llm import LLMError
        if isinstance(e, BudgetExceeded):
            rec["error"] = f"budget: {e}"
        elif isinstance(e, LLMError):
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rec["refused"] = not e.transient
            rec["transient"] = bool(e.transient)
            if e.transient and early:
                raise _Transient from e
        else:
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"

    def _run_stage(self, rec: dict) -> None:
        spec = self.pl.spec
        cols = list(spec.text_cols or [])
        if not cols:
            rec["skipped"] = "no text columns"
            return
        if self.pl.llm is None or getattr(self.pl.llm, "ledger", None) is None:
            rec["skipped"] = "no LLM"
            return
        frames = _labelled_frames(self.run_dir)
        items = unique_items(frames, cols)
        rec["labelled_items"] = len(items)
        if len(items) > MAX_ITEMS:
            rec["skipped"] = f"{len(items)} unique labelled items > {MAX_ITEMS}"
            return
        if self.minutes_left() <= 0:
            rec["skipped"] = "no time share left"
            return
        led = self.pl.llm.ledger
        # 1. rubric
        msgs = self.rubric_messages(frames, cols)
        atomic_write_json(self.dir / "prompts" / "01_rubric.json", msgs)
        try:
            res = self.pl.llm.chat("pro", msgs, max_tokens=RUBRIC_TOKENS, temperature=TEMPERATURE,
                                   purpose="rubric", schema=RubricReply)
        except Exception as e:  # noqa: BLE001 - recorded; the planner starts without rubric features
            self._llm_error(rec, e, early=True)
            return
        if res.parsed is None:
            rec["error"] = f"skipped: {res.error}"
            return
        attrs = [a.model_dump() for a in res.parsed.attributes]
        rec["attributes"] = attrs
        atomic_write_json(self.dir / "frozen_prompt.json",
                          {"system": batch_messages(attrs, ["<item>"])[0]["content"], "batch": BATCH,
                           "max_tokens": ANNOT_TOKENS, "temperature": 0.0, "role": "flash"})
        # 2. pilot + projection
        keys = list(items)
        order = np.random.default_rng(self.seed).permutation(len(keys))
        pilot_keys = [keys[i] for i in order[:PILOT]]
        rest_keys = [keys[i] for i in order[PILOT:]]
        spent0, s0 = led.spent()[0], time.time()
        try:
            pilot, st = annotate(self.pl.llm, attrs, {k: items[k] for k in pilot_keys}, purpose="rubric_pilot")
        except Exception as e:  # noqa: BLE001
            self._llm_error(rec, e, early=True)
            return
        cost = led.spent()[0] - spent0
        secs = time.time() - s0
        sample = [items[k] for k in pilot_keys[:BATCH]]
        worst_batch = worst_case_batch_cny(self.pl.llm, attrs, sample)
        per_item = cost / len(pilot_keys) if cost > 0 else worst_batch / BATCH
        n_test = int(json.loads((self.run_dir / "manifest.json").read_text(encoding="utf-8")).get("test_rows", 0)) \
            if (self.run_dir / "manifest.json").exists() else 0
        test_hold = worst_batch * ((n_test + BATCH - 1) // BATCH) * TEST_MARGIN
        rest_cost = per_item * len(rest_keys)
        caps = led.caps
        allowed = Decimal(str(self.cost_share)) * max(Decimal(0), caps.task - led.spent()[0])
        rest_min = secs / 60.0 * len(rest_keys) / max(1, len(pilot_keys))
        rec["pilot"] = {**st, "cny": str(cost), "seconds": round(secs, 1)}
        rec["projection"] = {"rest_items": len(rest_keys), "rest_cny": str(rest_cost.quantize(Decimal("1e-6"))),
                             "test_rows": n_test, "test_hold_cny": str(test_hold.quantize(Decimal("1e-6"))),
                             "allowed_cny": str(allowed.quantize(Decimal("1e-6"))),
                             "rest_minutes": round(rest_min, 2), "minutes_left": round(self.minutes_left(), 2)}
        if rest_cost + test_hold > allowed:
            rec["stop"] = "cost projection above the stage's share of the budget left"
            return
        if self.cost_limit is not None and cost + rest_cost > self.cost_limit:
            rec["projection"]["cost_limit_cny"] = str(self.cost_limit)
            rec["stop"] = "cost projection above the caller's spend limit"
            return
        if rest_min + self._estimate() > self.minutes_left():
            rec["stop"] = "time projection above the stage's time share"
            return
        # 3. hold the test rows' cost until the package stage
        hold_p = self.dir / "hold.json"
        if hold_p.exists():  # a crash after the hold and before the record: that hold is replaced, not doubled
            led.release(json.loads(hold_p.read_text(encoding="utf-8"))["call_id"])
        try:
            rec["hold"] = {"call_id": led.hold(test_hold, purpose="rubric_test_hold"), "cny": str(test_hold)}
        except Exception as e:  # noqa: BLE001
            rec["stop"] = f"test hold refused: {e}"
            return
        atomic_write_json(hold_p, rec["hold"])
        # 4. remaining labelled items
        try:
            rest, st2 = annotate(self.pl.llm, attrs, {k: items[k] for k in rest_keys}, purpose="rubric")
        except Exception as e:  # noqa: BLE001
            self._llm_error(rec, e, early=False)
            self._release(rec)
            return
        scores = {**pilot, **rest}
        failed = 1.0 - len(scores) / max(1, len(keys))
        rec["annotation"] = {"items": len(keys), "scored": len(scores), "failed_share": round(failed, 4),
                             "failed_batches": st["failed_batches"] + st2["failed_batches"]}
        if failed > MAX_FAILED:
            rec["stop"] = f"{failed:.0%} of the items unscored (> {MAX_FAILED:.0%})"
            self._release(rec)
            return
        spath = self.dir / SCORES
        write_scores(spath, scores, keys, len(attrs))
        # 5. test the features against the incumbent
        op = {"op": "rubric", "file": str(spath.resolve()), "cols": cols, "attrs": len(attrs)}
        self.test_features(op, rec)
        hyp = rec.get("hypothesis") or {}
        if hyp.get("status") != "confirmed":
            self._release(rec)

    def _release(self, rec: dict) -> None:
        h = rec.get("hold")
        if h and not h.get("released"):
            self.pl.llm.ledger.release(h["call_id"])
            h["released"] = True


class _Transient(Exception):
    pass


def run_rubric(planner, **kw) -> dict:
    """Run the rubric stage once for this run (see the module docstring)."""
    return RubricStage(planner, **kw).run()


# ----------------------------------------------------------------------------- after the lock

def prepare_test(run_dir: Path, exp_id: str, client) -> dict:
    """Package stage, after the model lock. If `exp_id` uses the rubric op: release the hold, score the test
    items with the frozen rubric and prompt, write `rubric/test_scores.parquet`. Otherwise release the hold
    unused. Raises RubricError when the test rows cannot be scored (the package stage then ships the floor)."""
    run_dir = Path(run_dir)
    rp = run_dir / SUBDIR / RECORD
    rec = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    hold = rec.get("hold") or {}
    op = rubric_op_of(run_dir, exp_id)
    out = {"uses_rubric": op is not None, "hold_released": False}
    if hold.get("call_id") and not hold.get("released") and client is not None:
        out["hold_released"] = client.ledger.release(hold["call_id"])
    if op is None:
        return out
    tp = run_dir / SUBDIR / TEST_SCORES
    if tp.exists():
        return {**out, "test_scores": str(tp), "reused": True}
    if client is None:
        raise RubricError("the selected model uses rubric scores but no LLM is available to score the test rows")
    attrs = rec.get("attributes")
    if not attrs or len(attrs) != int(op["attrs"]):
        raise RubricError("rubric record missing or does not match the selected model's op")
    from .seal import load_sealed_test
    test = load_sealed_test(run_dir)
    texts = rubric_items(test, op["cols"])
    items: dict[str, str] = {}
    for t in texts:
        items.setdefault(rubric_key(t), t)
    scores, st = annotate(client, attrs, items, purpose="rubric_test")
    failed = 1.0 - len(scores) / max(1, len(items))
    if failed > MAX_FAILED:
        raise RubricError(f"{failed:.0%} of the test items unscored")
    write_scores(tp, scores, list(items), len(attrs))
    return {**out, "test_scores": str(tp), "items": len(items), "scored": len(scores), **st}
