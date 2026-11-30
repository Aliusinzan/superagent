"""Planner, strategies S1 (menu) and S2 (diagnosis-driven hypotheses) (module 2.10).

One round:
  1. Stop rules, checked first: two `stop` answers, four non-confirmed rounds in a row (twice that while less
     than EARLY_SHARE of the time budget is used, so a cheap early run of misses does not end a long search),
     EMPTY_ROUNDS rounds in a row in which nothing ran (every proposal refused or skipped, queue empty; such
     rounds do not count as non-confirmed), 80% of the time budget, the cost governor's planner stop (90% of a
     cap), or `max_rounds`. With `min_stop_share` > 0 (hybrid+: config.yaml `planner.min_stop_share`), a `stop`
     answer given before that share of the time budget is used is declined (outcome `stop_declined`, not
     counted): the prompt says so, and a round of only declined stops runs the fallback like an empty round.
     The same guard holds back the non-confirmed-rounds stop (s78: a 60-min coupon search ended at 10 min on
     8 misses in a row): the streak keeps counting, and the stop fires at the first check past that share.
  2. Compressed state: profile digest, structure summary, top five of the leaderboard (CV on non-holdout folds,
     val score), last three attempts, failed configs, budget left, and (unless `diagnostics=False`, mode 4.2)
     the incumbent's diagnostics digest. Nothing computed on the internal holdout reaches the prompt.
  3. Two independent proposals: two `pro` calls at temperature 0.7 that do not see each other (slot A / slot B
     in the prompt, which also keeps their cache keys apart). Each proposal cites evidence and predicts a gain
     (metric units, positive = better, whatever the metric's direction).
  4. Every proposal passes `menu.admit` (schema, switches, data, hardware) and a duplicate check; refusals become
     failed configs in the next state (a duplicate refusal names the experiment or queued proposal it matches and,
     when the menu rewrote the config, the runner it became). With a `fallback` (hybrid+: the default ladder), a
     round with nothing admissible runs the fallback's next unrun config instead of counting as empty. Admitted proposals plus the queue compete on expected gain per minute
     (predicted gain / menu time estimate); the best runs, the rest wait in the queue (at most QUEUE_MAX).
  5. The hypothesis is written to `hypotheses.jsonl` as `open`, the experiment runs, and the S7 paired gate
     against the incumbent closes it: `confirmed` (gate accepts; the candidate becomes the incumbent),
     `refuted` (mean paired difference <= 0 in the better direction) or `inconclusive` (positive but the 80%
     lower bound is not above zero, or the run failed).

Files (run dir): `hypotheses.jsonl` (open + close lines per id), `planner/rounds.jsonl` (one line per finished
round; resume replays it), `planner/inflight.json` (the decided round whose experiment is running; a
resume finishes it without new LLM calls), `planner/queue.json`, `planner/prompts/<round>_<slot>.json` (what the model saw).

Diversity (s84, hybrid+ `diversity_rounds`): after that many non-confirmed runs in a row of one model kind
(`model_kind`: family, + backend for gbdt), admission refuses that kind (stage `diversity`) and the state says so,
until a run of another kind; a round left empty by it runs the fallback ladder's next rung of another kind.

Codegen (3.2, restricted until K2): with `codegen` on (config.yaml `planner.codegen`), a proposal may be
`{"action": "codegen", "config": <tabular base config>, "codegen": {"kind": "make_features"|"augment",
"brief": "..."}}`. The base config passes the menu; the round then runs `codegen.Codegen.attempt` (its own gates
and repairs) and the result is gated against the incumbent like any experiment. At most `codegen_max` codegen
rounds per run.
The LLM object only needs `chat(role, messages, *, max_tokens, temperature, purpose, schema)` returning an
object with `parsed` / `skipped` (superagent.llm.LLMClient). Budget errors from it end the loop.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy import stats

from .evaluate import GATE_CONFIDENCE, paired_gate
from .ledger import BudgetExceeded
from .metrics import get_metric
from .state import append_jsonl, atomic_write_json, read_jsonl

TEMPERATURE = 0.7
STOP_ANSWERS = 2          # two `stop` answers end the loop
MAX_REJECTIONS = 4        # four non-confirmed rounds in a row end the loop ...
EARLY_SHARE = 0.5         # ... or twice that many while less than this share of the time budget is used
MIN_STOP_SHARE = 0.5      # hybrid+ default: no LLM stop and no non-confirmed stop before this share of the budget
EMPTY_ROUNDS = 3          # rounds in a row with nothing run (all proposals refused / skipped) end the loop
TIME_FRACTION = 0.80      # stop at 80% of the time budget
MAX_ROUNDS = 30           # round limit (the random policy arm, 4.1, gets the same); the hybrid+ floor of the cap
ROUNDS_PER_HOUR = 15      # hybrid+ (s81, user 2026-11-29): cap = max(MAX_ROUNDS, this x budget hours)
DIVERSITY_ROUNDS = 8      # hybrid+ (s84): this many non-confirmed runs in a row of one model kind -> that kind is
                          # refused until a run of another kind (s83 coupon: 180 of 184 experiments were LightGBM variants)
DETECTABLE_WINDOW = 5     # hybrid+ (s85): the gate's detectable gain = t(GATE_CONFIDENCE, n-1) x median paired se of
DETECTABLE_MIN = 2        # the last DETECTABLE_WINDOW gated runs (needs DETECTABLE_MIN of them); proposals predicting
                          # less are refused (stage `detectable`). s83 headlines: stack C sweeps predicted +0.0002.


def model_kind(cfg: dict | None) -> str:
    """The model kind the diversity rule counts: the family; gbdt / mixed_gbdt with their backend; pairwise with
    its base's kind. Hyperparameters, encoders and feature_ops do not make a new kind."""
    if not isinstance(cfg, dict):
        return "?"
    fam = str(cfg.get("family"))
    if fam in ("gbdt", "mixed_gbdt"):
        return f"{fam}/{cfg.get('backend') or 'lightgbm'}"
    if fam == "pairwise":
        return f"pairwise/{model_kind(cfg.get('base'))}"
    return fam


def round_cap(budget_min: float, per_hour: float = ROUNDS_PER_HOUR) -> int:
    """Round limit scaled with the time budget: s80c headlines hit 30 rounds after ~100 of 420 minutes
    (CNY ~0.07 per round). Time (80% line), the cost governor and the stop rules still end the loop first."""
    return max(MAX_ROUNDS, int(round(per_hour * float(budget_min) / 60.0)))
QUEUE_MAX = 3
MIN_MINUTES = 0.1         # floor on the time estimate in gain per minute
SLOTS = ("A", "B")
CODEGEN_MAX = 3           # codegen rounds per run while the hatch is restricted (K2 not yet decided)
CODEGEN_EXTRA_MIN = 2.0   # dry runs and repairs on top of the base config's estimate

SYSTEM_PROMPT = """You are the planner of an AutoML agent for one classification task.
Each round you propose ONE next experiment (or stop). Another planner proposes independently; the agent runs the
proposal with the best predicted gain per minute. A proposal replaces the incumbent only if it wins a paired-fold
test on the same cross-validation folds, so propose changes you expect to beat the incumbent fold by fold.

Rules:
- `config` must be one menu config (JSON) from the menu below; `family` selects it. Unknown keys are rejected.
- Cite concrete evidence from the state (a leaderboard row, a diagnostic slice, a structure hint, a failure).
- `predicted_gain` is the expected improvement over the incumbent in metric units, positive = better
  (e.g. 0.005 = half a point of accuracy). Be calibrated: most changes gain little or nothing.
- Do not repeat a config that is already on the leaderboard or in the failed list.
- Answer `{"action": "stop", ...}` when you expect no remaining menu config to beat the incumbent.

Reply with only a JSON object:
{"action": "experiment" | "stop", "config": {...} | null, "hypothesis": "...", "evidence": "...",
 "predicted_gain": 0.0, "est_minutes": null}
"""


CODEGEN_PROMPT = """
Codegen (restricted, at most {left} more this run): when no menu config can express a needed transformation,
answer {{"action": "codegen", "config": <a tabular base config: gbdt | mixed_gbdt | linear>,
"codegen": {{"kind": "make_features" | "augment", "brief": "<what the function must compute and why>"}}, ...}}.
make_features(df) returns new per-row columns (each row from that row alone; no label); augment(X, y) adds
training rows. Another model then writes the function; it must pass parse, import, sandboxed dry-run and output
checks, then the same paired-fold test. Prefer menu configs and feature_ops when they can express the idea.
"""


class CodegenRequest(BaseModel):
    kind: Literal["make_features", "augment"]
    brief: str = Field(..., min_length=1, max_length=2000)


class Proposal(BaseModel):
    action: Literal["experiment", "stop", "codegen"]
    config: dict | None = None
    codegen: CodegenRequest | None = None
    hypothesis: str = Field("", max_length=2000)
    evidence: str = Field("", max_length=2000)
    predicted_gain: float = 0.0
    est_minutes: float | None = None

    @model_validator(mode="after")
    def _complete(self):
        if self.action == "codegen" and self.codegen is None:
            raise ValueError("a codegen proposal needs a codegen request {kind, brief}")
        if self.action in ("experiment", "codegen"):
            if not self.config:
                raise ValueError("an experiment proposal needs a config")
            if not self.hypothesis.strip() or not self.evidence.strip():
                raise ValueError("an experiment proposal needs a hypothesis and evidence")
        return self


def config_key(cfg: dict) -> str:
    """Identity of a runner config for duplicate checks (name/hypothesis do not count)."""
    c = {k: v for k, v in cfg.items() if k not in ("name", "hypothesis")}
    return hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def normalised_keys(cfg: dict) -> set[str]:
    """Keys of a config as written and as the menu would hand it to the executor (defaults filled in), so a raw
    floor config and the same config proposed through the menu count as one."""
    keys = {config_key(cfg)}
    if cfg.get("family") == "pair_tfidf":  # the floor's runner, stored bare: also its defaults-filled form, which
        # is what pairwise difference + tfidf_linear (menu default knobs) becomes
        full = {"C": 1.0, "word_ngrams": [1, 2], "char_ngrams": [3, 5], "max_features": 200_000, "seed": 42}
        full.update({k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()})
        keys.add(config_key(full))
    from .menu import MenuRejected, parse
    try:
        c = parse({k: v for k, v in cfg.items() if k not in ("name", "hypothesis")})
    except MenuRejected:
        return keys
    from .menu import shared_runner_keys
    try:
        r = shared_runner_keys(c, c.to_runner())
    except MenuRejected:
        return keys
    keys.add(config_key(r))
    return keys


def menu_digest(switches: dict | None = None, spec=None, profile: dict | None = None) -> str:
    """Compact text form of the menu schema: one line per field, switched-off families left out. With a task spec,
    families the task's data cannot feed are left out too (menu.family_fit), and the registered encoders with
    cached weights are listed for the `model` field."""
    from .menu import FLOOR_FAMILIES, describe, family_fit, load_switches
    switches = load_switches() if switches is None else switches
    defs = describe()["$defs"]
    fit = family_fit(spec, profile) if spec is not None else {}

    def ftype(p: dict) -> str:
        if "$ref" in p:
            return p["$ref"].split("/")[-1]
        if "anyOf" in p:
            return " | ".join(ftype(x) for x in p["anyOf"])
        if "enum" in p:
            return "|".join(map(str, p["enum"]))
        if "const" in p:
            return json.dumps(p["const"])
        if p.get("type") == "array":
            it = p.get("items", {})
            inner = "|".join(r["$ref"].split("/")[-1] for r in it.get("oneOf", [])) if "oneOf" in it else ftype(it)
            return f"list[{inner}]"
        t = p.get("type", "any")
        rng = [f"{k}={p[k]}" for k in ("minimum", "maximum", "exclusiveMinimum", "maxItems") if k in p]
        return t + (f" ({', '.join(rng)})" if rng else "")

    lines = []
    for name, d in sorted(defs.items()):
        props = d.get("properties", {})
        fam = (props.get("family") or {}).get("const") or ((props.get("family") or {}).get("enum") or [None])[0]
        if fam and fam not in FLOOR_FAMILIES and not switches.get(fam, False):
            continue
        if fam and fit.get(fam) == "hide":
            continue
        head = f"family={fam}" if fam else name
        if fam and fit.get(fam) == "pair_base":
            head += " (no tabular columns here: only as a pairwise base, text_repr stats)"
        fields = []
        for k, p in props.items():
            if k in ("name", "hypothesis", "family"):
                continue
            s = f"{k}: {ftype(p)}"
            if "default" in p and p["default"] not in (None, [], {}):
                s += f" = {json.dumps(p['default'])}"
            if k in d.get("required", []):
                s += " (required)"
            fields.append(s)
        desc = "" if fam else " ".join((d.get("description") or "").split())
        lines.append(f"{head}: " + "; ".join(fields) + (f"  -- {desc}" if desc else ""))
        if fam in ("gbdt", "mixed_gbdt"):
            from .menu import BACKEND_DEFAULTS
            per = "; ".join(f"{b} {v['n_estimators']} trees, lr {v['learning_rate']}"
                            for b, v in BACKEND_DEFAULTS.items() if v)
            lines.append(f"  ({fam}: n_estimators / learning_rate left out -> backend defaults: {per}; "
                         "lightgbm uses the field defaults)")
    if spec is not None:
        from .menu import usable_encoders
        enc = usable_encoders(spec)
        if enc:
            lines.append("ENCODERS for `model` (registered, weights cached; any other name is refused): "
                         + "; ".join(f"{k}: {', '.join(v)}" for k, v in enc.items()))
    return "\n".join(lines)


def _short_json(obj: Any, n: int = 400) -> str:
    s = json.dumps(obj, sort_keys=True, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."


class Planner:
    def __init__(self, run_dir: Path, llm, *, incumbent: str = "floor", t_budget_min: float = 240.0,
                 t_start: float | None = None, max_rounds: int = MAX_ROUNDS, diagnostics: bool = True,
                 timeout_s: float = 3600.0, hw: dict | None = None, switches: dict | None = None,
                 clock=time.time, max_tokens: int = 1500, slots: tuple[str, ...] = SLOTS,
                 max_rejections: int = MAX_REJECTIONS, subdir: str = "planner", exp_prefix: str = "p",
                 hyp_prefix: str = "h", codegen: bool | None = None, codegen_max: int | None = None,
                 role: str = "pro", whitelist=None, cost_stop_cny: float | None = None, prompt_note: str = "",
                 max_empty_rounds: int = EMPTY_ROUNDS, fallback=None, min_stop_share: float = 0.0,
                 diversity_rounds: int = 0, min_detectable: bool = False):
        """role: LLM role asked for proposals. whitelist: callable(runner) -> refusal reason or None, applied
        after the menu admits a config (mode 4.3). cost_stop_cny: stop once the task ledger has spent this much
        (a hard line below the caps). prompt_note: appended to the system prompt. fallback: an object with
        `next_config()` and a `used` name set (ladder.LadderProposer): when a round has nothing to run, its next
        admissible unrun config runs instead (source "ladder"), so the empty-round stop fires only once the
        fallback is used up. min_stop_share: `stop` answers count only once this share of the time budget is
        used (0 = always; s77: a 240-min headlines search stopped at 12 min with the large fine-tune untried)."""
        self.run_dir = Path(run_dir)
        self.min_stop_share = float(min_stop_share)
        self.diversity_rounds = int(diversity_rounds)  # 0 = off (ladder, heavy and other fixed proposers)
        self.min_detectable = bool(min_detectable)  # False = off (fixed proposers predict no gain)
        self.role = role
        self.whitelist = whitelist
        self.cost_stop_cny = cost_stop_cny
        self.prompt_note = prompt_note
        self.dir = self.run_dir / subdir
        self.slots = tuple(slots)
        self.max_rejections = int(max_rejections)
        self.max_empty_rounds = int(max_empty_rounds)
        self.fallback = fallback
        self.exp_prefix, self.hyp_prefix = exp_prefix, hyp_prefix
        self.subdir = subdir
        self.source = "planner"   # written into open hypothesis lines; the analyst and random policy override
        self.llm_error: str | None = None
        self.llm_transient = False  # the error was an outage (retryable), not a refusal: the caller may retry
        self.stopped: str | None = None
        self.dir.mkdir(parents=True, exist_ok=True)
        self.llm = llm
        self.clock = clock
        self.t_budget_min = float(t_budget_min)
        self.t_start = float(t_start) if t_start is not None else clock()
        self.max_rounds = int(max_rounds)
        self.diagnostics = diagnostics
        self.timeout_s = float(timeout_s)
        self.hw, self.switches = hw, switches
        self.max_tokens = int(max_tokens)
        pcfg = _planner_config()
        self.codegen = bool(pcfg.get("codegen", False)) if codegen is None else bool(codegen)
        self.codegen_max = int(pcfg.get("codegen_max", CODEGEN_MAX)) if codegen_max is None else int(codegen_max)
        self.codegen_used = 0

        from .task import TaskSpec
        self.spec = TaskSpec.from_json((self.run_dir / "spec.json").read_text(encoding="utf-8"))
        self.metric = get_metric(self.spec.metric)
        self.profile = self._read_json("profile.json") or {}
        self.structure = self._read_json("structure.json") or {}

        # restored from finished rounds (resume)
        self.incumbent = incumbent
        self.round = 0
        self.stop_answers = 0
        self.rejections = 0
        self.empty_rounds = 0
        self.failed: list[dict] = []
        self.attempts: list[dict] = []
        for r in read_jsonl(self.dir / "rounds.jsonl"):
            self.round = r["round"]
            self.incumbent = r["incumbent_after"]
            self.stop_answers = r["stop_answers"]
            self.rejections = r["rejections"]
            self.empty_rounds = r.get("empty_rounds", 0)
            self.failed.extend(r.get("failed", []))
            if r.get("attempt"):
                self.attempts.append(r["attempt"])
                if r["attempt"].get("codegen"):
                    self.codegen_used += 1
        an = self._read_json(f"{subdir}/analyst.json")  # analyst refusals (analyst.py) stay in the failed list
        if isinstance(an, dict):
            self.failed[:0] = an.get("failed", [])
        q = self._read_json(f"{subdir}/queue.json")
        self.queue: list[dict] = q if isinstance(q, list) else []

    # ---- helpers ------------------------------------------------------------------------
    def _read_json(self, rel: str):
        p = self.run_dir / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _cv(self, exp_id: str) -> dict | None:
        return self._read_json(f"exps/{exp_id}/cv.json")

    def minutes_used(self) -> float:
        return (self.clock() - self.t_start) / 60.0

    def minutes_left(self) -> float:
        """Minutes until the 80% time line."""
        return TIME_FRACTION * self.t_budget_min - self.minutes_used()

    def _ledger(self):
        return getattr(self.llm, "ledger", None)

    def _proposed_as(self) -> dict[str, dict]:
        """exp_id -> the config as the proposer wrote it (hypotheses.jsonl `proposed_config`)."""
        out = {}
        for h in read_jsonl(self.run_dir / "hypotheses.jsonl"):
            if h.get("status") == "open" and h.get("exp_id") and isinstance(h.get("proposed_config"), dict):
                out[h["exp_id"]] = h["proposed_config"]
        return out

    def leaderboard(self) -> list[dict]:
        rows = []
        proposed = self._proposed_as()
        for d in sorted((self.run_dir / "exps").glob("*")):
            cv = self._cv(d.name)
            res = self._read_json(f"exps/{d.name}/result.json") or {}
            if cv is None or (res and res.get("status") != "ok"):
                continue
            cfg = self._read_json(f"exps/{d.name}/config.json") or res.get("config") or {}
            rows.append({"exp_id": d.name, "family": cfg.get("family"), "cv": round(cv["mean"], 5),
                         "se": round(cv["se"], 5),
                         "val": None if cv.get("val_score") is None else round(cv["val_score"], 5),
                         "minutes": res.get("minutes"), "config": cfg, "incumbent": d.name == self.incumbent})
            pa = proposed.get(d.name)
            if pa is not None and pa.get("family") != cfg.get("family"):
                rows[-1]["proposed_as"] = pa  # the menu rewrote it (e.g. pairwise difference + tfidf -> pair_tfidf)
        rows.sort(key=lambda r: -self.metric.sign * r["cv"])
        return rows

    def seen_labels(self) -> dict[str, str]:
        """Config key -> what already holds it (an experiment, a failed run, a queued proposal), so a duplicate
        refusal can name the match."""
        labels: dict[str, str] = {}
        for f in self.failed:
            if f.get("key"):
                labels[f["key"]] = f"a run that failed in round {f.get('round')}"
        for q in self.queue:
            labels[q["key"]] = f"a queued proposal (round {q.get('proposed_round')}, slot {q.get('slot')})"
        for r in self.leaderboard():
            for k in normalised_keys(r["config"]):
                labels[k] = f"experiment {r['exp_id']} ({r['family']}, cv {r['cv']})"
        return labels

    def _executed_keys(self) -> set[str]:
        """Keys of finished experiments and failed runs (queue not included)."""
        keys: set[str] = set()
        for r in self.leaderboard():
            keys |= normalised_keys(r["config"])
        keys |= {f["key"] for f in self.failed if f.get("key")}
        return keys

    # ---- state --------------------------------------------------------------------------
    def compressed_state(self) -> dict:
        from .profile import _structure_digest
        lb = self.leaderboard()
        led = self._ledger()
        budget = {"minutes_left_before_stop": round(self.minutes_left(), 1),
                  "time_budget_min": self.t_budget_min, "rounds_left": self.max_rounds - self.round,
                  "non_confirmed_in_a_row": self.rejections}
        if not self.stop_allowed():
            budget["stop_accepted_after_min"] = round(self.min_stop_share * self.t_budget_min, 1)
            budget["note"] = ("a stop answer is declined until stop_accepted_after_min of the budget is used: spend the "
                              "time on the strongest untried idea, e.g. a higher-capacity model or a fine-tune whose "
                              "menu estimate fits the minutes left")
        if led is not None:
            t, a = led.spent()
            budget.update(cost_fraction=round(float(led.fraction()), 4),
                          cny_left_task=round(float(led.caps.task - t), 4),
                          cny_left_attempt=round(float(led.caps.attempt - a), 4))
        cols = self.profile.get("columns")
        state = {
            "task": {"metric": self.metric.name, "greater_is_better": self.metric.sign > 0,
                     "modality": self.spec.modality, "n_classes": self.spec.n_classes,
                     "classes": [str(c) for c in self.spec.classes][:20], "rows": self.spec.n_rows,
                     "feature_cols": self.spec.feature_cols[:60], "text_cols": self.spec.text_cols,
                     "image_col": self.spec.image_col},
            "profile": {k: v for k, v in self.profile.items() if k not in ("columns", "structure")},
            "columns": cols if isinstance(cols, (list, dict)) and len(json.dumps(cols, default=str)) < 6000
            else (list(cols)[:60] if cols else None),
            "structure": _structure_digest(self.structure) if self.structure else {},
            "incumbent": self.incumbent,
            "leaderboard_top5": [{**r, "config": _short_json(r["config"], 600),
                                  **({"proposed_as": _short_json(r["proposed_as"], 400)} if "proposed_as" in r else {})}
                                 for r in lb[:5]],
            "last_attempts": self.attempts[-3:],
            "failed_configs": [{"config": _short_json(f["config"], 300), "stage": f["stage"],
                                "reason": f["reason"][:420]} for f in self.failed[-8:]],
            "budget": budget,
            "hints": self._hints(lb),
        }
        blocked = self.blocked_kind()
        if blocked:
            state["diversity"] = {"blocked_kind": blocked, "rule": (
                f"the last {self.diversity_rounds} runs were all {blocked} and none beat the incumbent: {blocked} "
                "configs are refused until a run of another kind. Propose a different family or backend (a stack "
                "of diverse finished runs counts as another kind).")}
        det = self.detectable_gain()
        if det is not None:
            state["gate"] = {"detectable_gain": round(det, 5), "rule": (
                f"the paired gate can only confirm a gain of about {det:.4f} or more (t x the paired se of recent "
                "runs). Proposals whose predicted_gain is below it are refused: propose changes big enough to "
                "show, not fine sweeps of one knob.")}
        if self.diagnostics:
            state["incumbent_diagnostics"] = self._diagnostics_text()
        return state

    def detectable_gain(self) -> float | None:
        """Smallest gain the paired gate is likely to confirm, from the recent runs' paired se; None when the rule
        is off, too few runs were gated, or their spread was zero."""
        if not self.min_detectable:
            return None
        recent = [a for a in self.attempts if a.get("gate_se") is not None and (a.get("gate_n") or 0) >= 2]
        recent = recent[-DETECTABLE_WINDOW:]
        if len(recent) < DETECTABLE_MIN:
            return None
        se = float(np.median([float(a["gate_se"]) for a in recent]))
        if not np.isfinite(se) or se <= 0:
            return None
        n = min(int(a["gate_n"]) for a in recent)
        return float(stats.t.ppf(GATE_CONFIDENCE, n - 1) * se)

    def _hints(self, lb: list[dict]) -> dict:
        """What the menu will admit for this task's data and structure (menu.admissible_hints), plus the finished
        experiments a stack may combine."""
        from .menu import admissible_hints
        h = admissible_hints(self.spec, self.profile or None)
        done = [r["exp_id"] for r in lb if r.get("family") != "stack"]
        if len(done) >= 2:
            h["stack_members_available"] = done[:8]
        return h

    def _diagnostics_text(self) -> str | None:
        from .diagnostics import diagnose_experiment, digest
        p = self.run_dir / "exps" / self.incumbent / "diagnostics.json"
        try:
            d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else \
                diagnose_experiment(self.run_dir, self.incumbent, learning=False)
            return digest(d)
        except Exception as e:  # noqa: BLE001 - diagnostics help the planner; their failure must not stop it
            return f"(diagnostics unavailable: {type(e).__name__}: {str(e)[:200]})"

    def codegen_left(self) -> int:
        return max(0, self.codegen_max - self.codegen_used) if self.codegen else 0

    def messages(self, state: dict, slot: str) -> list[dict]:
        system = SYSTEM_PROMPT + (CODEGEN_PROMPT.format(left=self.codegen_left()) if self.codegen_left() else "")
        if self.prompt_note:
            system += "\n" + self.prompt_note
        user = (f"Proposal slot {slot} of {len(self.slots)} (independent of the other slot).\n\n"
                f"MENU (family: field: type = default):\n"
                f"{menu_digest(self.switches, self.spec, self.profile or None)}\n\n"
                f"STATE:\n{json.dumps(state, indent=1, default=str)}")
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    # ---- one round ----------------------------------------------------------------------
    def blocked_kind(self) -> str | None:
        """The model kind refused this round (DIVERSITY_ROUNDS rule), or None."""
        n = self.diversity_rounds
        if n <= 0 or len(self.attempts) < n:
            return None
        last = self.attempts[-n:]
        kinds = {a.get("kind") for a in last}
        if len(kinds) == 1 and None not in kinds and not any(a.get("outcome") == "confirmed" for a in last):
            return next(iter(kinds))
        return None

    def rejection_limit(self) -> int:
        """Non-confirmed rounds in a row that end the search: doubled while less than EARLY_SHARE of the time
        budget is used (the limit scales with the time actually spent, never with a fixed budget)."""
        early = self.minutes_used() < EARLY_SHARE * self.t_budget_min
        return self.max_rejections * 2 if early else self.max_rejections

    def stop_allowed(self) -> bool:
        return self.minutes_used() >= self.min_stop_share * self.t_budget_min

    def stop_reason(self) -> str | None:
        if self.stop_answers >= STOP_ANSWERS:
            return f"{self.stop_answers} stop answers"
        if self.rejections >= self.rejection_limit() and self.stop_allowed():
            return f"{self.rejections} non-confirmed rounds in a row"
        if self.empty_rounds >= self.max_empty_rounds:
            return f"{self.empty_rounds} rounds in a row with nothing run (all proposals refused or skipped)"
        if self.minutes_used() >= TIME_FRACTION * self.t_budget_min:
            return f"{TIME_FRACTION:.0%} of the time budget used"
        led = self._ledger()
        if led is not None and not led.planner_allowed():
            return f"cost governor: {float(led.fraction()):.1%} of a cap"
        if led is not None and self.cost_stop_cny is not None and float(led.spent()[0]) >= self.cost_stop_cny:
            return f"cost stop: task ledger at CNY {float(led.spent()[0]):.4f} >= {self.cost_stop_cny:g}"
        if self.round >= self.max_rounds:
            return f"max_rounds {self.max_rounds}"
        return None

    def _admit(self, prop: Proposal, round_no: int, slot: str, seen: set[str] | dict[str, str]) -> dict | str:
        """Return a queue item, or a refusal reason (also recorded as a failed config)."""
        from .menu import MenuRejected, admit
        raw = dict(prop.config)
        raw.setdefault("hypothesis", prop.hypothesis[:2000])
        cg = prop.codegen.model_dump() if prop.action == "codegen" and prop.codegen else None
        if cg is not None:
            from .codegen import TABULAR_FAMILIES
            reason = None
            if not self.codegen:
                reason = "codegen is switched off"
            elif self.codegen_left() - sum(1 for q in self.queue if q.get("codegen")) <= 0:
                reason = f"codegen limit reached ({self.codegen_max} per run)"
            elif raw.get("family") not in TABULAR_FAMILIES:
                reason = f"codegen needs a tabular base config {TABULAR_FAMILIES}, not {raw.get('family')!r}"
            if reason:
                self.failed.append({"config": prop.config, "stage": "codegen", "reason": reason, "round": round_no})
                return f"codegen: {reason}"
        try:
            adm = admit(raw, self.spec, run_dir=self.run_dir, hw=self.hw, switches=self.switches,
                        profile=self.profile or None)
        except MenuRejected as e:
            self.failed.append({"config": prop.config, "stage": e.stage, "reason": e.reason, "round": round_no})
            return f"menu {e.stage}: {e.reason}"
        blocked = self.blocked_kind()
        if blocked and model_kind(adm.runner) == blocked:
            reason = (f"diversity: the last {self.diversity_rounds} runs were all {blocked} with no confirmed gain; "
                      "propose another family or backend first")
            self.failed.append({"config": prop.config, "stage": "diversity", "reason": reason, "round": round_no})
            return reason
        det = self.detectable_gain() if slot != "fallback" else None
        if det is not None and float(prop.predicted_gain) < det:
            reason = (f"detectable: predicted_gain {float(prop.predicted_gain):.5f} < {det:.5f}, the smallest gain "
                      "the paired gate can confirm here; propose a bigger change")
            self.failed.append({"config": prop.config, "stage": "detectable", "reason": reason, "round": round_no})
            return reason
        why = self.whitelist(adm.runner) if self.whitelist is not None else None
        if why:
            self.failed.append({"config": prop.config, "stage": "whitelist", "reason": why, "round": round_no})
            return f"whitelist: {why}"
        key = config_key(adm.runner if cg is None else {**adm.runner, "codegen": cg})
        if key in seen:
            what = seen.get(key) if isinstance(seen, dict) else None
            reason = f"same runner config as {what or 'one already run or queued'}"
            if adm.runner.get("family") != raw.get("family"):
                reason += f"; the menu runs your config as {_short_json(adm.runner, 220)}"
            reason += ". Change the family, base, mode or a hyperparameter."
            self.failed.append({"config": prop.config, "stage": "duplicate", "key": None,
                                "reason": reason, "round": round_no})
            return f"duplicate: {reason}"
        minutes = adm.estimate.get("minutes")
        if minutes is None:
            minutes = prop.est_minutes if prop.est_minutes and prop.est_minutes > 0 else 1.0
        if cg is not None:
            minutes = float(minutes) + CODEGEN_EXTRA_MIN
        if minutes > self.minutes_left():
            self.failed.append({"config": prop.config, "stage": "time", "key": None, "round": round_no,
                                "reason": f"estimate {minutes:.1f} min > {self.minutes_left():.1f} min left"})
            return "time"
        if isinstance(seen, dict):
            seen[key] = f"slot {slot} of round {round_no}"
        else:
            seen.add(key)
        item = {"runner": adm.runner, "key": key, "proposal": prop.model_dump(), "minutes": float(minutes),
                "ratio": float(prop.predicted_gain) / max(float(minutes), MIN_MINUTES),
                "proposed_round": round_no, "slot": slot}
        if cg is not None:
            item["codegen"] = cg
        return item

    def step(self) -> dict | None:
        """Run one round; return its record, or None when a stop rule fires (reason in self.stopped)."""
        reason = self.stop_reason()
        if reason:
            self.stopped = reason
            return None
        rno = self.round + 1
        inflight = self._read_json(f"{self.subdir}/inflight.json")
        if isinstance(inflight, dict) and inflight.get("round") == rno:
            return self._finish_round(rno, inflight)  # resumed mid-round: no new LLM calls for this round
        state = self.compressed_state()
        failed_before = len(self.failed)
        props: list[dict] = []
        for slot in self.slots:
            msgs = self.messages(state, slot)
            atomic_write_json(self.dir / "prompts" / f"{rno:02d}_{slot}.json", msgs)
            try:
                res = self.llm.chat(self.role, msgs, max_tokens=self.max_tokens, temperature=TEMPERATURE,
                                    purpose="planner", schema=Proposal)
            except BudgetExceeded as e:  # includes PlannerStopped
                self.stopped = f"budget: {e}"
                return None
            except Exception as e:  # noqa: BLE001 - API down, revoked key, ...: end the loop cleanly (3.6)
                self.llm_error = f"{type(e).__name__}: {str(e)[:300]}"
                self.llm_transient = bool(getattr(e, "transient", False))
                self.stopped = f"llm error: {self.llm_error}"
                return None
            props.append({"slot": slot, "parsed": res.parsed, "skipped": res.skipped, "replay": res.replay,
                          "error": res.error})

        seen = self.seen_labels()
        fresh, outcomes = [], []
        for p in props:
            prop: Proposal | None = p["parsed"]
            if prop is None:
                outcomes.append({"slot": p["slot"], "outcome": "skipped", "error": p["error"]})
                continue
            if prop.action == "stop" and not self.stop_allowed():
                outcomes.append({"slot": p["slot"], "outcome": "stop_declined", "evidence": prop.evidence[:300]})
                continue
            if prop.action == "stop":
                self.stop_answers += 1
                outcomes.append({"slot": p["slot"], "outcome": "stop", "evidence": prop.evidence[:300]})
                continue
            item = self._admit(prop, rno, p["slot"], seen)
            if isinstance(item, str):
                outcomes.append({"slot": p["slot"], "outcome": "refused", "reason": item[:300]})
            else:
                fresh.append(item)
                outcomes.append({"slot": p["slot"], "outcome": "admitted", "ratio": item["ratio"],
                                 "minutes": item["minutes"]})

        pool = [q for q in self.queue if q["minutes"] <= self.minutes_left()] + fresh
        pool.sort(key=lambda q: (-q["ratio"], q["proposed_round"], q["slot"]))
        chosen = pool[0] if pool else None
        self.queue = pool[1:1 + QUEUE_MAX]
        # fallback only for a truly empty round (every proposal refused or skipped): a `stop` answer is the
        # proposer's judgement that nothing beats the incumbent, not a failure to propose
        if chosen is None and not any(o["outcome"] == "stop" for o in outcomes):
            chosen = self._fallback_item(rno, seen)
            if chosen is not None:
                outcomes.append({"slot": "fallback", "outcome": "admitted", "ratio": chosen["ratio"],
                                 "minutes": chosen["minutes"], "name": chosen["runner"].get("name")})
        # a round where nothing ran is not a refuted hypothesis: it counts toward EMPTY_ROUNDS instead
        self.empty_rounds = self.empty_rounds + 1 if chosen is None else 0
        # the round's decision is on disk before its experiment runs, so a resume after a crash finishes this
        # round instead of asking the LLM again (the prompt carries the clock, so it would miss the cache)
        inflight = {"round": rno, "outcomes": outcomes, "chosen": chosen, "queue": self.queue,
                    "stop_answers": self.stop_answers, "rejections": self.rejections,
                    "empty_rounds": self.empty_rounds, "failed": self.failed[failed_before:]}
        # _finish_round adds the round's refusals (it also does so on resume): drop them here, or the failed list
        # the next prompt shows would hold each refusal twice
        del self.failed[failed_before:]
        atomic_write_json(self.dir / "inflight.json", inflight)
        atomic_write_json(self.dir / "queue.json", self.queue)
        return self._finish_round(rno, inflight)

    def _fallback_item(self, rno: int, seen: dict[str, str]) -> dict | None:
        """The next fallback config that passes admission (menu, duplicate, time), or None when used up. Refused
        fallback configs are skipped quietly: they are not the proposer's ideas, so they stay out of the failed
        list."""
        if self.fallback is None:
            return None
        if getattr(self.fallback, "planner", None) is None:
            self.fallback.planner = self  # the stack rung names the current incumbent
        n0 = len(self.failed)
        item = None
        while item is None:
            cfg = self.fallback.next_config()
            if cfg is None:
                break
            self.fallback.used.add(cfg.get("name"))
            prop = Proposal(action="experiment", config=cfg, predicted_gain=0.0,
                            hypothesis=f"fallback ladder rung {cfg.get('name')}: the round had no admissible proposal",
                            evidence="empty round (every proposal refused, skipped or a duplicate)")
            got = self._admit(prop, rno, "fallback", seen)
            if not isinstance(got, str):
                got["source"] = "ladder"
                item = got
        del self.failed[n0:]
        return item

    def _finish_round(self, rno: int, inflight: dict) -> dict:
        self.queue = inflight["queue"]
        self.stop_answers = inflight["stop_answers"]
        self.rejections = inflight["rejections"]
        self.empty_rounds = inflight.get("empty_rounds", 0)
        new_failed = list(inflight["failed"])
        failed_before = len(self.failed)
        self.failed.extend(new_failed)
        chosen = inflight["chosen"]
        attempt = None if chosen is None else self._run_and_close(chosen, rno)
        rec = {"round": rno, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "proposals": inflight["outcomes"],
               "chosen": None if chosen is None else {k: chosen[k] for k in ("key", "slot", "proposed_round",
                                                                              "ratio", "minutes")},
               "attempt": attempt, "incumbent_after": self.incumbent, "stop_answers": self.stop_answers,
               "rejections": self.rejections, "empty_rounds": self.empty_rounds,
               "failed": self.failed[failed_before:],
               "queue": [q["key"] for q in self.queue], "minutes_used": round(self.minutes_used(), 2)}
        self.round = rno
        append_jsonl(self.dir / "rounds.jsonl", rec)
        (self.dir / "inflight.json").unlink(missing_ok=True)
        return rec

    def _run_and_close(self, item: dict, rno: int) -> dict:
        from .executor import run_experiment
        exp_id = f"{self.exp_prefix}{rno:02d}"
        prop = item["proposal"]
        hid = f"{self.hyp_prefix}{rno:02d}"
        hyp_path = self.run_dir / "hypotheses.jsonl"
        if not any(h.get("id") == hid for h in read_jsonl(hyp_path)):
            append_jsonl(hyp_path, {"id": hid, "status": "open", "round": rno, "exp_id": exp_id,
                                    "incumbent": self.incumbent, "hypothesis": prop["hypothesis"],
                                    "evidence": prop["evidence"], "predicted_gain": prop["predicted_gain"],
                                    "config": item["runner"], "proposed_config": prop.get("config"),
                                    "source": item.get("source", self.source),
                                    "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        prev = self._read_json(f"exps/{exp_id}/result.json")
        cg_info = None
        if item.get("codegen"):
            res, cg_info = self._run_codegen(item, exp_id, rno, hid)
        elif prev and prev.get("status") == "ok" and config_key(prev.get("config", {})) == item["key"]:
            res = prev  # resumed after a crash between the run and the round record
        else:
            res = run_experiment(self.run_dir, exp_id, item["runner"], timeout_s=self.timeout_s)
        close = {"id": hid, "exp_id": exp_id, "incumbent": self.incumbent,
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        attempt = {"round": rno, "exp_id": exp_id, "family": item["runner"].get("family"),
                   "kind": model_kind(item["runner"]),
                   "config": _short_json(item["runner"], 400), "hypothesis": prop["hypothesis"][:300],
                   "predicted_gain": prop["predicted_gain"], "status": res["status"]}
        if cg_info is not None:
            attempt["codegen"] = {k: cg_info.get(k) for k in ("kind", "attempts", "final_stage", "accepted")}
        if res["status"] != "ok":
            err = (res.get("error") or {}).get("message", "")[:300]
            self.failed.append({"config": item["runner"], "stage": "run", "key": item["key"],
                                "reason": f"{res['status']}: {err}", "round": rno})
            close.update(status="inconclusive", reason=f"experiment {res['status']}")
            attempt["outcome"] = "inconclusive (run failed)"
            self.rejections += 1
        else:
            cand = res["cv"]["fold_scores"]
            inc = (self._cv(self.incumbent) or {}).get("fold_scores")
            gate = paired_gate(cand, inc, self.metric)
            if gate["accept"]:
                status = "confirmed"
            elif not np.isfinite(gate["mean_diff"]) or gate["mean_diff"] <= 0:
                status = "refuted"
            else:
                status = "inconclusive"
            close.update(status=status, gate=gate, observed_gain=gate["mean_diff"],
                         cv=res["cv"]["mean"], se=res["cv"]["se"])
            attempt.update(outcome=status, cv=round(res["cv"]["mean"], 5),
                           observed_gain=round(gate["mean_diff"], 5), gate_lower=round(gate["lower"], 5)
                           if np.isfinite(gate["lower"]) else None,
                           gate_se=float(gate["se"]) if np.isfinite(gate["se"]) else None, gate_n=gate["n_pairs"])
            if status == "confirmed":
                self.incumbent = exp_id
                self.rejections = 0
            else:
                self.rejections += 1
        # a crash after these lines but before the round record re-runs this method: never write them twice
        if not any(h.get("id") == hid and h.get("status") != "open" for h in read_jsonl(hyp_path)):
            append_jsonl(hyp_path, close)
        led = self._ledger()
        if led is not None and hasattr(led, "experiment") and not any(
                r.get("exp_id") == exp_id for r in read_jsonl(self.run_dir / "experiments.jsonl")):
            led.experiment({"exp_id": exp_id, "round": rno, "status": res["status"], "hypothesis": hid,
                            "outcome": close["status"], "minutes": res.get("minutes"),
                            "cv": (res.get("cv") or {}).get("mean")})
        self.attempts.append(attempt)
        return attempt

    def _run_codegen(self, item: dict, exp_id: str, rno: int, hid: str) -> tuple[dict, dict]:
        """One codegen round: the gated attempt loop (codegen.py). An LLM or budget error is a failed attempt."""
        from .codegen import Codegen
        cg = item["codegen"]
        try:
            out = Codegen(self.run_dir, self.llm, timeout_s=self.timeout_s).attempt(
                cg["kind"], cg["brief"], item["runner"], exp_id=exp_id, incumbent=self.incumbent,
                extra_record={"round": rno, "hypothesis": hid})
            return out["result"], out["codegen"]
        except Exception as e:  # noqa: BLE001 - the round fails, the loop goes on (stop rules decide)
            msg = f"{type(e).__name__}: {str(e)[:500]}"
            res = {"exp_id": exp_id, "status": "failed:codegen", "error": {"kind": "codegen", "message": msg}}
            return res, {"kind": cg["kind"], "attempts": 0, "final_stage": "error", "accepted": False, "error": msg}

    def run(self) -> dict:
        self.stopped, self.llm_error, self.llm_transient = None, None, False
        while self.step() is not None:
            pass
        out = {"incumbent": self.incumbent, "rounds": self.round, "stop_reason": self.stopped,
               "llm_error": self.llm_error, "llm_transient": self.llm_transient,
               "hypotheses": [h for h in hypotheses(self.run_dir)
                              if str(h.get("exp_id", "")).startswith(self.exp_prefix)],
               "minutes_used": round(self.minutes_used(), 2)}
        atomic_write_json(self.dir / "summary.json", out)
        return out


def _planner_config() -> dict:
    import os
    p = Path(os.environ.get("SA_CONFIG") or Path(__file__).resolve().parents[1] / "config.yaml")
    if not p.exists():
        return {}
    import yaml
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("planner") or {}


def hypotheses(run_dir: Path) -> list[dict]:
    """Merge the open and close lines of hypotheses.jsonl into one record per id (latest status wins)."""
    out: dict[str, dict] = {}
    for h in read_jsonl(Path(run_dir) / "hypotheses.jsonl"):
        out.setdefault(h["id"], {}).update(h)
    return list(out.values())
