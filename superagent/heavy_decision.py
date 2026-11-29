"""LLM-decided heavy stage (s82).

The evidence gate (ladder.escalation_gate) measures whether a cheap probe beats the floor. Before s82 a passing gate
ran a fixed list of large fine-tunes (ladder.heavy_rungs, a rule we wrote). Now, when an LLM is available
(hybrid+), the agent decides itself, in two calls:

  1. proposer: sees the evidence (floor and probe scores on the run's own folds, paired gain and its standard error),
     the time left for the stage, and every large fine-tune the menu admits on THIS machine with its time and
     memory estimate (ladder.heavy_options). It answers: escalate or not, which options (at most two, in order),
     and why.
  2. devil's advocate: sees the same facts and the proposer's decision, and must make the strongest case against
     it. It may overturn the decision only when it cites a specific number from the facts (LLM self-critique
     without new evidence tends to flip correct answers; requiring a cited number keeps the critic honest).

The result (both replies, the final decision, and why) is written to planner_heavy/decision.json, and the chosen
rungs carry the reasoning as their hypothesis text. Without an LLM (ladder strategy, outage, refusal) the fixed rule
runs, as before. The paired gate still judges every heavy experiment. No task, dataset or file name is shown.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

MAX_CHOICES = 2
MAX_TOKENS = 1200
TEMPERATURE = 0.0
DECISION_FILE = "decision.json"
# s82 replay: the critic dropped a rung that fit, reading the cautious time estimates as tight. Measured ratios
# (actual / estimated minutes): e5-large-v2 36/61 (RTX 3060), bge-small 9.5/13.7, DeBERTa-v3-large diff 40.4/71.6
# and cross 39.1/75.0 (RTX 4090). Stated to both calls; the estimator itself stays an upper bound.
EST_NOTE = ("est_minutes are deliberately cautious upper bounds: measured fine-tunes on this agent took 52-70% of "
            "their estimate.")


class HeavyChoice(BaseModel):
    escalate: bool
    choose: list[str] = Field(default_factory=list)
    reason: str = ""


class HeavyCritique(BaseModel):
    objection: str
    evidence: str = ""
    verdict: Literal["uphold", "revise"]
    escalate: bool | None = None
    choose: list[str] | None = None
    reason: str = ""


SYSTEM = (
    "You are the decision maker of an autonomous machine-learning agent. You decide whether to spend part of the "
    "run's time budget on large pretrained-model fine-tunes, and which ones. Decide from the facts given only. "
    "Reply with a JSON object only.")

ASK = (
    "Decide now. Escalate only if the evidence suggests a large model will beat what the cheap models reach, and "
    "only with options whose estimated minutes fit the time left (their sum must fit). Choose at most "
    f"{MAX_CHOICES} options, in the order to run them. Every result must still pass the paired gate against the "
    "incumbent, and the stage stacks its results with the floor automatically.\n"
    'Reply: {"escalate": true|false, "choose": ["<option id>", ...], "reason": "<two or three sentences citing '
    'the numbers you used>"}')

CRITIC = (
    "Another analyst made the decision below from the same facts. Act as a devil's advocate: make the strongest "
    "case AGAINST this decision (wrong to escalate or not to escalate, a better option, too slow, too much memory, "
    "a gain within noise). Then give a verdict. You may answer \"revise\" ONLY if your objection rests on a "
    "specific number in the facts, and you must quote that number in \"evidence\". Otherwise answer \"uphold\".\n"
    'Reply: {"objection": "<the strongest case against>", "evidence": "<the number(s) from the facts it rests '
    'on, or empty>", "verdict": "uphold"|"revise", "escalate": <revised, only if revise>, "choose": [<revised '
    'option ids, only if revise>], "reason": "<one or two sentences>"}')


def facts(spec, gate: dict, floor_cv: dict, probe_cv: dict | None, options: list[dict], minutes_left: float,
          hw: dict) -> dict:
    """The facts both calls see. Structure and numbers only; no names."""
    return {
        "task": {"modality": spec.modality, "metric": spec.metric, "n_classes": len(spec.classes),
                 "n_train_rows": (spec.n_rows or {}).get("train"), "text_columns": len(spec.text_cols or [])},
        "floor": floor_cv,
        "probe": probe_cv,
        "evidence_gate": _gate_facts(gate),
        "time": {"minutes_left_for_this_stage": round(minutes_left, 1),
                 "note_on_estimates": EST_NOTE},
        "hardware": {"gpu_memory_limit_gb": hw.get("vram_guard_gb"), "cuda": hw.get("cuda")},
        "options": [{"id": o["id"], "what": o["what"], "est_minutes": o["est_minutes"],
                     "est_vram_gb": o["est_vram_gb"]} for o in options],
    }


def _gate_facts(gate: dict) -> dict:
    """The gate in unambiguous words (s82 replay: the bare threshold `n_se: 1.0` was read by both calls as the
    measured strength, though the gain was 5.8 standard errors)."""
    gain, se = gate.get("gain"), gate.get("se")
    return {"probe_gain_over_floor": None if gain is None else round(float(gain), 4),
            "standard_error_of_that_gain": None if se is None else round(float(se), 4),
            "gain_measured_in_standard_errors": round(float(gain) / float(se), 1) if gain is not None and se else None,
            "threshold_to_pass_in_standard_errors": gate.get("n_se"),
            "passed": gate.get("escalate"), "basis": gate.get("basis")}


def _messages(f: dict) -> list[dict]:
    body = {k: v for k, v in f.items() if not k.startswith("_")}
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "FACTS:\n" + json.dumps(body, indent=1) + "\n\n" + ASK}]


def _critic_messages(f: dict, first: HeavyChoice) -> list[dict]:
    body = {k: v for k, v in f.items() if not k.startswith("_")}
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "FACTS:\n" + json.dumps(body, indent=1) + "\n\nDECISION:\n"
             + json.dumps(first.model_dump(), indent=1) + "\n\n" + CRITIC}]


def clean_choice(escalate: bool, choose: list[str] | None, options: list[dict], minutes_left: float) -> dict:
    """Keep known option ids, no duplicates, at most MAX_CHOICES, and only while their estimated minutes fit."""
    by_id = {o["id"]: o for o in options}
    kept, dropped, used = [], [], 0.0
    for c in choose or []:
        if c not in by_id or c in kept:
            dropped.append({"id": c, "why": "unknown or duplicate option"})
            continue
        if len(kept) >= MAX_CHOICES:
            dropped.append({"id": c, "why": f"more than {MAX_CHOICES} choices"})
            continue
        m = float(by_id[c]["est_minutes"] or 0.0)
        if used + m > minutes_left:
            dropped.append({"id": c, "why": f"estimate {m:.1f} min does not fit {minutes_left - used:.1f} min left"})
            continue
        kept.append(c)
        used += m
    return {"escalate": bool(escalate and kept), "choose": kept, "dropped": dropped}


def _cites_number(evidence: str) -> bool:
    return bool(re.search(r"\d", evidence or ""))


def decide(llm, f: dict, options: list[dict], minutes_left: float) -> dict:
    """Two calls (proposer, devil's advocate). Returns the decision record; raises nothing for LLM problems
    (record["error"] set, record["final"] None -> the caller runs the fixed rule)."""
    from .ledger import BudgetExceeded
    from .llm import LLMError
    rec: dict = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "facts": {k: v for k, v in f.items()
                                                                        if not k.startswith("_")},
                 "first": None, "critic": None, "final": None, "overturned": False, "error": None}
    try:
        r1 = llm.chat("pro", _messages(f), max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                      purpose="heavy_decision", schema=HeavyChoice)
    except (LLMError, BudgetExceeded) as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return rec
    if r1.parsed is None:
        rec["error"] = f"proposer reply unusable: {r1.error}"
        return rec
    first: HeavyChoice = r1.parsed
    rec["first"] = first.model_dump()
    final = clean_choice(first.escalate, first.choose, options, minutes_left)
    final["reason"] = first.reason
    final["by"] = "proposer"
    try:
        r2 = llm.chat("pro", _critic_messages(f, first), max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                      purpose="heavy_critic", schema=HeavyCritique)
        crit: HeavyCritique | None = r2.parsed
    except (LLMError, BudgetExceeded) as e:  # the proposer's decision stands without a critique
        crit = None
        rec["critic_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    if crit is not None:
        rec["critic"] = crit.model_dump()
        if crit.verdict == "revise":
            if not _cites_number(crit.evidence):
                rec["critic_ignored"] = "revise without a cited number from the facts"
            else:
                esc = first.escalate if crit.escalate is None else crit.escalate
                ch = first.choose if crit.choose is None else crit.choose
                rev = clean_choice(esc, ch, options, minutes_left)
                if (rev["escalate"], rev["choose"]) != (final["escalate"], final["choose"]):
                    final = {**rev, "reason": crit.reason or crit.objection, "by": "devil's advocate"}
                    rec["overturned"] = True
    rec["final"] = final
    return rec


def load(heavy_dir: Path) -> dict | None:
    p = Path(heavy_dir) / DECISION_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save(heavy_dir: Path, rec: dict) -> None:
    from .state import atomic_write_json
    Path(heavy_dir).mkdir(parents=True, exist_ok=True)
    atomic_write_json(Path(heavy_dir) / DECISION_FILE, rec)
