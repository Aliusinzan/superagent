"""Analyst call (module 2.13, first half).

One `pro` call before the first planner round turns the profile, structure and floor result into up to
MAX_OPENING opening hypotheses. Each one is an ordinary planner proposal: it passes the same menu admission and
duplicate check (`Planner._admit`), then waits in the planner's queue, where it competes with the round's own
proposals on expected gain per minute and is closed by the same paired gate. Its hypothesis lines carry
`"source": "analyst"`.

Runs once per run: `planner/analyst.json` records the outcome (also on failure), so a resume never pays twice.
An LLM, budget or validation failure is recorded and the planner starts without opening hypotheses; a refusal
(401/403, `refused: true`) ends the LLM for the run, as it does in the planner (cli.search).
"""
from __future__ import annotations

import json
import time

from pydantic import BaseModel, Field

from .ledger import BudgetExceeded
from .llm import LLMError
from .state import atomic_write_json

MAX_OPENING = 3
MAX_TOKENS = 2000      # matches the analyst row of scripts/llm_smoke.py --plan
TEMPERATURE = 0.3
RECORD = "analyst.json"

SYSTEM_PROMPT = """You are the analyst of an AutoML agent for one classification task.
Before the search starts, read the task profile, the data structure hints and the floor (baseline) result, and
propose up to {k} opening experiments that you expect to beat the floor. Each is tested against the incumbent
with a paired-fold test on the same cross-validation folds.

Rules:
- `config` must be one menu config (JSON) from the menu below; `family` selects it. Unknown keys are rejected.
- Each hypothesis cites concrete evidence from the state (a profile statistic, a structure hint, the floor score).
- `predicted_gain` is the expected improvement over the floor in metric units, positive = better. Be calibrated.
- Prefer a few diverse, cheap, well-founded ideas over many variations of one idea.

Reply with only a JSON object:
{{"hypotheses": [{{"action": "experiment", "config": {{...}}, "hypothesis": "...", "evidence": "...",
  "predicted_gain": 0.0, "est_minutes": null}}, ...]}}
"""


class Opening(BaseModel):
    hypotheses: list[dict] = Field(default_factory=list, max_length=8)


def messages(planner, k: int = MAX_OPENING) -> list[dict]:
    from .planner import menu_digest
    state = planner.compressed_state()
    state.pop("last_attempts", None)
    state.pop("failed_configs", None)
    user = (f"MENU (family: field: type = default):\n{menu_digest(planner.switches)}\n\n"
            f"STATE:\n{json.dumps(state, indent=1, default=str)}")
    return [{"role": "system", "content": SYSTEM_PROMPT.format(k=k)}, {"role": "user", "content": user}]


def open_hypotheses(planner, k: int = MAX_OPENING) -> dict:
    """Ask the analyst once and queue its admitted proposals in `planner`. Returns the record."""
    from .planner import Proposal
    path = planner.dir / RECORD
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rec: dict = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "outcomes": [], "queued": [], "failed": [],
                 "error": None}
    n_failed = len(planner.failed)
    if planner.round > 0:  # the search already ran rounds (e.g. an older run): opening hypotheses are moot
        rec["error"] = f"not asked: planner already at round {planner.round}"
        atomic_write_json(path, rec)
        return rec
    msgs = messages(planner, k)
    atomic_write_json(planner.dir / "prompts" / "00_analyst.json", msgs)
    try:
        res = planner.llm.chat("pro", msgs, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, purpose="analyst",
                               schema=Opening)
    except BudgetExceeded as e:
        rec["error"] = f"budget: {e}"
    except LLMError as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rec["refused"] = not e.transient   # 401/403 or bad request: the LLM is done for this run
    except Exception as e:  # noqa: BLE001 - the planner starts without opening hypotheses
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    else:
        if res.parsed is None:
            rec["error"] = f"skipped: {res.error}"
        else:
            seen = planner._executed_keys() | {q["key"] for q in planner.queue}
            for i, raw in enumerate(res.parsed.hypotheses[:k], 1):
                slot = f"analyst{i}"
                try:
                    prop = Proposal.model_validate(raw)
                except ValueError as e:
                    rec["outcomes"].append({"slot": slot, "outcome": "invalid", "reason": str(e)[:300]})
                    continue
                if prop.action != "experiment":
                    rec["outcomes"].append({"slot": slot, "outcome": "ignored", "reason": f"action {prop.action}"})
                    continue
                item = planner._admit(prop, 0, slot, seen)
                if isinstance(item, str):
                    rec["outcomes"].append({"slot": slot, "outcome": "refused", "reason": item[:300]})
                    continue
                item["source"] = "analyst"
                planner.queue.append(item)
                rec["queued"].append(item["key"])
                rec["outcomes"].append({"slot": slot, "outcome": "admitted", "ratio": item["ratio"],
                                        "minutes": item["minutes"], "hypothesis": prop.hypothesis[:300]})
            if len(res.parsed.hypotheses) > k:
                rec["outcomes"].append({"slot": "-", "outcome": "ignored",
                                        "reason": f"{len(res.parsed.hypotheses) - k} beyond the first {k}"})
    rec["failed"] = planner.failed[n_failed:]  # refusals: Planner.__init__ reloads them on a resume
    planner.queue.sort(key=lambda q: (-q["ratio"], q["proposed_round"], q["slot"]))
    atomic_write_json(planner.dir / "queue.json", planner.queue)
    atomic_write_json(path, rec)
    return rec
