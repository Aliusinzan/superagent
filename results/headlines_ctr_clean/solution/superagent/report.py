"""Run reporter (module 2.13, second half).

`facts(run_dir)` collects what the logs say: spec, folds, every experiment's result, the closed hypotheses
(with their source: planner, analyst, ladder, random), the search and selection records and the LLM spend.
`write_summary(run_dir, llm)` makes one `flash` call that turns those facts into a short narrative and appends
it to `final/run_report.md` (the deterministic report written by `package`).

Acceptance rule: the report states only numbers found in the logs. Every number in the generated text is checked
against the facts (and the deterministic report): it must equal a logged value rounded to the decimals written,
or that value x 100 (a percentage). If any number is untraceable, one repair call lists them; if the second
text still has one, the LLM summary is left out and the report says so. `report/summary.json` records both
texts, the numbers found and the check. `run_report.md` is not in `final/hashes.json`, so this runs after
packaging without touching the submission files. A deterministic cost section (official and platform totals from
the task ledger, written after the call so it includes it) follows the summary. It is the only statement of spend:
the facts given to the LLM carry the caps but no spend figures, because a snapshot taken before the report call
would understate the final bill (RUN_1 FAULT-2).
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

from .ledger import BudgetExceeded, fmt, ledger_total, platform_totals
from .state import atomic_write_json, atomic_write_text, read_jsonl

MAX_TOKENS = 3000      # matches the report row of scripts/llm_smoke.py --plan
TEMPERATURE = 0.2
HEADING = "## Summary (written by the LLM; every number checked against the logs)"
COST_HEADING = "## LLM cost (from the task ledger)"

SYSTEM_PROMPT = """You write the summary section of an AutoML run report for a course submission.
You get FACTS, a JSON record taken from the run's logs. Write 150-350 words of plain markdown prose (bullets are
fine, no headings, no tables): the task and validation design, what the search tried and why, which hypotheses
were confirmed or refuted, what was selected and why. Do not state any LLM spend: the exact spend (including this
summary's own call) is printed by a program in a section after yours. You may mention the cost caps in FACTS.

Number rule (strict, checked by a program): every number you write must appear in FACTS. You may round a number
or write a fraction as a percentage (0.7463 -> 74.63%). Never compute new numbers: no differences, sums, ratios
or counts that FACTS does not state. Refer to experiments by their id (e.g. `p01`). Do not number list items.
"""

_NUM = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_LIST_MARK = re.compile(r"^\s*\d+[.)]\s", re.M)


def _read(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _r(x: Any, d: int = 4) -> Any:
    return round(float(x), d) if isinstance(x, (int, float)) and x is not None and math.isfinite(float(x)) else x


def facts(run_dir: Path, ledger=None) -> dict:
    run_dir = Path(run_dir)
    spec = _read(run_dir / "spec.json") or {}
    folds = _read(run_dir / "folds.json") or {}
    exps = []
    for r in sorted((run_dir / "exps").glob("*/result.json")):
        x = _read(r) or {}
        cv = x.get("cv") or {}
        exps.append({"exp_id": x.get("exp_id"), "family": (x.get("config") or {}).get("family"),
                     "status": x.get("status"), "cv_mean": _r(cv.get("mean")), "cv_se": _r(cv.get("se")),
                     "val_score": _r(cv.get("val_score")), "minutes": _r(x.get("minutes"), 2)})
    closed = {}
    opened = {}
    for h in read_jsonl(run_dir / "hypotheses.jsonl"):
        (opened if h.get("status") == "open" else closed)[h["id"]] = h
    hyps = []
    for hid, c in closed.items():
        o = opened.get(hid, {})
        hyps.append({"id": hid, "exp_id": c.get("exp_id"), "source": o.get("source", "planner"),
                     "hypothesis": str(o.get("hypothesis", ""))[:240], "predicted_gain": _r(o.get("predicted_gain")),
                     "status": c.get("status"), "observed_gain": _r(c.get("observed_gain")), "cv": _r(c.get("cv"))})
    counts = {"experiments": len(exps), "experiments_ok": sum(e["status"] == "ok" for e in exps),
              "hypotheses": len(hyps)}
    for s in ("confirmed", "refuted", "inconclusive"):
        counts[s] = sum(h["status"] == s for h in hyps)
    counts["from_analyst"] = sum(h["source"] == "analyst" for h in hyps)
    state = _read(run_dir / "state.json") or {}
    search = ((state.get("stages") or {}).get("search") or {}).get("result")
    sel = _read(run_dir / "selection.json") or {}
    ho = sel.get("holdout") or {}
    out = {
        "task": {"modality": spec.get("modality"), "metric": spec.get("metric"), "rows": spec.get("n_rows"),
                 "n_classes": len(spec.get("classes") or []), "n_features": len(spec.get("feature_cols") or []),
                 "warnings": spec.get("warnings") or []},
        "validation": {k: folds.get(k) for k in ("scheme", "reason", "n_folds", "holdout_rows", "pool_val")},
        "counts": counts,
        "experiments": exps,
        "hypotheses": hyps,
        "search": search,
        "selection": {"pick": sel.get("pick"), "final": sel.get("final"),
                      "reason": (sel.get("pick_final") or {}).get("reason"),
                      "holdout": {k: _r(v) for k, v in ho.items() if k in
                                  ("holdout", "cv_mean", "drop", "threshold", "floor_holdout", "reason", "fallback")}},
    }
    if ledger is not None:  # caps only: spend is stated by cost_section() after the report call (FAULT-2)
        out["llm_cost_cny"] = {"task_cap": _r(float(ledger.caps.task)), "attempt_cap": _r(float(ledger.caps.attempt)),
                               "spend": "stated in the deterministic LLM cost section, after the report call"}
    return out


# ---- the number check ---------------------------------------------------------------------------------------
def numbers_in(text: str) -> list[str]:
    """Numeric tokens of a generated text (list markers and parts of ids such as `p01` left out)."""
    return _NUM.findall(_LIST_MARK.sub(" ", text))


def logged_values(*sources: Any) -> list[float]:
    vals: list[float] = []

    def walk(o: Any) -> None:
        if isinstance(o, bool) or o is None:
            return
        if isinstance(o, (int, float)):
            if math.isfinite(float(o)):
                vals.append(abs(float(o)))
        elif isinstance(o, str):
            vals.extend(float(n) for n in numbers_in(o))
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(k)
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
    for s in sources:
        walk(s)
    return vals


def traceable(token: str, values: list[float]) -> bool:
    """True when `token` equals a logged value (or that value x 100) rounded to the decimals written."""
    d = len(token.split(".")[1]) if "." in token else 0
    x = float(token)
    tol = 0.5 * 10 ** -d + 1e-9
    return any(abs(v - x) <= tol or abs(100 * v - x) <= tol for v in values)


def check(text: str, values: list[float]) -> dict:
    nums = numbers_in(text)
    bad = sorted({n for n in nums if not traceable(n, values)}, key=lambda n: float(n))
    return {"numbers": len(nums), "untraceable": bad, "ok": not bad}


# ---- cost section (deterministic) ---------------------------------------------------------------------------
def cost_section(ledger) -> str:
    """Markdown cost lines from the task ledger: official (the caps' basis) and the platform's bill."""
    pt = platform_totals(ledger.path)
    att = str(ledger.attempt)
    lines = [COST_HEADING, "",
             f"- Platform bill (HKUST(GZ) prices, what is charged): CNY {fmt(pt['per_attempt'].get(att, 0))} this "
             f"attempt, CNY {fmt(pt['total'])} for the task.",
             f"- Official prices (basis of the caps CNY {ledger.caps.attempt} per attempt / CNY {ledger.caps.task} "
             f"per task): CNY {fmt(ledger_total(ledger.path))} for the task."]
    if pt["unpriced_calls"]:
        lines.append(f"- {pt['unpriced_calls']} calls have no platform price (or never settled); not in the bill.")
    return "\n".join(lines) + "\n"


# ---- the call -----------------------------------------------------------------------------------------------
def _messages(fx: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "FACTS:\n" + json.dumps(fx, indent=1, default=str)}]


def write_summary(run_dir: Path, llm) -> dict:
    """Append the checked LLM summary to final/run_report.md. Never raises for an LLM problem."""
    run_dir = Path(run_dir)
    rep = run_dir / "final" / "run_report.md"
    base = rep.read_text(encoding="utf-8") if rep.exists() else ""
    base = base.split("\n" + HEADING)[0].rstrip("\n") + "\n"  # a rerun replaces an earlier summary
    out_dir = run_dir / "report"
    rec: dict = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "attempts": [], "included": False, "error": None}
    try:
        fx = facts(run_dir, getattr(llm, "ledger", None))
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"facts: {type(e).__name__}: {str(e)[:300]}"
        atomic_write_json(out_dir / "summary.json", rec)
        return rec
    atomic_write_json(out_dir / "facts.json", fx)
    values = logged_values(fx, base)
    msgs = _messages(fx)
    text = None
    for i in range(2):
        try:
            res = llm.chat("flash", msgs, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                           purpose="report" if i == 0 else "report:repair")
        except BudgetExceeded as e:
            rec["error"] = f"budget: {e}"
            break
        except Exception as e:  # noqa: BLE001 - the deterministic report stands
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            break
        t = (res.text or "").strip()
        ck = check(t, values)
        rec["attempts"].append({"text": t, **ck, "finish_reason": getattr(res, "finish_reason", None)})
        if not t:
            rec["error"] = "empty reply"
            break
        if ck["ok"]:
            text = t
            break
        msgs = msgs + [{"role": "assistant", "content": t},
                       {"role": "user", "content": "These numbers are not in FACTS: " + ", ".join(ck["untraceable"])
                        + ". Rewrite the summary using only numbers that appear in FACTS (rounding allowed)."}]
    if text is not None:
        body = f"{base}\n{HEADING}\n\n{text}\n"
        rec["included"] = True
    else:
        why = rec["error"] or ("untraceable numbers: " + ", ".join(rec["attempts"][-1]["untraceable"])
                               if rec["attempts"] else "no reply")
        body = f"{base}\n{HEADING}\n\n_LLM summary left out ({why[:300]})._\n"
    led = getattr(llm, "ledger", None)
    if led is not None:  # after the summary call, so the bill includes it
        try:
            body += "\n" + cost_section(led)
        except Exception as e:  # noqa: BLE001
            rec["cost_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    atomic_write_text(rep, body)
    atomic_write_json(out_dir / "summary.json", rec)
    return {k: rec[k] for k in ("included", "error")} | {"attempts": len(rec["attempts"])}
