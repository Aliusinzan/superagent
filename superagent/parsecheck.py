"""Task parser cross-check (module 2.3).

After the rule-based reader (task.py) has loaded the task, one `flash` call reads the README and returns the
metric, the target and the input column names as JSON. The rule result is checked against it:

  - metric: the LLM's phrase is mapped through the metric registry; a different metric is a warning, the rule
    metric is kept;
  - target: a different target name is a warning (rules kept); a generic rule target (`label` from a separate
    label file) only disagrees when the LLM names one of the input columns;
  - column names: when the rules found none (header-less arrays named c0, c1, ...) the LLM's names are taken
    only if their count equals the array width and they are unique; otherwise a warning. When the rules have
    names (a header or the README rule), the LLM's list is compared as a set and any difference is a warning.

On every disagreement the rule result wins and a warning lands in `spec.warnings` (logged by the load stage).
The outcome is recorded in `<run>/parse_check.json`; the load stage re-reads the raw task lazily on a resume, so
the record (warnings and any rename) is re-applied on every reload and the LLM is asked once per run.
No LLM, a failed call or a refusal leaves the rule result unchanged.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from pydantic import BaseModel, Field

from .ledger import BudgetExceeded
from .llm import LLMError
from .metrics import find_metric_in_text
from .state import atomic_write_json
from .task import TARGET_COL

RECORD = "parse_check.json"
MAX_TOKENS = 800
TEMPERATURE = 0.0
README_CHARS = 6000
GENERIC_TARGETS = ("label", "labels")

SYSTEM_PROMPT = """You read the README of a classification task and extract three facts.
- metric: the evaluation metric the README states, in its own words; null if none is stated.
- target: the name of the column the README says to predict; null if it names none.
- column_names: the input (feature) column names the README lists, in its order; null if it lists none.
Copy names exactly as written. Do not guess: use null for anything the README does not state.

Reply with only a JSON object: {"metric": "...", "target": "...", "column_names": ["...", ...]}
"""


class ParseReply(BaseModel):
    metric: str | None = None
    target: str | None = None
    column_names: list[str] | None = Field(None, max_length=5000)


def _norm(s) -> str:
    return re.sub(r"[\s_\-]+", " ", str(s)).strip().lower()


def feature_names(lt) -> list[str]:
    return [c for c in lt.train.columns if c != TARGET_COL]


def compare(spec, names: list[str], reply: ParseReply) -> dict:
    """Pure comparison. Returns {"agree": [...], "warnings": [...], "rename": {old: new} | None}."""
    out: dict = {"agree": [], "warnings": [], "rename": None}
    # metric
    if reply.metric:
        found = find_metric_in_text(reply.metric)
        if not found:
            out["warnings"].append(f"parse check: the LLM read the metric as {reply.metric[:60]!r}, not a known "
                                   f"metric; rule metric {spec.metric!r} kept")
        elif found[0] != spec.metric:
            out["warnings"].append(f"parse check: README metric read as {found[0]!r} by the LLM and {spec.metric!r} "
                                   f"by the rules; rule metric kept")
        else:
            out["agree"].append("metric")
    # target
    if reply.target:
        feats = {_norm(c): c for c in names}
        if _norm(reply.target) == _norm(spec.target):
            out["agree"].append("target")
        elif _norm(reply.target) in feats:
            out["warnings"].append(f"parse check: the LLM names {reply.target[:60]!r} as the target, an input column "
                                   f"for the rules (target {spec.target!r} kept)")
        elif str(spec.target).lower() not in GENERIC_TARGETS:
            out["warnings"].append(f"parse check: target read as {reply.target[:60]!r} by the LLM and {spec.target!r} "
                                   f"by the rules; rule target kept")
    # column names
    cols = reply.column_names
    if cols:
        width = len(names)
        generic = (spec.sources or {}).get("column_names") == "generic"
        if generic:
            clean = [str(c).strip() for c in cols]
            bad = [c for c in clean if not c or c == TARGET_COL or c.startswith("__")]
            if len(clean) != width:
                out["warnings"].append(f"parse check: the LLM listed {len(clean)} column names for {width} columns; "
                                       f"generic names kept")
            elif len(set(clean)) != width or bad:
                out["warnings"].append("parse check: the LLM's column names are not unique or not usable; "
                                       "generic names kept")
            else:
                out["rename"] = dict(zip(names, clean))
                out["agree"].append(f"column_names: {width} names from the README (count matches the width)")
        else:
            have, got = {_norm(c) for c in names}, {_norm(c) for c in cols}
            if have == got:
                out["agree"].append(f"column_names: all {width} recovered")
            else:
                missing, extra = sorted(have - got)[:5], sorted(got - have)[:5]
                out["warnings"].append(f"parse check: the LLM's {len(cols)} column names differ from the {width} the "
                                       f"rules found (not in the LLM list: {missing}; only in it: {extra}); rule "
                                       f"names kept")
    return out


def apply(lt, rec: dict):
    """Apply a record to a freshly loaded task: rename (generic arrays only) and the warnings. Idempotent per load."""
    spec = lt.spec
    rename = rec.get("rename") or {}
    if rename and all(c in lt.train.columns for c in rename):
        lt.train = lt.train.rename(columns=rename)
        lt.test = lt.test.rename(columns=rename)
        if lt.val is not None:
            lt.val = lt.val.rename(columns=rename)
        spec.feature_cols = [rename.get(c, c) for c in spec.feature_cols]
        spec.text_cols = [rename.get(c, c) for c in spec.text_cols]
        if spec.image_col:
            spec.image_col = rename.get(spec.image_col, spec.image_col)
        if spec.id_col:
            spec.id_col = rename.get(spec.id_col, spec.id_col)
        spec.sources["column_names"] = "readme_llm"
    for w in rec.get("warnings") or []:
        if w not in spec.warnings:
            spec.warnings.append(w)
    spec.sources["parse_check"] = {k: rec.get(k) for k in ("agree", "error", "skipped") if rec.get(k)}
    return lt


def messages(readme: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"README:\n{readme[:README_CHARS]}"}]


def check(lt, run_dir: Path, llm_factory=None, log=None):
    """Cross-check the rule parse once per run (record in <run>/parse_check.json) and apply the record."""
    log = log or (lambda m: None)
    path = Path(run_dir) / RECORD
    if path.exists():
        return apply(lt, json.loads(path.read_text(encoding="utf-8")))
    rec: dict = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "agree": [], "warnings": [], "rename": None,
                 "error": None, "skipped": None}
    readme = (lt.spec.readme or "").strip()
    client = None
    if not readme:
        rec["skipped"] = "no README"
    elif llm_factory is None:
        rec["skipped"] = "no LLM"
    else:
        try:
            client, why = llm_factory()
        except Exception as e:  # noqa: BLE001
            client, why = None, f"{type(e).__name__}: {str(e)[:300]}"
        if client is None:
            rec["skipped"] = f"LLM unavailable: {why}"
    if client is not None:
        msgs = messages(readme)
        try:
            res = client.chat("flash", msgs, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, purpose="parse_check",
                              schema=ParseReply)
            if res.parsed is None:
                rec["error"] = f"skipped: {res.error}"
            else:
                rec["reply"] = res.parsed.model_dump()
                rec.update(compare(lt.spec, feature_names(lt), res.parsed))
        except BudgetExceeded as e:
            rec["error"] = f"budget: {e}"
        except LLMError as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rec["refused"] = not e.transient
        except Exception as e:  # noqa: BLE001 - the rule result stands
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    atomic_write_json(path, rec)
    if rec.get("error"):
        log(f"load: parse check failed ({rec['error'][:120]}); rule parse kept")
    elif not rec.get("skipped"):
        log(f"load: parse check agrees on {', '.join(a.split(':')[0] for a in rec['agree']) or 'nothing'}; "
            f"{len(rec['warnings'])} warning(s)")
    return apply(lt, rec)
