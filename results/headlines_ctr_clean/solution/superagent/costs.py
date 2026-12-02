"""LLM cost viewer (`superagent costs [path]`): read-only summary of every task ledger under a folder.

Where the money is recorded: one ledger per task, `<ledger root>/<task id>/llm_calls.jsonl` (root = env
SA_LEDGER_ROOT, else `<run_dir>/../ledgers`, so `runs/<batch>/ledgers/<task id>/llm_calls.jsonl` for runs started
as `--out runs/<batch>/<name>`). The task id is `ledger.task_identity` (env SA_TASK_ID, else `t-<hash of the
task files>`); `task.json` next to the ledger lists the task folders that used it. Ledgers written before
2026-11-23 sit under the task folder name. Every line carries the run's `attempt` name; a run's `state.json` /
`report/facts.json` name its ledger file (a task ledger may also hold other runs' attempts of the same task).
This module only reads those files.

Per ledger and attempt: calls (ok / failed / replayed from cache / unsettled), prompt and completion tokens,
official CNY (the course-accounted cost the caps use: tokens x official price, cache hits at the full price),
platform CNY (what the serving platform bills), split by purpose (planner, analyst, report, ...) and model.
An unsettled `pending` line (crash mid-call) counts at its reserved worst case, as in the ledger itself.
"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from .ledger import ZERO, dec, fmt
from .state import read_jsonl


def find_ledgers(root: Path) -> list[Path]:
    """Every llm_calls.jsonl under root (root may be the file itself, a ledger root, a run batch, or a run dir;
    for a run dir the sibling `ledgers` folder is searched too)."""
    root = Path(root)
    if root.is_file():
        return [root]
    found = set(root.rglob("llm_calls.jsonl"))
    if (root / "spec.json").exists():  # a run dir: the ledger its state names, else every sibling ledger
        named = _run_ledger(root)
        if named is not None:
            return [named]
        if (root.parent / "ledgers").is_dir():
            found |= set((root.parent / "ledgers").rglob("llm_calls.jsonl"))
    return sorted(found)


def _run_ledger(run_dir: Path) -> Path | None:
    import json

    def walk(o):
        if isinstance(o, dict):
            v = o.get("ledger")
            if isinstance(v, str) and v.endswith("llm_calls.jsonl"):
                return v
            for x in o.values():
                got = walk(x)
                if got:
                    return got
        return None
    p = run_dir / "state.json"
    try:
        got = walk(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None
    except (OSError, ValueError):
        return None
    return Path(got) if got and Path(got).exists() else None


def _blank() -> dict:
    return {"calls": 0, "ok": 0, "failed": 0, "replay": 0, "local": 0, "unsettled": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "official_cny": ZERO, "platform_cny": ZERO}


def _add(acc: dict, r: dict, cost: Decimal, plat: Decimal, unsettled: bool) -> None:
    acc["calls"] += 1
    if unsettled:
        acc["unsettled"] += 1
    else:
        st = r.get("status")
        if st in ("ok", "failed", "replay", "local"):
            acc[st] += 1
    acc["prompt_tokens"] += int(r.get("prompt_tokens") or 0)
    acc["completion_tokens"] += int(r.get("completion_tokens") or 0)
    acc["official_cny"] += cost
    acc["platform_cny"] += plat


def summarize(path: Path) -> dict:
    """{attempt: {"total": acc, "by_purpose": {p: acc}, "by_model": {m: acc}, "first_ts", "last_ts"}} for one
    ledger file, plus "_file": totals over all attempts."""
    rows = read_jsonl(Path(path))
    settled = {r["call_id"] for r in rows if r.get("status") != "pending"}
    out: dict = {}
    total = _blank()
    for r in rows:
        st = r.get("status")
        if st == "pending":
            if r["call_id"] in settled:
                continue
            cost, unsettled = dec(r.get("reserved_cny", "0")), True
        else:
            cost, unsettled = dec(r.get("cost_cny", "0")), False
        plat = dec(r["platform_cost_cny"]) if r.get("platform_cost_cny") is not None else ZERO
        a = out.setdefault(str(r.get("attempt")), {"total": _blank(), "by_purpose": {}, "by_model": {},
                                                    "first_ts": None, "last_ts": None})
        for acc in (total, a["total"], a["by_purpose"].setdefault(str(r.get("purpose")), _blank()),
                    a["by_model"].setdefault(str(r.get("model")), _blank())):
            _add(acc, r, cost, plat, unsettled)
        ts = r.get("ts")
        if ts is not None:
            a["first_ts"] = ts if a["first_ts"] is None else min(a["first_ts"], ts)
            a["last_ts"] = ts if a["last_ts"] is None else max(a["last_ts"], ts)
    out["_file"] = total
    return out


def _line(name: str, acc: dict, indent: str = "") -> str:
    calls = f"{acc['calls']} calls"
    extra = [f"{acc[k]} {k}" for k in ("failed", "replay", "local", "unsettled") if acc[k]]
    if extra:
        calls += f" ({', '.join(extra)})"
    return (f"{indent}{name:<28} {calls:<30} in {acc['prompt_tokens']:>9,}  out {acc['completion_tokens']:>8,}  "
            f"CNY {fmt(acc['official_cny'])} official  {fmt(acc['platform_cny'])} platform")


def report(root: Path, detail: bool = False) -> str:
    """Text table for every ledger under root (newest attempt last within a ledger)."""
    import time
    root = Path(root)
    files = find_ledgers(root)
    if not files:
        return f"no llm_calls.jsonl under {root}"
    lines, grand = [], _blank()
    for f in files:
        s = summarize(f)
        tot = s.pop("_file")
        for k in grand:
            grand[k] += tot[k]
        try:
            label = f.parent.relative_to(root) if root.is_dir() else f.parent
        except ValueError:
            label = f.parent
        lines.append(f"\n{label}  ({f})")
        for att, a in sorted(s.items(), key=lambda kv: kv[1]["first_ts"] or 0):
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(a["first_ts"])) if a["first_ts"] else "?"
            lines.append(_line(f"{att} [{when}]", a["total"], "  "))
            if detail:
                for p, acc in sorted(a["by_purpose"].items()):
                    lines.append(_line(f"purpose {p}", acc, "      "))
                for m, acc in sorted(a["by_model"].items()):
                    lines.append(_line(f"model {m}", acc, "      "))
        if len(s) > 1:
            lines.append(_line("ledger total", tot, "  "))
    lines.append("")
    lines.append(_line(f"ALL ({len(files)} ledgers)", grand))
    lines.append("official = course-accounted cost (caps, budget); platform = what the serving platform bills.")
    return "\n".join(lines).lstrip("\n")
