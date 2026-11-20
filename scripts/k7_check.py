"""K7 check for the schema engineer (2.8): run only the schema stage N times on copies of a finished run's
prepared state (spec, profile, structure, folds, data, floor) and report whether each run proposed a match_lookup
on a key column that `menu.lookup_candidates` finds (values naming other columns). Generic: nothing here reads a
task or dataset name.

    python scripts/k7_check.py --from-run runs/<run> --out runs/k7_<tag> [--runs 3] [--budget-min 60] [--dry]

Live mode makes paid `pro` calls (about two per run; a fresh ledger and cache per run so nothing is replayed).
--dry answers with a local fake (the lookup candidates as ops, no network, no ledger) to time the stage.
Writes <out>/summary.json and prints it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COPY = ["spec.json", "profile.json", "structure.json", "folds.json", "folds.npy", "data", "sealed", "exps/floor"]


def prepare(src: Path, dst: Path) -> None:
    if dst.exists():
        raise SystemExit(f"{dst} exists; pick a fresh --out")
    if not (src / "spec.json").exists() or not (src / "exps" / "floor" / "cv.json").exists():
        raise SystemExit(f"{src} is not a finished run (no spec.json or floor)")
    for rel in COPY:
        s = src / rel
        if not s.exists():
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if s.is_dir() else shutil.copy2)(s, dst / rel)


class FakeLLM:
    """Dry run: answers the schema call with every lookup candidate as a match_lookup op (first listed column)."""
    ledger = None

    def __init__(self, cands: list[dict]):
        self.cands = cands

    def chat(self, role, messages, **kw):
        from superagent.llm import LLMResult
        from superagent.schema import SchemaReply
        ops = [{"op": "match_lookup", "key": c["key"], "why": "dry run",
                "table": {v: cols[0] for v, cols in c["value_to_columns"].items()}} for c in self.cands]
        res = LLMResult(text=json.dumps({"ops": ops}), role=role)
        res.parsed = SchemaReply(ops=ops if len(messages) == 2 else [])
        return res


def k7_hit(reply_ops: list[dict], cands: list[dict]) -> bool:
    """A match_lookup on a candidate key whose table maps >= 2 values to columns the candidate lists for them."""
    for op in reply_ops:
        if op.get("op") != "match_lookup":
            continue
        for c in cands:
            if op.get("key") != c["key"]:
                continue
            table = op.get("table") or {}
            ok = sum(1 for v, col in table.items() if col in (c["value_to_columns"].get(v) or []))
            if ok >= 2:
                return True
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)

    from superagent import cli
    from superagent.menu import lookup_candidates
    from superagent.planner import Planner
    from superagent.schema import run_schema
    from superagent.task import TaskSpec

    cfg = cli.load_config()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1, a.runs + 1):
        run = a.out / f"run{i}"
        prepare(a.from_run, run)
        spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
        profile = json.loads((run / "profile.json").read_text(encoding="utf-8"))
        cands = lookup_candidates(spec, profile)
        if a.dry:
            client = FakeLLM(cands)
        else:
            os.environ["SA_LEDGER_ROOT"] = str(a.out / f"ledgers{i}")   # fresh ledger + cache: no replay
            client, reason = cli.build_llm(cfg, Path(spec.task_dir), run, f"k7_{i}")
            if client is None:
                raise SystemExit(f"LLM unavailable: {reason}")
        t0 = time.time()
        pl = Planner(run, client, t_budget_min=a.budget_min, timeout_s=1800)
        rec = run_schema(pl)
        reply_p = run / "schema" / "reply_01.json"
        reply = json.loads(reply_p.read_text(encoding="utf-8")) if reply_p.exists() else {}
        row = {"run": i, "minutes": round((time.time() - t0) / 60, 2), "error": rec.get("error"),
               "skipped": rec.get("skipped"), "fallback": (rec.get("fallback") or {}).get("reason"),
               "proposed": [o.get("op") for o in reply.get("ops", [])],
               "k7_lookup_proposed": k7_hit(reply.get("ops", []), cands),
               "rounds": [{"bundle": r.get("bundle"), "kept": r.get("kept"), "best": (r.get("best") or {}).get("exp_id"),
                           "hypothesis": r.get("hypothesis")} for r in rec.get("rounds", [])],
               "incumbent": rec.get("incumbent")}
        if not a.dry:
            from superagent.ledger import ledger_total
            row["cny_official"] = str(ledger_total(client.ledger.path))
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
    hits = sum(r["k7_lookup_proposed"] for r in rows)
    summary = {"from_run": str(a.from_run), "dry": a.dry, "runs": rows, "k7_hits": hits,
               "k7_pass": hits >= 2 if a.runs == 3 else None, "candidates": cands}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"K7: lookup proposed in {hits} of {len(rows)} runs" + ("" if a.runs != 3 else
                                                                  f" -> {'PASS' if hits >= 2 else 'FAIL'}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
