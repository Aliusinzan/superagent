"""Time practice sets end to end on this machine (P5 step 4: are the row caps honest?).

Usage:
    python scripts/time_practice.py --data D:\\sa_data\\practice --sets p03 p04 p05 \
        [--strategies floor ladder] [--budget-min 90] [--label s39]

For every set x strategy it runs `python -m superagent run <task> --strategy S --budget-min B` and then
`superagent verify`, with the LLM endpoint variable blanked so no request can be sent (floor and ladder make
none anyway). After each run it rewrites runs/practice_timing/<label>/summary.json (and summary.md): wall
minutes, exit codes, rows per split, seconds per pipeline stage, and every experiment's family, status, minutes
and CV mean. A run already recorded with exit 0 is skipped, so the script can be restarted.
The task folders are only read; behaviour does not depend on their names.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def collect(run_dir: Path) -> dict:
    """Timing facts from a finished run folder (state.json, selection.json, exps/*/result.json)."""
    state = _read(run_dir / "state.json").get("stages", {})
    stages = {k: v.get("seconds") for k, v in state.items() if isinstance(v, dict)}
    load = (state.get("load") or {}).get("result") or {}
    exps = []
    for r in sorted((run_dir / "exps").glob("*/result.json")):
        d = _read(r)
        cfg = d.get("config") or {}
        exps.append({"exp": d.get("exp_id"), "family": cfg.get("family"), "name": cfg.get("name"),
                     "status": d.get("status"), "minutes": d.get("minutes"),
                     "cv": (d.get("cv") or {}).get("mean")})
    sel = _read(run_dir / "selection.json")
    return {"modality": load.get("modality"), "metric": load.get("metric"), "n_rows": load.get("n_rows"),
            "stage_seconds": stages, "experiments": exps, "final": sel.get("final"),
            "exp_minutes_total": round(sum(e["minutes"] or 0 for e in exps), 2)}


def _md(summary: dict) -> str:
    lines = ["| set | strategy | rows (train/val/test) | wall min | exps | exp min | final | rc | verify |",
             "|---|---|---|---:|---:|---:|---|---:|---:|"]
    for key, r in summary["runs"].items():
        n = r.get("n_rows") or {}
        rows = "/".join(str(n.get(k, "?")) for k in ("train", "val", "test"))
        lines.append(f"| {r['set']} | {r['strategy']} | {rows} | {r['wall_min']} | {len(r.get('experiments', []))} "
                     f"| {r.get('exp_minutes_total')} | {r.get('final')} | {r['rc']} | {r['verify_rc']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="practice root holding tasks/<name>")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--strategies", nargs="+", default=["floor", "ladder"])
    ap.add_argument("--budget-min", type=float, default=90)
    ap.add_argument("--label", default="timing")
    a = ap.parse_args()
    out = ROOT / "runs" / "practice_timing" / a.label
    out.mkdir(parents=True, exist_ok=True)
    spath = out / "summary.json"
    summary = _read(spath) or {"host": os.environ.get("COMPUTERNAME", ""), "budget_min": a.budget_min, "runs": {}}
    env = dict(os.environ, SA_LLM_BASE_URL="")
    for s in a.sets:
        for strat in a.strategies:
            key = f"{s}_{strat}"
            if summary["runs"].get(key, {}).get("rc") == 0:
                continue
            run_dir = out / key
            cmd = [sys.executable, "-m", "superagent", "run", str(a.data / "tasks" / s), "--out", str(run_dir),
                   "--strategy", strat, "--budget-min", str(a.budget_min)]
            t0 = time.time()
            print(f"{key}: start {time.strftime('%H:%M:%S')}", flush=True)
            rc = subprocess.call(cmd, cwd=ROOT, env=env)
            wall = round((time.time() - t0) / 60, 2)
            vrc = subprocess.call([sys.executable, "-m", "superagent", "verify", str(run_dir)], cwd=ROOT, env=env)
            rec = {"set": s, "strategy": strat, "rc": rc, "verify_rc": vrc, "wall_min": wall,
                   "ended": time.strftime("%Y-%m-%dT%H:%M:%S"), **collect(run_dir)}
            summary["runs"][key] = rec
            spath.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            (out / "summary.md").write_text(_md(summary), encoding="utf-8")
            print(f"{key}: rc {rc} verify {vrc} wall {wall} min", flush=True)
    bad = [k for k, r in summary["runs"].items() if r["rc"] or r["verify_rc"]]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
