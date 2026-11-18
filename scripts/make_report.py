"""Ablation table from run logs only (spec 5.3, "report tables are generated from logs"). Nothing typed by hand.

    python scripts/make_report.py runs/ablation/<label>            # writes <label>/ablation.md and ablation.json

Reads, per run folder <label>/<task>/<arm>/: state.json (stage results and seconds), exps/<final>/cv.json and
config.json, final/hashes.json, verify.txt, and the ledger totals when an LLM ledger exists. Test labels are never
read here (no test score until the model lock; spec 5.5 adds that column with the final runs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ARM_ORDER = ["naive", "floor", "ladder", "random", "portfolio", "whitelist"]
ARM_ID = {"naive": "0", "floor": "1", "ladder": "-", "random": "3*", "portfolio": "8", "whitelist": "S3*"}


def _json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def row(run_dir: Path) -> dict:
    st = _json(run_dir / "state.json") or {}
    stages = st.get("stages") or {}
    res = {k: (v or {}).get("result") or {} for k, v in stages.items()}
    sec = {k: float((v or {}).get("seconds") or 0) for k, v in stages.items()}
    floor = res.get("floor") or {}
    final = (res.get("select") or {}).get("final")
    cv = _json(run_dir / "exps" / str(final) / "cv.json") or {}
    conf = _json(run_dir / "exps" / str(final) / "config.json") or {}
    hashes = _json(run_dir / "final" / "hashes.json") or {}
    vtxt = (run_dir / "verify.txt").read_text(encoding="utf-8") if (run_dir / "verify.txt").exists() else ""
    search = res.get("search") or {}
    sub = next((search.get(k) for k in ("random", "portfolio", "whitelist", "ladder", "planner") if search.get(k)), {})
    n_exps = sum(1 for p in (run_dir / "exps").iterdir() if p.is_dir()) if (run_dir / "exps").exists() else 0
    done = all((stages.get(s) or {}).get("status") == "done" for s in ("floor", "search", "select", "package"))
    return {
        "task": run_dir.parent.name, "arm": run_dir.name, "arm_id": ARM_ID.get(run_dir.name, "?"),
        "strategy": st.get("strategy"), "budget_min": st.get("budget_min"), "complete": done,
        "metric": floor.get("metric"), "folds": (res.get("folds") or {}).get("scheme"),
        "floor_family": floor.get("family"), "floor_cv": floor.get("cv"), "floor_val": floor.get("val"),
        "final": final, "final_family": conf.get("family") or floor.get("family"),
        "cv": cv.get("mean"), "se": cv.get("se"), "val": cv.get("val_score"),
        "decision": (cv.get("decision") or {}).get("kind") if isinstance(cv.get("decision"), dict) else cv.get("decision"),
        "n_exps": n_exps, "confirmed": sub.get("confirmed") if isinstance(sub, dict) else None,
        "search_min": round(sec.get("search", 0) / 60, 1), "total_min": round(sum(sec.values()) / 60, 1),
        "pred_hash": (hashes.get("predictions.csv") or "")[:16].upper(),
        "verify": "ok" if "verify ok" in vtxt.lower() else ("missing" if not vtxt else "FAIL"),
        "llm_cny": 0.0 if not (run_dir / "ledgers").exists() else None,
    }


def fmt(x, pct=True):
    if x is None:
        return "-"
    return f"{100 * x:.2f}" if pct else str(x)


def table(rows: list[dict]) -> str:
    out = ["| Task | Arm | Strategy | Folds | Final (family) | CV ± SE | Val | Δ CV vs arm 1 | Δ val vs arm 1 "
           "| Exps | Search min | Total min | Preds | Verify |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for task, rs in by_task.items():
        ref = next((r for r in rs if r["arm"] == "floor"), None)
        rs.sort(key=lambda r: ARM_ORDER.index(r["arm"]) if r["arm"] in ARM_ORDER else 99)
        for r in rs:
            d_cv = d_val = "-"
            if ref and r["cv"] is not None and ref["cv"] is not None:
                d_cv = f"{100 * (r['cv'] - ref['cv']):+.2f}"
            if ref and r["val"] is not None and ref["val"] is not None:
                d_val = f"{100 * (r['val'] - ref['val']):+.2f}"
            se = f" ± {100 * r['se']:.2f}" if r["se"] is not None else ""
            out.append(f"| {task} | {r['arm_id']} {r['arm']} | {r['strategy']} | {r['folds'] or '-'} "
                       f"| {r['final']} ({r['final_family']}) | {fmt(r['cv'])}{se} | {fmt(r['val'])} | {d_cv} "
                       f"| {d_val} | {r['n_exps']} | {r['search_min']} | {r['total_min']} | {r['pred_hash'] or '-'} "
                       f"| {r['verify']}{'' if r['complete'] else ' (incomplete)'} |")
    return "\n".join(out)


def _print(md: list[str]) -> None:
    """Print the UTF-8 table on any console (notably Windows cp1252).

    The table contains '±' and 'Δ'. On a Windows console, whose stdout defaults to
    cp1252, printing it raises UnicodeEncodeError *after* the report files have been
    written, so the runner records a failed report step (s31). Reconfiguring stdout
    to UTF-8 keeps the table printable and the step's exit code 0; the files written
    above are UTF-8 either way. Streams without reconfigure get an ASCII-only notice.
    """
    reconf = getattr(sys.stdout, "reconfigure", None)
    if reconf is not None:
        try:
            reconf(encoding="utf-8")
        except (ValueError, OSError):
            pass
    try:
        print("\n".join(md))
    except UnicodeEncodeError:
        print("wrote ablation.md and ablation.json (full table in the files)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="runs/ablation/<label>")
    a = ap.parse_args(argv)
    runs = sorted(p.parent for p in a.root.glob("*/*/state.json"))
    rows = [row(r) for r in runs]
    metric = sorted({r["metric"] for r in rows if r["metric"]})
    md = [f"# Ablation, LLM-free arms ({a.root.name})", "",
          "Generated by `scripts/make_report.py` from the run folders; scores in percent of the task metric "
          f"({', '.join(metric)}). CV = mean over the run's folds, SE over folds; Val = the task's labelled "
          "validation split, scored by the final model. Δ against arm 1 (structure-routed floor) of the same task. "
          "No test score here (test labels are read only after the model lock). LLM cost of every arm: CNY 0 "
          "(no LLM call; the runner blanks the API variables).", "",
          "Arms: 0 naive = Nov 6 floor (modality router, library defaults, plain stratified folds); 1 floor = "
          "structure-routed floor; - ladder = no-LLM default ladder; 3* random = random menu policy without the "
          "schema engineer (arm 3 needs it; S15 not built); 8 portfolio; S3* whitelist = mode 4.3 without the LLM "
          "(ladder under the whitelist + post-processing).", "", table(rows), ""]
    (a.root / "ablation.md").write_text("\n".join(md), encoding="utf-8")
    (a.root / "ablation.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    _print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
