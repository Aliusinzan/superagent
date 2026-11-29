"""Replay the s82 LLM heavy decision (proposer + devil's advocate) on a finished run's real evidence.

Copies the small files the decision reads (spec, structure, profile, folds, the floor's and the probe's cv/result)
into a fresh folder, then calls ladder.llm_heavy_decision with a live client (ledger next to the copy). No model is
trained. Prints the decision record; writes <out>/planner_heavy/decision.json.

    uv run --frozen python scripts/heavy_decision_replay.py <run_dir> <task_dir> <out_dir> [--budget-min 420]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("task_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--budget-min", type=float, default=420)
    a = ap.parse_args()
    from superagent.cli import build_llm, load_config
    from superagent.ladder import HEAVY_SUBDIR, llm_heavy_decision
    from superagent.task import TaskSpec

    src, out = Path(a.run_dir), Path(a.out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("spec.json", "structure.json", "profile.json", "folds.json", "folds.npy", "groups.npy"):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    gate = json.loads((src / HEAVY_SUBDIR / "gate.json").read_text(encoding="utf-8"))
    for e in ("floor", gate.get("probe")):
        if e:
            (out / "exps" / e).mkdir(parents=True)
            for f in ("cv.json", "result.json", "config.json"):
                if (src / "exps" / e / f).exists():
                    shutil.copy2(src / "exps" / e / f, out / "exps" / e / f)
    floor_cfg = json.loads((src / "exps" / "floor" / "result.json").read_text(encoding="utf-8"))["config"]
    spec = TaskSpec.from_json((out / "spec.json").read_text(encoding="utf-8"))
    structure = json.loads((out / "structure.json").read_text(encoding="utf-8"))
    prof = json.loads((out / "profile.json").read_text(encoding="utf-8")) if (out / "profile.json").exists() else {}
    client, reason = build_llm(load_config(), Path(a.task_dir), out, "replay")
    if client is None:
        print("no LLM:", reason)
        return 2
    rec = llm_heavy_decision(out, spec, structure, prof, floor_cfg, gate, client, t_budget_min=a.budget_min,
                             t_start=None, log=print)
    print(json.dumps({k: rec.get(k) for k in ("first", "critic", "final", "overturned", "error",
                                               "critic_ignored")}, indent=1))
    return 0 if rec.get("final") is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
