"""Run the LLM-free ablation arms (spec 5.3) on task folders, one run folder per (task, arm), then `verify` each.

    python scripts/ablation.py --label s31 --budget-min 90 D:/Superagent/sa_data/tasks/<task_a> D:/Superagent/sa_data/tasks/<task_b>
    python scripts/ablation.py --label s31 --arms naive floor ... <task_dirs>    # a subset of arms

Arms (no LLM call in any of them; the LLM is switched off for every child process by blanking the base URL
and key variables, so a stray key file cannot turn a run into a paid one):
    naive      arm 0: the Nov 6 floor (modality router, library defaults, plain stratified folds)
    floor      arm 1: the structure-routed floor
    ladder     the no-LLM default ladder (what hybrid+ falls back to without an LLM)
    random     arm 3 without the schema engineer: menu configs sampled uniformly, same gate and selection
    portfolio  arm 8: portfolio, halving and stack
    whitelist  mode 4.3 without the LLM: the ladder under the whitelist, then post-processing

Run folders: runs/ablation/<label>/<task folder name>/<arm>/ (resumes if the folder holds an unfinished run).
Logs: runs/ablation/<label>/<task>__<arm>.log. The table comes from scripts/make_report.py, from these logs only.
The task is never chosen by name: every arm runs on every task folder given, in the order given.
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
ARMS = {  # arm name -> (ablation arm id in spec 5.3, strategy)
    "naive": ("0", "naive"),
    "floor": ("1", "floor"),
    "ladder": ("-", "ladder"),
    "random": ("3*", "random"),
    "portfolio": ("8", "portfolio"),
    "whitelist": ("S3*", "whitelist"),
}


def no_llm_env() -> dict:
    env = dict(os.environ)
    sys.path.insert(0, str(ROOT))
    from superagent.llm import API_KEY_ENV, BASE_URL_ENV, KEY_FILE_ENV  # the names live in llm.py only
    for k in (BASE_URL_ENV, API_KEY_ENV, KEY_FILE_ENV):  # an empty key-file path: no key file
        env[k] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_one(task_dir: Path, arm: str, out_root: Path, budget_min: float, timeout_min: float,
            no_pool_val: bool = False) -> dict:
    strategy = ARMS[arm][1]
    run_dir = out_root / task_dir.name / arm
    log = out_root / f"{task_dir.name}__{arm}.log"
    cmd = [sys.executable, "-m", "superagent", "run", str(task_dir), "--out", str(run_dir),
           "--strategy", strategy, "--budget-min", str(budget_min), "--timeout-min", str(timeout_min)]
    if no_pool_val:
        cmd.append("--no-pool-val")
    t0 = time.time()
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%S')} {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=ROOT, env=no_llm_env(), stdout=fh, stderr=subprocess.STDOUT)
    vr = subprocess.run([sys.executable, "-m", "superagent", "verify", str(run_dir)], cwd=ROOT, env=no_llm_env(),
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    (run_dir / "verify.txt").write_text(vr.stdout + vr.stderr, encoding="utf-8")
    res = {"task": task_dir.name, "arm": arm, "rc": rc, "verify_rc": vr.returncode,
           "wall_min": round((time.time() - t0) / 60, 2)}
    print(json.dumps(res), flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="+", type=Path)
    ap.add_argument("--label", required=True, help="results folder name under runs/ablation/")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--budget-min", type=float, required=True, help="time budget per run (time budget policy)")
    ap.add_argument("--timeout-min", type=float, default=120, help="per-experiment timeout")
    ap.add_argument("--no-pool-val", action="store_true", help="pass --no-pool-val to every run (val kept out of fitting)")
    a = ap.parse_args(argv)
    out_root = ROOT / "runs" / "ablation" / a.label
    out_root.mkdir(parents=True, exist_ok=True)
    results = [run_one(Path(t).resolve(), arm, out_root, a.budget_min, a.timeout_min, a.no_pool_val)
               for t in a.tasks for arm in a.arms]
    with (out_root / "runs.jsonl").open("a", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")
    return 0 if all(r["rc"] == 0 and r["verify_rc"] == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
