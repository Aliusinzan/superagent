"""Linux clean-clone check, run on a Colab VM (Gate 1 "clean clone on Linux"). Not part of the agent.

Expects (uploaded beforehand):
    /content/sa/superagent.bundle   `git bundle create ... main` of this repo
    /content/sa/data.tar            tasks/<task>/ and practice/tasks/<task>/ (no labels)
Steps: install uv, clone the bundle, `uv sync --frozen --extra dev`, pytest, then `superagent run` + `verify`
on every task folder. Writes /content/sa/summary.json (one line per step, prediction SHA-256 prefix) and a log
per step in /content/sa/logs/.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/content/sa")
CLONE = BASE / "clone"
LOGS = BASE / "logs"
RUNS = BASE / "runs"


def step(name: str, cmd: list[str], cwd: Path, steps: list, extra: dict | None = None,
         env: dict | None = None) -> bool:
    t0 = time.time()
    log = LOGS / f"{name}.log"
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, **(env or {})})
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
    rec = {"step": name, "exit": proc.returncode, "minutes": round((time.time() - t0) / 60, 2), "last_line": tail[0][-300:]}
    rec.update(extra or {})
    steps.append(rec)
    print(json.dumps(rec), flush=True)
    return proc.returncode == 0


def main() -> int:
    for d in (CLONE, RUNS, LOGS, BASE / "data"):
        shutil.rmtree(d, ignore_errors=True)
    LOGS.mkdir(parents=True)
    steps: list = []
    (BASE / "data").mkdir()
    ok = step("untar", ["tar", "-xf", str(BASE / "data.tar"), "-C", str(BASE / "data")], BASE, steps)
    ok &= step("pip_uv", [sys.executable, "-m", "pip", "install", "-q", "uv"], BASE, steps)
    ok &= step("clone", ["git", "clone", "-q", "-b", "main", str(BASE / "superagent.bundle"), str(CLONE)], BASE, steps)
    ok &= step("uv_sync", [sys.executable, "-m", "uv", "sync", "--frozen", "--extra", "dev"], CLONE, steps)
    py = str(CLONE / ".venv" / "bin" / "python")
    step("cuda", [py, "-c", "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"], CLONE, steps)
    ok &= step("pytest", [py, "-m", "pytest", "-q", "-rs"], CLONE, steps,
               env={"SA_DATA_TASKS": str(BASE / "data" / "tasks")})
    sa = str(CLONE / ".venv" / "bin" / "superagent")
    tasks = sorted(p for root in ("data/tasks", "data/practice/tasks") for p in (BASE / root).glob("*") if p.is_dir())
    if not tasks:  # an empty task list must not pass
        steps.append({"step": "find_tasks", "exit": 1, "last_line": "no task folders under data/"})
        ok = False
    for t in tasks:
        out = RUNS / t.name
        good = step(f"run_{t.name}", [sa, "run", str(t), "--out", str(out)], CLONE, steps)
        h = ""
        pred = out / "final" / "predictions.csv"
        if pred.exists():
            h = hashlib.sha256(pred.read_bytes()).hexdigest()[:16].upper()
        good &= step(f"verify_{t.name}", [sa, "verify", str(out)], CLONE, steps, {"pred_sha256_16": h})
        ok &= good
    summary = {"host": "colab", "ok": bool(ok), "python": sys.version.split()[0], "steps": steps}
    (BASE / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("SUMMARY_OK" if ok else "SUMMARY_FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
