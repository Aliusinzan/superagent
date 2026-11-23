"""Linux pytest-only re-check of the clean-clone skip guards (S60, follows session 59's plan).

Not part of the agent. A fresh clone has no gitignored `bench/hardware.json`, so the five calibration-class
tests guarded in S59 (523648c: whitelist seed_avg, planner time_refusal, watchdog killed_run, faults
quick[9] and quick[3]) must now SKIP with a named guard instead of failing, as they did at the `v0.3`
clean-clone arm (5 failed, 524 passed, 17 skipped; test names lost because /content/sa/logs/ was not
downloaded before `colab stop` — this time the caller downloads logs/ before stopping). If the guarded
run is green on Linux, the v0.3 fifth failure was one of the now-guarded tests (case-3 theory).

Expects (uploaded beforehand):
    /content/sa/superagent.bundle   `git bundle create ... main` (the guarded code)
    /content/sa/tasks.tar           the sa_data/tasks tree (label-free, ~3 MB; sample-task tests)
Steps: untar, install uv, clone, `uv sync --frozen --extra dev`, pytest (`-q -rs` so the log tail names
every FAILED and every SKIPPED with its reason). Writes /content/sa/summary.json (one line per step) and
a log per step under /content/sa/logs/. LLM-free: no key on the VM, conftest clears the LLM env.
"""
from __future__ import annotations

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


def step(name: str, cmd: list[str], cwd: Path, steps: list, env: dict | None = None) -> bool:
    t0 = time.time()
    log = LOGS / f"{name}.log"
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, **(env or {})})
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
    rec = {"step": name, "exit": proc.returncode, "minutes": round((time.time() - t0) / 60, 2),
           "last_line": tail[0][-300:]}
    steps.append(rec)
    print(json.dumps(rec), flush=True)
    return proc.returncode == 0


def main() -> int:
    for d in (CLONE, LOGS, BASE / "data"):
        shutil.rmtree(d, ignore_errors=True)
    LOGS.mkdir(parents=True)
    (BASE / "data").mkdir()
    steps: list = []
    ok = step("untar", ["tar", "-xf", str(BASE / "tasks.tar"), "-C", str(BASE / "data")], BASE, steps)
    ok &= step("pip_uv", [sys.executable, "-m", "pip", "install", "-q", "uv"], BASE, steps)
    ok &= step("clone", ["git", "clone", "-q", "-b", "main", str(BASE / "superagent.bundle"), str(CLONE)],
               BASE, steps)
    ok &= step("uv_sync", [sys.executable, "-m", "uv", "sync", "--frozen", "--extra", "dev"], CLONE, steps)
    py = str(CLONE / ".venv" / "bin" / "python")
    env = {"SA_DATA_TASKS": str(BASE / "data" / "tasks")}
    # S67: targeted check of the case-7 fix (c14061c) first, then the full clean-clone suite.
    ok &= step("pytest_case7", [py, "-m", "pytest", "-q", "-rs",
                                "tests/test_faults.py::test_fault_case_quick[7]"], CLONE, steps, env=env)
    ok &= step("pytest", [py, "-m", "pytest", "-q", "-rs"], CLONE, steps, env=env)
    summary = {"host": "colab", "kind": "pytest_only", "ok": bool(ok),
               "python": sys.version.split()[0], "steps": steps}
    (BASE / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("SUMMARY_OK" if ok else "SUMMARY_FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
