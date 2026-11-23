"""S65 Linux clean-clone verification of the Session-64 decisions (A keep BLAS cap, B subreaper, C case-10 guard).

Not part of the agent. Expects (uploaded beforehand):
    /content/sa/superagent.bundle   `git bundle create ... main`
    /content/sa/tasks.tar           the sa_data/tasks tree (label-free, ~3 MB; sample-task tests)
Steps: untar, uv, clone, `uv sync --frozen --extra dev`, then
    blas_env     A: effective OPENBLAS/OMP/MKL thread values under a 1 GB and the auto cap
    sandbox      B: tests/test_sandbox.py in isolation (timeout/orphan test + the subreaper unit test)
    c10_norates  C: fault case 10 quick on the clean clone (no bench/hardware.json), guard bypassed
    c10_rates    C: same with bench/hardware_gpu2.json copied in as bench/hardware.json (removed afterwards)
    pytest       full offline suite, clean clone (`-q -rs`: tail names every FAILED and SKIPPED with reason)
Writes /content/sa/summary.json and one log per step under /content/sa/logs/. LLM-free: no key on the VM.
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

BLAS = ("import os, json; from superagent.sandbox import worker_env, mem_cap_bytes; "
        "keys=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'); "
        "print(json.dumps({'cpu_count': os.cpu_count(), "
        "'cap_1gb': {k: worker_env(mem_bytes=2**30).get(k) for k in keys}, "
        "'cap_auto': {k: worker_env(mem_bytes=mem_cap_bytes(None)).get(k) for k in keys}}))")


def step(name: str, cmd: list[str], cwd: Path, steps: list, env: dict | None = None) -> bool:
    t0 = time.time()
    log = LOGS / f"{name}.log"
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, **(env or {})})
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
    rec = {"step": name, "exit": proc.returncode, "minutes": round((time.time() - t0) / 60, 2),
           "last_line": tail[0][-600:]}
    steps.append(rec)
    print(json.dumps(rec), flush=True)
    return proc.returncode == 0


def main() -> int:
    for d in (CLONE, LOGS, BASE / "data", BASE / "c10"):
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
    step("blas_env", [py, "-c", BLAS], CLONE, steps)
    step("sandbox", [py, "-m", "pytest", "-q", "-rs", "tests/test_sandbox.py"], CLONE, steps, env=env)
    hw = CLONE / "bench" / "hardware.json"
    hw.unlink(missing_ok=True)
    step("c10_norates", [py, "scripts/case10_prereq.py", str(BASE / "c10" / "norates"), "norates"], CLONE, steps)
    shutil.copy(CLONE / "bench" / "hardware_gpu2.json", hw)
    step("c10_rates", [py, "scripts/case10_prereq.py", str(BASE / "c10" / "rates"), "rates"], CLONE, steps)
    hw.unlink()   # the full suite below is the clean-clone arm
    ok &= step("pytest", [py, "-m", "pytest", "-q", "-rs"], CLONE, steps, env=env)
    summary = {"host": "colab", "kind": "s65_decisions", "ok": bool(ok),
               "python": sys.version.split()[0], "steps": steps}
    (BASE / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("SUMMARY_OK" if ok else "SUMMARY_FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
