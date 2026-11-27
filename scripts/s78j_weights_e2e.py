"""s78j end-to-end check of the run's `weights` stage: an image task, an EMPTY Hugging Face cache, a real
`superagent run --strategy ladder`. Arm A: the hub as configured. Arm B: the hub made unreachable
(HF_ENDPOINT -> a dead local port), so every fetch must come from ModelScope.

    python scripts/s78j_weights_e2e.py <work_dir> [A] [B]

Prints per arm: weights.json (fetched, source, minutes, missing_after), the floor family and the ladder rungs that
ran. The empty caches are deleted at the end (about 1.1 GB each).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    work = Path(sys.argv[1]).resolve()
    arms = sys.argv[2:] or ["A", "B"]
    from faults.suite import image_task
    task = work / "task"
    if not task.exists():
        image_task(task, 40, 12)
    for arm in arms:
        hub, run = work / f"hub_{arm}", work / f"run_{arm}"
        for d in (hub, run):
            shutil.rmtree(d, ignore_errors=True)
        hub.mkdir(parents=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("SA_LLM")}
        env.update(HF_HUB_CACHE=str(hub), PYTHONUTF8="1")
        env.pop("SA_CONFIG", None)
        if arm == "B":
            env["HF_ENDPOINT"] = "http://127.0.0.1:9"
        log = work / f"run_{arm}.log"
        with open(log, "w", encoding="utf-8") as f:
            code = subprocess.run([sys.executable, "-m", "superagent", "run", str(task), "--out", str(run),
                                   "--strategy", "ladder", "--budget-min", "60"], cwd=ROOT, env=env,
                                  stdout=f, stderr=subprocess.STDOUT).returncode
        w = json.loads((run / "weights.json").read_text(encoding="utf-8")) if (run / "weights.json").exists() else {}
        print(f"== arm {arm}: exit {code}")
        print("weights:", json.dumps({"missing_before": w.get("missing_before"), "minutes": w.get("minutes"),
                                      "missing_after": w.get("missing_after"),
                                      "sources": {m: (r.get("source"), [(t["source"], t["s"], t.get("ok"))
                                                                         for t in r.get("tries", [])])
                                                  for m, r in (w.get("fetched") or {}).items()}}))
        for p in sorted((run / "exps").glob("*/result.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            c = r.get("config") or {}
            print(f"  {p.parent.name}: {c.get('family')} {c.get('model', '')} {r.get('status')} cv={r.get('cv')}")
        lines = [ln for ln in log.read_text(encoding="utf-8").splitlines() if "weights" in ln or ln.startswith("done")]
        print("  log:", *lines[-8:], sep="\n    ")
        shutil.rmtree(hub, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
