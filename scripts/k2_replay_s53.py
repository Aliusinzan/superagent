"""Offline replay of every s53 K2 draft (a0) through gates 1-6 with the current code. No LLM: a repair request
raises. Development record for session 54 (reads the main checkout's runs/k2_s53 and runs/src_s46_practice).
Usage: python scripts/k2_replay_s53.py <repo root> <fresh output dir>; result in runs/k2_s54_replay/replay.json."""
import importlib.util
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    WT = Path(sys.argv[1])
    OUT = Path(sys.argv[2])
    sys.path.insert(0, str(WT))
    spec_ = importlib.util.spec_from_file_location("k2_check", WT / "scripts" / "k2_check.py")
    K2 = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(K2)
    from superagent.codegen import Codegen
    from superagent.task import TaskSpec

    class NoLLM:
        ledger = None

        def chat(self, *a, **k):
            raise RuntimeError("replay asked the LLM for a repair")

    S53 = Path("D:/Superagent/Superagent Main working folder/superagent/runs/k2_s53")
    SRC = Path("D:/Superagent/Superagent Main working folder/superagent/runs/src_s46_practice")
    rows = []
    for i in (2, 3, 4, 6, 7, 8):
        run = OUT / f"run{i}"
        K2.prepare(SRC / f"p0{i}", run)
        spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
        base, _ = K2.base_config(run, spec)
        reqs = K2.requests_for(spec)
        cg = Codegen(run, NoLLM(), timeout_s=1800, draft_role="flash")
        for j, (kind, brief) in enumerate(reqs, 1):
            exp = f"k{j:02d}"
            src = S53 / f"run{i}" / "codegen" / exp / "a0" / "code.py"
            if not src.exists():
                continue
            try:
                o = cg.attempt(kind, brief, base, exp_id=exp, incumbent="floor",
                               source=src.read_text(encoding="utf-8"))["codegen"]
                row = {"set": f"p0{i}", "exp": exp, "stage": o["final_stage"], "outcome": o["final_outcome"],
                       "attempts": o["attempts"], "rewrites": o["rewrites"]}
            except RuntimeError as e:
                row = {"set": f"p0{i}", "exp": exp, "stage": "needs_repair", "error": str(e)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    (OUT / "replay.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
