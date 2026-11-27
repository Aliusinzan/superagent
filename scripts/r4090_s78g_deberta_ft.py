"""S78g rented-4090 probe: DeBERTa-v3-large fine-tune, pair difference and antisymmetric cross-encoder, on the
headlines run copy, via scripts/finetune_probe.py (same settings as the s78f Colab driver it replaces:
max_len 64, batch 16, 3 epochs, --stack-all), plus the day-1 bench under the label `r4090`.

Not part of the agent. Expects on the 4090 (Ubuntu 22.04, driver 550):
    ~/sa_repo                       clone of `git bundle create ... main`, `uv sync --frozen --extra dev` done
    ~/sa/headlines_slim.tgz         runs/cmp_s70/base/headlines without final/, cache/ and every model.pkl
                                    except the shipped p18 (stacking reloads only the shipped model)
    ~/hf_home                       weights fetched beforehand via hf-mirror (the probe runs HF_HUB_OFFLINE=1)
Writes ~/sa/summary.json (steps) and ~/sa/DONE; the probe result is ~/sa/out/headlines/finetune_probe.json.
LLM-free: no key needed.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
BASE = HOME / "sa"
REPO = HOME / "sa_repo"
LOGS = BASE / "logs"
MODELS = ["microsoft/deberta-v3-large", "microsoft/deberta-v3-large@cross"]
ENV = {"HF_HOME": str(HOME / "hf_home"), "HF_ENDPOINT": "https://hf-mirror.com", "HF_HUB_OFFLINE": "1",
       "PYTHONIOENCODING": "utf-8"}
CUDA_CHECK = ("import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), "
              "torch.cuda.get_device_name(0)); x = torch.randn(2048, 2048, device='cuda'); "
              "print('matmul ok', float((x @ x).sum()) == float((x @ x).sum()))")


def step(name: str, cmd: list[str], cwd: Path, steps: list) -> bool:
    t0 = time.time()
    log = LOGS / f"{name}.log"
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, **ENV})
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
    rec = {"step": name, "exit": proc.returncode, "minutes": round((time.time() - t0) / 60, 2),
           "last_line": tail[0][-600:]}
    steps.append(rec)
    (BASE / "summary.json").write_text(json.dumps({"steps": steps}, indent=2), encoding="utf-8")
    print(json.dumps(rec), flush=True)
    return proc.returncode == 0


def main() -> int:
    for d in (BASE / "src", BASE / "out"):
        shutil.rmtree(d, ignore_errors=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    (BASE / "src").mkdir()
    (BASE / "DONE").unlink(missing_ok=True)
    py = str(REPO / ".venv" / "bin" / "python")
    steps: list = []
    ok = step("untar", ["tar", "-xzf", str(BASE / "headlines_slim.tgz"), "-C", str(BASE / "src")], BASE, steps)
    ok = ok and step("cuda", [py, "-c", CUDA_CHECK], REPO, steps)
    ok = ok and step("bench_base", [py, "bench/day1_benchmark.py", "--machine", "r4090"], REPO, steps)
    ok = ok and step("bench_embed", [py, "bench/day1_benchmark.py", "--machine", "r4090", "--only", "embed"],
                     REPO, steps)
    ok = ok and step("bench_ft", [py, "bench/day1_benchmark.py", "--machine", "r4090", "--only", "finetune"],
                     REPO, steps)
    ok = ok and step("probe", [py, "scripts/finetune_probe.py", "--from-run", str(BASE / "src" / "headlines"),
                               "--out", str(BASE / "out" / "headlines"), "--timeout-min", "240",
                               "--max-len", "64", "--batch-size", "16", "--stack-all", "--models", *MODELS],
                     REPO, steps)
    if (REPO / "bench" / "hardware.json").exists():
        shutil.copy(REPO / "bench" / "hardware.json", BASE / "hardware_r4090.json")
    (BASE / "DONE").write_text("ok" if ok else "failed", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
