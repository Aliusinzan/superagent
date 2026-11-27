"""S78f Colab probe: DeBERTa-v3-large fine-tune, pair difference and antisymmetric cross-encoder, on the
headlines run copy, via scripts/finetune_probe.py (menu admit + executor, pairwise difference, max_len 64,
batch 16, 3 epochs, same settings as the s75 gpu2 probe), then stacks shipped + each and shipped + all.

Not part of the agent. Expects (uploaded beforehand):
    /content/sa/superagent.bundle    `git bundle create ... main`
    /content/sa/headlines_src.tar    runs/cmp_s70/base/headlines from gpu2 without final/ and cache/
Steps: untar, uv, clone, uv sync, weights (bench refs + the two encoders), day-1 bench (base, embed, finetune),
probe. Writes /content/sa/summary.json (steps) and /content/sa/DONE when finished; the probe result is
/content/sa/out/headlines/finetune_probe.json. LLM-free: no key on the VM.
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
HF = Path("/content/hf")
MODELS = ["microsoft/deberta-v3-large", "microsoft/deberta-v3-large@cross"]
BENCH_REFS = ["BAAI/bge-small-en-v1.5", "facebook/dinov2-small"]
ENV = {"HF_HOME": str(HF), "PYTHONIOENCODING": "utf-8"}


def step(name: str, cmd: list[str], cwd: Path, steps: list, env: dict | None = None) -> bool:
    t0 = time.time()
    log = LOGS / f"{name}.log"
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, **ENV, **(env or {})})
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
    rec = {"step": name, "exit": proc.returncode, "minutes": round((time.time() - t0) / 60, 2),
           "last_line": tail[0][-600:]}
    steps.append(rec)
    (BASE / "summary.json").write_text(json.dumps({"steps": steps}, indent=2), encoding="utf-8")
    print(json.dumps(rec), flush=True)
    return proc.returncode == 0


def main() -> int:
    for d in (CLONE, LOGS, BASE / "src", BASE / "out"):
        shutil.rmtree(d, ignore_errors=True)
    LOGS.mkdir(parents=True)
    (BASE / "src").mkdir()
    (BASE / "DONE").unlink(missing_ok=True)
    steps: list = []
    ok = step("untar", ["tar", "-xf", str(BASE / "headlines_src.tar"), "-C", str(BASE / "src")], BASE, steps)
    ok = ok and step("pip_uv", [sys.executable, "-m", "pip", "install", "-q", "uv"], BASE, steps)
    ok = ok and step("clone", ["git", "clone", "-q", "-b", "main", str(BASE / "superagent.bundle"), str(CLONE)],
                     BASE, steps)
    ok = ok and step("uv_sync", [sys.executable, "-m", "uv", "sync", "--frozen"], CLONE, steps)
    py = str(CLONE / ".venv" / "bin" / "python")
    dl = ("import sys; from huggingface_hub import snapshot_download as s\n"
          "for m in sys.argv[1:]:\n"
          "    print(m, s(m, allow_patterns=['*.json', '*.txt', '*.model', '*.safetensors', 'merges.txt',"
          " 'vocab*', 'tokenizer*', 'sentencepiece*', '*.py', 'pytorch_model.bin']), flush=True)\n")
    ok = ok and step("weights", [py, "-c", dl, *BENCH_REFS, *sorted({m.split("@")[0] for m in MODELS})], CLONE, steps)
    ok = ok and step("bench_base", [py, "bench/day1_benchmark.py", "--machine", "colab_a100"], CLONE, steps)
    ok = ok and step("bench_embed", [py, "bench/day1_benchmark.py", "--machine", "colab_a100", "--only", "embed"],
                     CLONE, steps)
    ok = ok and step("bench_ft", [py, "bench/day1_benchmark.py", "--machine", "colab_a100", "--only", "finetune"],
                     CLONE, steps)
    ok = ok and step("gpu", ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"],
                     CLONE, steps)
    ok = ok and step("probe", [py, "scripts/finetune_probe.py", "--from-run", str(BASE / "src" / "headlines"),
                               "--out", str(BASE / "out" / "headlines"), "--timeout-min", "240",
                               "--max-len", "64", "--batch-size", "16", "--stack-all", "--models", *MODELS],
                     CLONE, steps)
    shutil.copy(CLONE / "bench" / "hardware.json", BASE / "hardware_colab.json") \
        if (CLONE / "bench" / "hardware.json").exists() else None
    (BASE / "DONE").write_text("ok" if ok else "failed", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
