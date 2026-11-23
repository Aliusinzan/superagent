"""S65 decision C, conclusive arm on Linux: fault case 10 quick with the image encoder weights cached, with and
without the embed_image rate (2 repeats each). Not part of the agent.

Runs after colab_s65_check.py in the same VM (/content/sa/clone with its .venv). Downloads only the image floor +
image ladder encoders (dinov2-small/base, clip-vit-base-patch16, convnext_tiny; ~1.2 GB), runs
scripts/case10_prereq.py (from the uploaded copy, which also reports floor_weights_cached) and appends one JSON line
per run to /content/sa/c10w/results.jsonl. Writes /content/sa/c10w/DONE at the end.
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
OUT = BASE / "c10w"
PY = str(CLONE / ".venv" / "bin" / "python")
ENCODERS = ["facebook/dinov2-small", "facebook/dinov2-base", "openai/clip-vit-base-patch16",
            "timm/convnext_tiny.fb_in22k_ft_in1k"]
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "*.spm", "tokenizer*", "*.py", "merges.txt", "vocab*"]

DL = ("import sys, json; from huggingface_hub import snapshot_download; "
      f"[print(r, snapshot_download(repo_id=r, allow_patterns={ALLOW!r}), flush=True) for r in {ENCODERS!r}]")


def main() -> int:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    res = OUT / "results.jsonl"
    t0 = time.time()
    dl = subprocess.run([PY, "-c", DL], cwd=str(CLONE), capture_output=True, text=True)
    (OUT / "download.log").write_text(dl.stdout + dl.stderr, encoding="utf-8")
    with open(res, "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "download", "exit": dl.returncode, "minutes": round((time.time() - t0) / 60, 2)})
                + "\n")
    shutil.copy(BASE / "case10_prereq.py", CLONE / "scripts" / "case10_prereq.py")
    hw = CLONE / "bench" / "hardware.json"
    for rep in (1, 2):
        for cond in ("weights_norates", "weights_rates"):
            hw.unlink(missing_ok=True)
            if cond == "weights_rates":
                shutil.copy(CLONE / "bench" / "hardware_gpu2.json", hw)
            p = subprocess.run([PY, "scripts/case10_prereq.py", str(OUT / f"{cond}-{rep}"), f"{cond}-{rep}"],
                               cwd=str(CLONE), capture_output=True, text=True, env={**os.environ})
            line = (p.stdout.strip().splitlines() or [json.dumps({"label": f"{cond}-{rep}", "error": p.stderr[-800:]})])[-1]
            with open(res, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    hw.unlink(missing_ok=True)
    (OUT / "DONE").write_text("ok", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
