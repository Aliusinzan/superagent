"""Cache every pretrained weight on the menu so experiments can run with the network blocked.

Usage:
    python scripts/setup_weights.py            # download into the Hugging Face cache (HF_HOME)
    python scripts/setup_weights.py --verify   # load each model with HF_HUB_OFFLINE=1

If huggingface.co is unreachable and HF_ENDPOINT is unset, the mirror https://hf-mirror.com is used.
Writes a summary to model_cache_status.json in the repo root.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (repo_id, loader) -- loader decides how --verify loads it.
MODELS: list[tuple[str, str]] = [
    # text
    ("BAAI/bge-small-en-v1.5", "transformers"),
    ("BAAI/bge-m3", "transformers"),
    ("intfloat/e5-base-v2", "transformers"),
    ("microsoft/deberta-v3-small", "transformers"),
    ("microsoft/deberta-v3-base", "transformers"),
    ("microsoft/deberta-v3-large", "transformers"),
    ("Qwen/Qwen3-Embedding-0.6B", "transformers"),
    ("Qwen/Qwen3-Embedding-4B", "transformers"),
    ("BAAI/bge-large-en-v1.5", "transformers"),
    ("intfloat/e5-large-v2", "transformers"),
    # image
    ("facebook/dinov2-small", "transformers"),
    ("facebook/dinov2-base", "transformers"),
    ("openai/clip-vit-base-patch16", "transformers"),
    ("timm/convnext_tiny.fb_in22k_ft_in1k", "timm"),
    ("timm/resnet50.a1_in1k", "timm"),
    ("timm/efficientnet_b2.ra_in1k", "timm"),
]

ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "*.spm", "tokenizer*", "*.py", "merges.txt", "vocab*"]


def reachable(url: str, timeout: float = 6.0) -> bool:
    try:
        urllib.request.urlopen(url, timeout=timeout)
        return True
    except Exception:
        return False


def download() -> dict:
    if not os.environ.get("HF_ENDPOINT") and not reachable("https://huggingface.co"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    from huggingface_hub import snapshot_download

    out = {"endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"), "models": {}}
    for repo, _ in MODELS:
        t0 = time.time()
        try:
            path = snapshot_download(repo_id=repo, allow_patterns=ALLOW)
            if not any(Path(path).rglob("*.safetensors")):  # some repos ship only pytorch_model.bin
                path = snapshot_download(repo_id=repo, allow_patterns=ALLOW + ["pytorch_model.bin", "*.pth"])
            size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
            out["models"][repo] = {"ok": True, "gb": round(size / 1e9, 3), "s": round(time.time() - t0, 1)}
        except Exception as e:  # keep going; one failed model must not block the rest
            out["models"][repo] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(repo, out["models"][repo], flush=True)
    return out


def verify() -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    out = {"offline": True, "models": {}}
    for repo, loader in MODELS:
        try:
            if loader == "timm":
                import timm
                timm.create_model(f"hf-hub:{repo}", pretrained=True)
            else:
                from transformers import AutoConfig, AutoModel
                AutoConfig.from_pretrained(repo)
                AutoModel.from_pretrained(repo)
            out["models"][repo] = {"ok": True}
        except Exception as e:
            out["models"][repo] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(repo, out["models"][repo], flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    res = verify() if args.verify else download()
    res["mode"] = "verify" if args.verify else "download"
    res["host"] = os.environ.get("COMPUTERNAME") or os.uname().nodename
    status = ROOT / "model_cache_status.json"
    prev = json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}
    prev[res["mode"]] = res
    status.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    ok = all(m["ok"] for m in res["models"].values())
    print("ALL OK" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
