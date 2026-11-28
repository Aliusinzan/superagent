"""Cache every pretrained weight on the menu so experiments can run with the network blocked.

Usage:
    python scripts/setup_weights.py            # download into the Hugging Face cache (HF_HOME)
    python scripts/setup_weights.py --verify   # load each model with HF_HUB_OFFLINE=1
    python scripts/setup_weights.py --one MODEL --source hf|ms   # one model, one source; prints one JSON line
                                                                 # (superagent/weights.py, the run's `weights` stage)

If huggingface.co is unreachable and HF_ENDPOINT is unset, the mirror https://hf-mirror.com is used. A model the hub
cannot deliver is fetched from ModelScope (modelscope.cn mirrors the same repos; s78i: hf-mirror stalls on big files
from some networks), into the hub cache layout `superagent.encoders.local_path` reads, each file checked against
ModelScope's sha256 and size.
Writes a summary to model_cache_status.json in the repo root.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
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
    ("facebook/dinov2-large", "transformers"),
    ("openai/clip-vit-base-patch16", "transformers"),
    ("timm/convnext_tiny.fb_in22k_ft_in1k", "timm"),
    ("timm/resnet50.a1_in1k", "timm"),
    ("timm/efficientnet_b2.ra_in1k", "timm"),
]

ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "*.spm", "tokenizer*", "*.py", "merges.txt", "vocab*"]
MS_ALLOW = [a for a in ALLOW if a != "*.py"]   # ModelScope repos carry a configuration.py-free copy; no code files
MS_API = "https://modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true"
MS_FILE = "https://modelscope.cn/models/{repo}/resolve/master/{path}"
# ModelScope ids that differ from the hub id (s78j: openai/clip-vit-base-patch16 is 404 there; the mirror ships
# pytorch_model.bin only, which encoders.local_path and from_pretrained accept)
MS_ALIAS = {"openai/clip-vit-base-patch16": "openai-mirror/clip-vit-base-patch16"}


def reachable(url: str, timeout: float = 6.0) -> bool:
    try:
        urllib.request.urlopen(url, timeout=timeout)
        return True
    except Exception:
        return False


def _hub_endpoint() -> None:
    if not os.environ.get("HF_ENDPOINT") and not reachable("https://huggingface.co"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def fetch_hf(repo: str) -> dict:
    from huggingface_hub import snapshot_download
    _hub_endpoint()
    t0 = time.time()
    path = snapshot_download(repo_id=repo, allow_patterns=ALLOW)
    if not any(Path(path).rglob("*.safetensors")):  # some repos ship only pytorch_model.bin
        path = snapshot_download(repo_id=repo, allow_patterns=ALLOW + ["pytorch_model.bin", "*.pth"])
    size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    return {"ok": True, "source": "hf", "gb": round(size / 1e9, 3), "s": round(time.time() - t0, 1),
            "endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co")}


def fetch_ms(repo: str) -> dict:
    """ModelScope -> <hub cache>/models--<org>--<name>/snapshots/ms-<rev>/ + refs/main."""
    from huggingface_hub import constants
    t0 = time.time()
    ms = MS_ALIAS.get(repo, repo)
    with urllib.request.urlopen(MS_API.format(repo=ms), timeout=30) as r:
        files = [f for f in json.loads(r.read().decode("utf-8"))["Data"]["Files"] if f.get("Type") == "blob"]
    want = [f for f in files if any(fnmatch.fnmatch(f["Name"], pat) for pat in MS_ALLOW)]
    if not any(f["Name"].endswith(".safetensors") for f in want):
        want += [f for f in files if f["Name"] == "pytorch_model.bin"]
    if not any(f["Name"] == "config.json" for f in want):
        raise RuntimeError("no config.json on ModelScope")
    rev = max(f.get("CommittedDate", 0) for f in want)
    root = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    snap = root / "snapshots" / f"ms-{rev}"
    for f in want:
        dst = snap / f["Path"]
        if dst.exists() and dst.stat().st_size == f.get("Size"):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        h = hashlib.sha256()
        url = MS_FILE.format(repo=ms, path=f["Path"])
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as out:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                out.write(chunk)
        if f.get("Sha256") and h.hexdigest() != f["Sha256"]:
            tmp.unlink()
            raise RuntimeError(f"sha256 mismatch for {f['Path']}")
        tmp.replace(dst)
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / "main").write_text(snap.name, encoding="utf-8")
    return {"ok": True, "source": "ms", "files": len(want), "gb": round(sum(f.get("Size", 0) for f in want) / 1e9, 3),
            "s": round(time.time() - t0, 1)}


def download() -> dict:
    _hub_endpoint()
    out = {"endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"), "models": {}}
    for repo, _ in MODELS:
        try:
            out["models"][repo] = fetch_hf(repo)
        except Exception as e:  # keep going; one failed model must not block the rest
            hub_err = f"{type(e).__name__}: {str(e)[:200]}"
            try:
                out["models"][repo] = {**fetch_ms(repo), "hub_error": hub_err}
            except Exception as e2:  # noqa: BLE001
                out["models"][repo] = {"ok": False, "error": hub_err,
                                       "ms_error": f"{type(e2).__name__}: {str(e2)[:200]}"}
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
    ap.add_argument("--one", metavar="MODEL", help="fetch one model only (no status file); prints one JSON line")
    ap.add_argument("--source", choices=("hf", "ms"), default="hf", help="with --one: the hub or ModelScope")
    args = ap.parse_args()
    if args.one:
        print(json.dumps((fetch_hf if args.source == "hf" else fetch_ms)(args.one)), flush=True)
        return 0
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
