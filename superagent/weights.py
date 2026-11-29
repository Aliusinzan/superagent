"""Run-time weight fetch (s78j): the run caches the pretrained weights its route needs, with no human setup step.

Stage `weights` of `superagent run`, after `load` (the modality is known) and before `floor` (route_floor picks the
DINOv2-S floor only when its weights are cached). Only the encoders the route can use are fetched: image tasks the
floor encoder + the ladder's image rungs, text tasks the ladder's text encoder. Experiments still run offline (the
sandbox blocks the network); this stage runs in the orchestrator, before any experiment.

Sources, per model, each in a child process with a hard timeout (a stalled download is killed, never waited on):
  1. the Hugging Face hub (HF_ENDPOINT if set; https://hf-mirror.com when huggingface.co is unreachable);
  2. ModelScope (modelscope.cn mirrors the same repos; s78i: hf-mirror stalls on big files from some networks
     while ModelScope serves them at ~13 MB/s). Files land in the hub cache layout `encoders.local_path` reads, and
     each is checked against ModelScope's sha256 and size.
The whole stage is capped (config `weights.fetch_max_min`, and `weights.fetch_budget_share` of the run budget); the
time counts against the run's clock. A model that cannot be fetched is named in the log and in `weights.json`; the
run goes on (route_floor and the ladder fall back to what is cached). `weights.auto_fetch: false` or env
`SA_WEIGHTS_FETCH=0` turns the stage into a report of what is missing.

The downloads themselves live in scripts/setup_weights.py (`--one MODEL --source hf|ms`): the package has no
HTTP client (test_no_api_call_outside_llm_py); no LLM traffic (that stays in llm.py).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

SETUP = Path(__file__).resolve().parents[1] / "scripts" / "setup_weights.py"  # the downloader (package: no HTTP)
HF_TIMEOUT_S = 240.0     # per model on the hub before ModelScope gets its turn
_DROP_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")


def needed(spec, switches: dict) -> list[str]:
    """Encoders the route can use, in fetch order (the floor's first). Structure-free: modality and columns only."""
    from .evaluate import IMAGE_FLOOR_ENCODER
    from .ladder import HEAVY_IMAGE, HEAVY_PAIR_ENCODER, IMAGE_FINETUNE_ENCODER, IMAGE_RUNG_ENCODERS, TEXT_RUNG_ENCODER
    out: list[str] = []
    if spec.image_col and switches.get("embed_image", False):
        out += [IMAGE_FLOOR_ENCODER, *IMAGE_RUNG_ENCODERS, IMAGE_FINETUNE_ENCODER, *(m for m, _ in HEAVY_IMAGE)]
    if spec.text_cols:
        out.append(TEXT_RUNG_ENCODER)
    if len(spec.text_cols or []) >= 2 or getattr(spec, "modality", None) == "text":
        out.append(HEAVY_PAIR_ENCODER)   # heavy pair rungs (s79c) and the single-text heavy rung (s81)
    return list(dict.fromkeys(out))


def _settings(cfg: dict) -> dict:
    w = (cfg or {}).get("weights") or {}
    auto = bool(w.get("auto_fetch", True)) and os.environ.get("SA_WEIGHTS_FETCH", "1") != "0"
    return {"auto_fetch": auto, "fetch_max_min": float(w.get("fetch_max_min", 15)),
            "fetch_budget_share": float(w.get("fetch_budget_share", 0.1))}


def ensure(models: list[str], cfg: dict, budget_min: float, log=print) -> dict:
    """Fetch the missing ones within the cap. Returns the stage record (also written by the caller)."""
    from .encoders import available
    s = _settings(cfg)
    missing = [m for m in models if not available(m)]
    rec = {"needed": models, "missing_before": missing, "fetched": {}, "auto_fetch": s["auto_fetch"]}
    if not missing:
        return rec
    if not s["auto_fetch"]:
        log(f"weights: not cached and auto-fetch off: {missing} (the ladder uses the cached encoders only)")
        return rec
    cap_s = 60.0 * min(s["fetch_max_min"], s["fetch_budget_share"] * budget_min)
    t0 = time.time()
    for m in missing:
        left = cap_s - (time.time() - t0)
        if left < 10:
            rec["fetched"][m] = {"ok": False, "error": "fetch time cap reached"}
            continue
        r = {"ok": False, "tries": []}
        for source, limit in (("hf", min(HF_TIMEOUT_S, left)), ("ms", None)):
            left = cap_s - (time.time() - t0)
            if left < 10:
                break
            t1 = time.time()
            res = _child(m, source, min(limit or left, left))
            r["tries"].append({"source": source, "s": round(time.time() - t1, 1), **res})
            if res.get("ok") and available(m):
                r.update(ok=True, source=source)
                break
        rec["fetched"][m] = r
        tries = ", ".join(f"{t['source']} {'ok' if t.get('ok') else t.get('error', 'failed')[:80]} "
                          f"({t['s']:.0f} s)" for t in r["tries"])
        log(f"weights: {m}: {'cached' if r['ok'] else 'NOT cached'} [{tries}]")
    rec["minutes"] = round((time.time() - t0) / 60, 2)
    rec["missing_after"] = [m for m in models if not available(m)]
    return rec


def _child(model: str, source: str, timeout_s: float) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _DROP_ENV}
    try:
        p = subprocess.run([sys.executable, str(SETUP), "--one", model, "--source", source], env=env,
                           capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout_s:.0f} s"}
    lines = [ln for ln in (p.stdout or "").splitlines() if ln.startswith("{")]
    if p.returncode == 0 and lines:
        return json.loads(lines[-1])
    tail = ((p.stderr or "") + (p.stdout or "")).strip().splitlines()[-1:] or [f"exit {p.returncode}"]
    return {"ok": False, "error": tail[0][:200]}
