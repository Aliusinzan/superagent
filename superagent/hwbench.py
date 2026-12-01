"""Hardware profile on demand (s89): `superagent run` measures the machine itself when bench/hardware.json is missing,
belongs to another machine, or lacks the rates the planner needs.

Why: bench/hardware.json is gitignored (machine-local). Without it menu.load_hardware() falls back to the smallest
VRAM guard in config.yaml (9.5 GB) and no measured rates, so every time estimate is None. s89 (2026-12-01): the 4090
had been re-cloned without re-running the benchmark; the heavy-stage critic read "est_minutes null" and "9.0 GB vs a
9.5 GB limit" (on a 24 GB card) and overturned the large fine-tunes, and the run stayed at 74.2 CV vs 77.87 before.

So a clean clone on a new device benchmarks itself before its first run (bench/day1_benchmark.py in a child process,
~10 min on a GPU), writing bench/hardware.json and bench/hardware_<machine>.json. The time is machine setup, taken
before the run's clock starts (state t_start), and recorded in <run_dir>/hardware_check.json. A failed benchmark
never stops the run: the previous file (if any) is restored and the run goes on with what it had, loudly logged.
`SA_AUTOBENCH=0` or config `hardware.auto_bench: false` turns the check into a report only (tests set it).
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench" / "day1_benchmark.py"
REF_MODELS = ("BAAI/bge-small-en-v1.5", "facebook/dinov2-small")  # bench REF_EMBED: its embed/finetune rates
GPU_RATES = ("finetune_text", "embed_text")   # what the heavy stage's estimates read on a GPU machine
BENCH_TIMEOUT_S = 60 * 60
CHECK_FILE = "hardware_check.json"


def here() -> dict:
    """This machine's identity as the benchmark records it (cheap: no allocation)."""
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        name = torch.cuda.get_device_name(0) if cuda else None
    except ImportError:
        cuda, name = False, None
    return {"cuda": cuda, "gpu_name": name}


def needs_bench(path: Path, ident: dict) -> str | None:
    """Why the profile at `path` cannot be used on this machine (None = it can)."""
    path = Path(path)
    if not path.exists():
        return "no bench/hardware.json on this machine"
    try:
        hw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"bench/hardware.json unreadable ({type(e).__name__})"
    if bool(hw.get("cuda")) != ident["cuda"] or (ident["cuda"] and hw.get("gpu_name") != ident["gpu_name"]):
        return (f"bench/hardware.json is from another machine (file: {hw.get('gpu_name') or 'no GPU'} on "
                f"{hw.get('hostname')}; here: {ident['gpu_name'] or 'no GPU'})")
    if ident["cuda"]:
        fam = hw.get("families") or {}
        miss = [k for k in GPU_RATES if "sec_per_unit" not in (fam.get(k) or {})]
        if miss:
            return f"bench/hardware.json has no measured rate for {miss}"
    return None


def _enabled(cfg: dict) -> bool:
    return (bool(((cfg or {}).get("hardware") or {}).get("auto_bench", True))
            and os.environ.get("SA_AUTOBENCH", "1") != "0")


def ensure(run_dir: Path, cfg: dict, hw_path: Path | None = None, log=print) -> dict:
    """Check the profile; benchmark this machine when it is missing, foreign or incomplete. Never raises for a
    benchmark problem. Returns the record, also written to <run_dir>/hardware_check.json."""
    from .menu import HARDWARE_JSON
    hw_path = Path(hw_path) if hw_path else HARDWARE_JSON
    run_dir = Path(run_dir)
    ident = here()
    reason = needs_bench(hw_path, ident)
    rec: dict = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "here": ident, "reason": reason, "ran": False}
    prev = _load(run_dir / CHECK_FILE)
    if reason is None:
        rec["ok"] = True
    elif prev.get("ran"):   # a resumed run (watchdog restart) does not benchmark twice
        rec.update(ok=False, skipped="this run folder already benchmarked once", previous=prev)
        log(f"hardware: WARNING {reason}; already benchmarked once for this run folder, going on")
    elif not _enabled(cfg):
        rec.update(ok=False, skipped="auto-bench off (SA_AUTOBENCH=0 or hardware.auto_bench: false)")
        log(f"hardware: WARNING {reason}; auto-bench off, so time and memory estimates use the fallback")
    else:
        rec.update(_bench(run_dir, cfg, hw_path, ident, reason, log))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / CHECK_FILE).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _load(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _bench(run_dir: Path, cfg: dict, hw_path: Path, ident: dict, reason: str, log) -> dict:
    from . import weights as W
    log(f"hardware: {reason}: benchmarking this machine before the run (~10 min on a GPU; not on the run's clock)")
    out: dict = {"ran": True}
    try:  # the reference encoders the benchmark times (embed + fine-tune rates); none needed for the rest
        wr = W.ensure(list(REF_MODELS), cfg, budget_min=1e9, log=log)
        out["weights_missing"] = wr.get("missing_after", [])
    except Exception as e:  # noqa: BLE001 - the benchmark records the missing rates itself
        out["weights_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    backup = None
    if hw_path.exists():
        backup = hw_path.with_name(f"{hw_path.name}.bak_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.copy2(hw_path, backup)
        out["backup"] = str(backup)
    machine = os.environ.get("SA_MACHINE") or socket.gethostname()
    bench_log = run_dir / "hardware_bench.log"
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        with open(bench_log, "w", encoding="utf-8") as fh:
            p = subprocess.run([sys.executable, str(BENCH), "--machine", machine, "--out", str(hw_path)],
                               cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, timeout=BENCH_TIMEOUT_S)
        out["exit"] = p.returncode
    except subprocess.TimeoutExpired:
        out["exit"] = "timeout"
    except OSError as e:
        out["exit"] = f"{type(e).__name__}: {e}"[:200]
    out["minutes"] = round((time.time() - t0) / 60, 2)
    left = needs_bench(hw_path, ident) if out["exit"] == 0 else f"benchmark exit {out['exit']}"
    if left is None:
        hw = json.loads(hw_path.read_text(encoding="utf-8"))
        out.update(ok=True, vram_guard_gb=hw.get("vram_guard_gb"), gpu_name=hw.get("gpu_name"))
        log(f"hardware: benchmark done in {out['minutes']:.1f} min: {hw.get('gpu_name') or 'CPU only'}, "
            f"VRAM guard {hw.get('vram_guard_gb')} GB -> {hw_path}")
        return out
    out.update(ok=False, problem=left)
    if out["exit"] != 0:   # a broken or partial file is worse than the previous state
        if backup is not None:
            shutil.copy2(backup, hw_path)
        elif hw_path.exists():
            hw_path.unlink()
    log(f"hardware: WARNING benchmark did not give a usable profile ({left}); see {bench_log}. "
        f"The run goes on with {'the previous file' if backup else 'the fallback'}.")
    return out
