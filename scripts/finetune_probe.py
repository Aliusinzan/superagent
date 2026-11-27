"""Fine-tune probe (session 75b, open question (e)): does a full fine-tune of a ~335M encoder beat the shipped
model on a pair task, and what does it cost on this GPU (peak VRAM, minutes)? Free: no LLM call.

Works on a scratch copy of a finished `superagent run` folder (the original stays untouched). For each requested
text encoder: one pairwise-difference finetune_text experiment over the structure's first parallel pair, admitted
through the menu (schema, data, hardware guard; the whitelist arm's `max_finetune_params_m` is not involved) and
run through the executor on the run's own folds (5 folds + refit). Whole-GPU used memory is sampled with
nvidia-smi every 2 s while each experiment runs (peak minus the idle reading = the experiment's peak VRAM).
Then one stack per fine-tune: the run's shipped model + that fine-tune, gated against the shipped model.

    python scripts/finetune_probe.py --from-run runs/cmp_s70/base/headlines --out runs/ftprobe_s75/headlines \
        --models BAAI/bge-small-en-v1.5 intfloat/e5-large-v2

Writes <out>/finetune_probe.json (rows are appended as they finish, so a crash keeps the earlier ones).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return  # resume: keep finished probe experiments
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("final", "work"))


def _gpu_used_mb() -> float | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return sum(float(x) for x in out.split())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


class _VramPeak:
    """Background sampler of whole-GPU used memory (MB)."""

    def __init__(self, every_s: float = 2.0):
        self.every_s, self.peak, self._stop = every_s, None, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            v = _gpu_used_mb()
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)
            self._stop.wait(self.every_s)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=15)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True,
                    help="text encoder ids to fine-tune, in order; suffix @cross for a cross-encoder (default @difference)")
    ap.add_argument("--cross-max-len", type=int, default=None,
                    help="tokens for the joined pair in @cross rows (default 2 x --max-len)")
    ap.add_argument("--max-len", type=int, default=256, help="tokens per side (default = the ladder's fine-tune)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--timeout-min", type=float, default=240)
    ap.add_argument("--seed", type=int, default=42, help="training seed for every fine-tune (folds stay the run's own)")
    ap.add_argument("--stack-all", action="store_true",
                    help="also stack the shipped model + every ok fine-tune together (needs >= 2 ok rows)")
    args = ap.parse_args()

    from superagent import encoders as E
    from superagent.executor import run_experiment
    from superagent.menu import admit
    from superagent.task import TaskSpec

    _copy(args.from_run, args.out)
    run = args.out
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    st = json.loads((run / "structure.json").read_text(encoding="utf-8"))
    prof = json.loads((run / "profile.json").read_text(encoding="utf-8"))
    sel = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    shipped = sel.get("chosen") or sel.get("final") or sel.get("selected")
    a, b = st["parallel"][0]["a"], st["parallel"][0]["b"]
    res_path = run / "finetune_probe.json"
    out = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {"rows": [], "stacks": []}
    out.update({"from_run": str(args.from_run), "shipped": shipped, "max_len": args.max_len,
                "batch_size": args.batch_size, "epochs": args.epochs, "lr": args.lr, "seed": args.seed})
    done = {r.get("key", r["model"]) for r in out["rows"] if r.get("status") == "ok"}
    out["rows"] = [r for r in out["rows"] if r.get("status") == "ok"]  # a failed row is retried on resume

    def save():
        res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for i, key in enumerate(args.models, 1):
        if key in done:
            continue
        model, _, mode = key.partition("@")
        mode = mode or "difference"
        max_len = (args.cross_max_len or 2 * args.max_len) if mode == "cross" else args.max_len
        eid = f"ft{i:02d}"
        if (run / "exps" / eid).exists():
            shutil.rmtree(run / "exps" / eid)
        row = {"exp": eid, "key": key, "model": model, "mode": mode, "max_len": max_len,
               "params_m": (E.REGISTRY.get(model) or {}).get("params_m")}
        if not E.available(model):
            row["status"] = "not_cached"
        else:
            raw = {"family": "pairwise", "mode": mode, "a": a, "b": b, "name": eid, "seed": args.seed,
                   "base": {"family": "finetune_text", "model": model, "max_len": max_len,
                            "batch_size": args.batch_size, "grad_accum": 1, "epochs": args.epochs, "lr": args.lr,
                            "precision": "bf16", "max_steps": 3000, "seed": args.seed}}
            try:
                adm = admit(raw, spec, run_dir=run, profile=prof)
                row["estimate"] = adm.estimate
                idle = _gpu_used_mb()
                with _VramPeak() as vp:
                    r = run_experiment(run, eid, adm.runner, timeout_s=args.timeout_min * 60)
                row.update({"status": r["status"], "minutes": r["minutes"],
                            "cv": (r.get("cv") or {}).get("mean"), "se": (r.get("cv") or {}).get("se"),
                            "gpu_idle_mb": idle, "gpu_peak_mb": vp.peak,
                            "peak_vram_gb": round((vp.peak - (idle or 0)) / 1024, 2) if vp.peak else None,
                            "peak_mem_gb": (r.get("sandbox") or {}).get("peak_mem_gb"),
                            "error": (r.get("error") or {}).get("message") if r["status"] != "ok" else None})
            except Exception as e:  # a refusal or crash on one encoder must not stop the others
                row.update({"status": "refused", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        out["rows"].append(row)
        save()
        print(json.dumps(row), flush=True)

    stacks = []
    ok_exps = [r["exp"] for r in out["rows"] if r.get("status") == "ok"]
    groups = [[e] for e in ok_exps] if shipped else []
    if shipped and args.stack_all and len(ok_exps) >= 2:
        groups.append(list(ok_exps))
    for extra in groups:
        members = [shipped] + extra
        name = "stk_" + "_".join(members) if len(extra) == 1 else f"stk_{shipped}_all"
        if (run / "exps" / name).exists():
            shutil.rmtree(run / "exps" / name)
        try:
            adm = admit({"family": "stack", "members": members, "incumbent": shipped, "name": name},
                        spec, run_dir=run, profile=prof)
            s = run_experiment(run, name, adm.runner)
            cv = s.get("cv") or {}
            inc_cv = json.loads((run / "exps" / shipped / "cv.json").read_text(encoding="utf-8"))
            stacks.append({"exp": name, "members": members, "status": s["status"], "cv": cv.get("mean"),
                           "se": cv.get("se"), "incumbent_cv": inc_cv.get("mean"),
                           "kept": (cv.get("stack") or {}).get("kept"), "keep": cv.get("keep")})
        except Exception as e:
            stacks.append({"exp": name, "status": "refused", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        print(json.dumps(stacks[-1]), flush=True)
    out["stacks"] = stacks
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
