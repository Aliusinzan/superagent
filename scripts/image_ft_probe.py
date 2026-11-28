"""Image fine-tune probe (session 79): on harder image sets, how far does a full fine-tune get past the frozen
encoder probe, and does a low backbone learning rate (the LP-FT motivation: a random head's early gradients
distort pretrained features) help ViT backbones? Free: no LLM call.

Works on a scratch copy of a finished `superagent run` folder (normally `--strategy ladder`, whose rungs already
hold the frozen embeds and one ConvNeXt-T fine-tune); the original stays untouched. Each `--models` key is
`model[@augment[@lr]]` and becomes one finetune_image experiment, admitted through the menu (schema, data,
hardware guard) and run through the executor on the run's own folds (5 folds + refit), with whole-GPU peak
VRAM sampled as in finetune_probe.py. `--frozen` adds one embed_image experiment per distinct encoder first.
Then one stack per fine-tune (shipped + it) and, with `--stack-all`, shipped + every ok fine-tune.

    python scripts/image_ft_probe.py --from-run runs/s79/p10/ladder --out runs/s79/p10/probe --stack-all \
        --models facebook/dinov2-base@standard@2e-5 facebook/dinov2-base timm/convnext_tiny.fb_in22k_ft_in1k@strong

Writes <out>/image_ft_probe.json (rows appended as they finish; failed rows are retried on resume).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from finetune_probe import _copy, _gpu_used_mb, _VramPeak  # noqa: E402


def parse_key(key: str, default_lr: float, default_augment: str) -> tuple[str, str, float]:
    """`model[@augment[@lr]]` -> (model, augment, lr)."""
    parts = key.split("@")
    model = parts[0]
    augment = parts[1] if len(parts) > 1 and parts[1] else default_augment
    lr = float(parts[2]) if len(parts) > 2 and parts[2] else default_lr
    if len(parts) > 3:
        raise ValueError(f"bad model key {key!r}: expected model[@augment[@lr]]")
    return model, augment, lr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True, help="model[@augment[@lr]] keys, run in this order")
    ap.add_argument("--frozen", action="store_true", help="also an embed_image probe per distinct encoder")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4, help="default backbone lr (the runner default)")
    ap.add_argument("--augment", default="standard")
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--timeout-min", type=float, default=240)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stack-all", action="store_true")
    args = ap.parse_args()

    from superagent import encoders as E
    from superagent.executor import run_experiment
    from superagent.menu import admit
    from superagent.task import TaskSpec

    _copy(args.from_run, args.out)
    run = args.out
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    prof = json.loads((run / "profile.json").read_text(encoding="utf-8"))
    sel = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    shipped = sel.get("chosen") or sel.get("final") or sel.get("selected")
    res_path = run / "image_ft_probe.json"
    out = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {"rows": [], "stacks": []}
    out.update({"from_run": str(args.from_run), "shipped": shipped, "size": args.size,
                "batch_size": args.batch_size, "epochs": args.epochs, "max_steps": args.max_steps,
                "seed": args.seed})
    done = {r["key"] for r in out["rows"] if r.get("status") == "ok"}
    out["rows"] = [r for r in out["rows"] if r.get("status") == "ok"]

    def save():
        res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    jobs: list[tuple[str, str, dict]] = []  # (key, exp id, raw config)
    parsed = [(k, *parse_key(k, args.lr, args.augment)) for k in args.models]
    if args.frozen:
        for i, m in enumerate(dict.fromkeys(p[1] for p in parsed), 1):
            jobs.append((f"frozen:{m}", f"fz{i:02d}", {"family": "embed_image", "model": m, "size": args.size}))
    for i, (key, model, augment, lr) in enumerate(parsed, 1):
        jobs.append((key, f"ift{i:02d}", {
            "family": "finetune_image", "model": model, "size": args.size, "batch_size": args.batch_size,
            "grad_accum": 1, "epochs": args.epochs, "lr": lr, "precision": "bf16", "max_steps": args.max_steps,
            "augment": augment, "seed": args.seed}))

    for key, eid, raw in jobs:
        if key in done:
            continue
        if (run / "exps" / eid).exists():
            shutil.rmtree(run / "exps" / eid)
        model = raw["model"]
        row = {"exp": eid, "key": key, "family": raw["family"], "model": model, "lr": raw.get("lr"),
               "augment": raw.get("augment"), "params_m": (E.REGISTRY.get(model) or {}).get("params_m")}
        if not E.available(model):
            row["status"] = "not_cached"
        else:
            try:
                adm = admit({**raw, "name": eid}, spec, run_dir=run, profile=prof)
                row["estimate"] = adm.estimate
                idle = _gpu_used_mb()
                with _VramPeak() as vp:
                    r = run_experiment(run, eid, adm.runner, timeout_s=args.timeout_min * 60)
                row.update({"status": r["status"], "minutes": r["minutes"],
                            "cv": (r.get("cv") or {}).get("mean"), "se": (r.get("cv") or {}).get("se"),
                            "gpu_idle_mb": idle, "gpu_peak_mb": vp.peak,
                            "peak_vram_gb": round((vp.peak - (idle or 0)) / 1024, 2) if vp.peak else None,
                            "error": (r.get("error") or {}).get("message") if r["status"] != "ok" else None})
            except Exception as e:  # one refusal or crash must not stop the other probes
                row.update({"status": "refused", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        out["rows"].append(row)
        save()
        print(json.dumps(row), flush=True)

    stacks = []
    ok_ft = [r["exp"] for r in out["rows"] if r.get("status") == "ok" and r["family"] == "finetune_image"]
    groups = [[e] for e in ok_ft] if shipped else []
    if shipped and args.stack_all and len(ok_ft) >= 2:
        groups.append(list(ok_ft))
    for extra in groups:
        members = [shipped] + [e for e in extra if e != shipped]
        name = "stk_" + "_".join(members) if len(extra) == 1 else f"stk_{shipped}_allft"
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
