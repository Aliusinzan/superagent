"""Encoder probe (session 75): do the larger encoders the TA allowed on 2026-11-25 (Qwen3-Embedding-4B,
bge-large-en-v1.5, e5-large-v2) beat the current ones on a pair task? Free: no LLM call.

Works on a scratch copy of a finished `superagent run` folder (the original stays untouched). For each text
encoder in REGISTRY whose weights are cached: one pairwise-difference embed_linear experiment over the
structure's first parallel pair, admitted through the menu (schema, data, hardware guard) and run through the
executor on the run's own folds. Then two stacks: the run's shipped model + the best probe encoder (gated
against the shipped model), and the floor + every probe encoder.

    python scripts/encoder_probe.py --from-run runs/cmp_s70/base/headlines --out runs/encprobe_s75/headlines

Writes <out>/encoder_probe.json (rows are appended as they finish, so a crash keeps the earlier ones).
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


def _copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return  # resume: keep finished probe experiments
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("final", "work"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-len", type=int, default=64, help="tokens per side (headlines are short)")
    ap.add_argument("--timeout-min", type=float, default=120)
    ap.add_argument("--models", nargs="*", default=None, help="only these encoder ids (default: every text encoder)")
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
    res_path = run / "encoder_probe.json"
    out = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {"rows": []}
    out.update({"from_run": str(args.from_run), "shipped": shipped, "max_len": args.max_len})
    done = {r["model"] for r in out["rows"]}

    def save():
        res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    models = sorted((m for m, i in E.REGISTRY.items() if i["kind"] == "text"), key=lambda m: E.REGISTRY[m]["params_m"])
    for i, model in enumerate(models, 1):
        if model in done or (args.models and model not in args.models):
            continue
        eid = f"enc{i:02d}"
        row = {"exp": eid, "model": model, "params_m": E.REGISTRY[model]["params_m"]}
        if not E.available(model):
            row["status"] = "not_cached"
        else:
            raw = {"family": "pairwise", "mode": "difference", "a": a, "b": b, "name": eid,
                   "base": {"family": "embed_linear", "model": model, "max_len": args.max_len}}
            try:
                adm = admit(raw, spec, run_dir=run, profile=prof)
                r = run_experiment(run, eid, adm.runner, timeout_s=args.timeout_min * 60)
                row.update({"status": r["status"], "minutes": r["minutes"],
                            "cv": (r.get("cv") or {}).get("mean"), "se": (r.get("cv") or {}).get("se"),
                            "error": (r.get("error") or {}).get("message") if r["status"] != "ok" else None})
            except Exception as e:  # a refusal or crash on one encoder must not stop the others
                row.update({"status": "refused", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        out["rows"].append(row)
        save()
        print(json.dumps(row), flush=True)

    ok = [r for r in out["rows"] if r.get("status") == "ok" and r.get("cv") is not None]
    stacks = []
    if ok:
        best = max(ok, key=lambda r: r["cv"])
        plans = [("stk_ship_best", [shipped, best["exp"]], shipped),
                 ("stk_floor_all", ["floor"] + [r["exp"] for r in ok], "floor")]
        for name, members, inc in plans:
            if not inc or not (run / "exps" / inc / "cv.json").exists():
                stacks.append({"exp": name, "status": "skipped", "error": f"incumbent {inc!r} has no cv"})
                continue
            try:
                adm = admit({"family": "stack", "members": members, "incumbent": inc, "name": name}, spec,
                            run_dir=run, profile=prof)
                r = run_experiment(run, name, adm.runner)
                cv = r.get("cv") or {}
                inc_cv = json.loads((run / "exps" / inc / "cv.json").read_text(encoding="utf-8"))
                stacks.append({"exp": name, "members": members, "incumbent": inc, "status": r["status"],
                               "cv": cv.get("mean"), "se": cv.get("se"), "incumbent_cv": inc_cv.get("mean"),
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
