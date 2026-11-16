"""S8 acceptance (module 2.5): each new runner completes five folds on a prepared run directory within the
menu's benchmark estimate.

Uses run directories already prepared by `superagent run` (spec.json, data/train.parquet, folds), admits each
config through the menu with the run's profile (so the estimate is the one the planner would see), then times five-fold CV.
Pass rule: CV wall time <= the menu estimate (which covers five folds plus one refit), with a 30-second floor
for fixed per-run overhead (library import, CUDA context) when the estimate is below half a minute.

    python scripts/s8_acceptance.py --practice runs/practice_fake_job_postings --pair runs/cli_headlines_ctr_clean
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FLOOR_S = 30.0

TABULAR = [
    {"family": "linear", "name": "linear_default"},
    {"family": "linear", "penalty": "l1", "scaling": "quantile", "C": 0.5, "name": "linear_l1_quantile"},
    {"family": "gbdt", "backend": "xgboost", "device": "cpu", "n_estimators": 300, "learning_rate": 0.05,
     "name": "xgb_cpu"},
    {"family": "gbdt", "backend": "xgboost", "device": "gpu", "n_estimators": 300, "learning_rate": 0.05,
     "name": "xgb_gpu"},
    {"family": "gbdt", "backend": "catboost", "device": "cpu", "n_estimators": 300, "learning_rate": 0.05,
     "name": "cat_cpu"},
    {"family": "gbdt", "backend": "catboost", "device": "gpu", "n_estimators": 300, "learning_rate": 0.05,
     "name": "cat_gpu"},
    {"family": "mixed_gbdt", "backend": "xgboost", "device": "gpu", "n_estimators": 300, "learning_rate": 0.05,
     "name": "mixed_xgb_gpu"},
]


def pair_configs(a: str, b: str) -> list[dict]:
    base = {"family": "tfidf_linear", "C": 1.0}
    return [{"family": "pairwise", "mode": "siamese", "a": a, "b": b, "base": base, "name": "pair_siamese"},
            {"family": "pairwise", "mode": "cross", "a": a, "b": b, "base": base, "name": "pair_cross"},
            {"family": "pairwise", "mode": "difference", "a": a, "b": b, "base": base, "class_weight": "balanced",
             "name": "pair_difference_generic"}]


def run_dir_configs(run_dir: Path, configs: list[dict], hw: dict) -> list[dict]:
    import pandas as pd

    from superagent import folds as F
    from superagent.evaluate import cross_validate
    from superagent.menu import admit
    from superagent.metrics import get_metric
    from superagent.task import TaskSpec

    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    train = pd.read_parquet(run_dir / "data" / "train.parquet")
    plan = F.load(run_dir)
    prof = run_dir / "profile.json"
    profile = json.loads(prof.read_text(encoding="utf-8")) if prof.exists() else None
    metric = get_metric(spec.metric)
    out = []
    for raw in configs:
        rec = {"run_dir": run_dir.name, "name": raw["name"], "config": raw}
        try:
            adm = admit(raw, spec, hw=hw, profile=profile)
            rec["runner"], rec["estimate"] = adm.runner, adm.estimate
            t0 = time.time()
            res = cross_validate(adm.runner, spec, train, None, plan, metric)
            sec = time.time() - t0
            est_min = adm.estimate["minutes"]
            limit_s = max(FLOOR_S, 60 * est_min) if est_min is not None else None
            rec.update(seconds=round(sec, 1), folds=len(res["fold_scores"]), metric=spec.metric,
                       cv=round(res["mean"], 5), se=round(res["se"], 5),
                       cv_tuned=round(res["mean_tuned_oof"], 5) if "mean_tuned_oof" in res else None, limit_s=limit_s,
                       within=limit_s is not None and sec <= limit_s and len(res["fold_scores"]) == 5)
        except Exception as e:  # recorded, not hidden
            rec.update(error=f"{type(e).__name__}: {e}"[:500], within=False)
        print(json.dumps({k: rec.get(k) for k in ("name", "folds", "cv", "seconds", "limit_s", "within", "error")}),
              flush=True)
        out.append(rec)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", type=Path, required=True, help="prepared run dir with tabular columns")
    ap.add_argument("--pair", type=Path, help="prepared run dir whose structure.json lists a parallel text pair")
    ap.add_argument("--hardware", type=Path, default=ROOT / "bench" / "hardware.json")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "s8_acceptance" / "summary.json")
    args = ap.parse_args(argv)
    from superagent.menu import load_hardware
    hw = load_hardware(args.hardware)
    results = run_dir_configs(args.practice.resolve(), TABULAR, hw)
    if args.pair:
        st = json.loads((args.pair / "structure.json").read_text(encoding="utf-8"))
        p = (st.get("parallel") or [None])[0]
        if p is None:
            print("no parallel pair in", args.pair)
            return 1
        results += run_dir_configs(args.pair.resolve(), pair_configs(p["a"], p["b"]), hw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "hardware": hw.get("machine") or hw.get("source"),
               "floor_s": FLOOR_S, "all_within": all(r["within"] for r in results), "results": results}
    args.out.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("all_within:", summary["all_within"])
    return 0 if summary["all_within"] else 1


if __name__ == "__main__":
    sys.exit(main())
