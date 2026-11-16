"""S10 acceptance (modules 2.9 diagnostics, 2.12 stacker).

Works on scratch copies of run directories prepared by `superagent run` (the originals stay untouched):
  diagnostics  the floor experiment of each run, with the learning curve. Pass: the pair run shows a weak
               near-duplicate pair-similarity slice; the tabular run reports accuracy per level of every
               categorical column (the spec names the coupon-type column; checked by the script, never routed on).
  stacker      on the pair run: word-only, char-only and hand-feature (text statistics) pair members, admitted
               through the menu, then a stack of the three gated against the floor, packaged, and the
               standalone predict.py checked byte-identical. Pass: stack CV within 0.5 points of TARGET.

    python scripts/s10_acceptance.py --pair runs/cli_headlines_ctr_clean --tabular runs/cli_in_vehicle_coupon_recommendation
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

TARGET = 0.687
TOL = 0.005


def _copy(src: Path, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("final", "work"))
    for d in (dst / "exps").iterdir():
        if d.name != "floor":
            shutil.rmtree(d)
    return dst


def diagnostics_check(run: Path, want: str) -> dict:
    from superagent.diagnostics import diagnose_experiment, digest
    t0 = time.time()
    d = diagnose_experiment(run, "floor", learning=True)
    out = {"run": run.name, "seconds": round(time.time() - t0, 1), "digest": digest(d)}
    if want == "near_duplicate":
        sim = [t for t in d["slices"] if t["kind"] == "pair similarity"]
        nd = [b for t in sim for b in t["bins"] if b["value"].startswith("near_duplicate")]
        out["near_duplicate"] = nd
        out["pass"] = bool(nd) and all(b["weak"] for b in nd)
    else:
        cat = {t["dimension"]: t for t in d["slices"] if t["kind"] == "categorical value"}
        spec = json.loads((run / "spec.json").read_text(encoding="utf-8"))
        prof = json.loads((run / "profile.json").read_text(encoding="utf-8"))["columns"]
        want_dims = {f"categorical:{c}" for c in spec["feature_cols"] if prof[c]["kind"] == "categorical"}
        out["categorical_columns"] = len(want_dims)
        out["missing_dims"] = sorted(want_dims - set(cat))
        out["coupon_type"] = [(b["value"], b["n"], b["accuracy"], b["weak"]) for b in
                              cat.get("categorical:coupon", {}).get("bins", [])]
        out["pass"] = not out["missing_dims"] and len(out["coupon_type"]) == prof["coupon"]["n_unique"]
    print(out["digest"], flush=True)
    return out


def stack_check(run: Path) -> dict:
    from superagent.executor import run_experiment
    from superagent.menu import admit
    from superagent.package import package
    from superagent.task import TaskSpec

    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    st = json.loads((run / "structure.json").read_text(encoding="utf-8"))
    prof = json.loads((run / "profile.json").read_text(encoding="utf-8"))
    a, b = st["parallel"][0]["a"], st["parallel"][0]["b"]
    members = {
        "word": {"family": "pairwise", "mode": "difference", "a": a, "b": b,
                 "base": {"family": "tfidf_linear", "C": 1.0, "char_ngrams": None}},
        "char": {"family": "pairwise", "mode": "difference", "a": a, "b": b,
                 "base": {"family": "tfidf_linear", "C": 1.0, "word_ngrams": None}},
        "hand": {"family": "pairwise", "mode": "difference", "a": a, "b": b, "text_repr": "stats",
                 "base": {"family": "linear"}},
    }
    rows = []
    for eid, raw in members.items():
        adm = admit({**raw, "name": eid}, spec, run_dir=run, profile=prof)
        res = run_experiment(run, eid, adm.runner, timeout_s=1800)
        rows.append({"exp": eid, "status": res["status"], "runner": adm.runner["family"],
                     "cv": res.get("cv", {}).get("mean"), "minutes": res["minutes"]})
        print(json.dumps(rows[-1]), flush=True)
    floor = json.loads((run / "exps" / "floor" / "cv.json").read_text(encoding="utf-8"))
    adm = admit({"family": "stack", "members": list(members), "incumbent": "floor", "name": "stack_wch"}, spec,
                run_dir=run, profile=prof)
    res = run_experiment(run, "stack_wch", adm.runner)
    cv = res["cv"]
    pk = package(run, "stack_wch")
    out = {"members": rows, "floor_cv": floor["mean"], "stack_cv": cv["mean"], "stack_se": cv["se"],
           "kept": cv["stack"]["kept"], "dropped": cv["stack"]["dropped"], "weights": cv["stack"]["weights"],
           "gate": cv["stack"]["gate"], "keep": cv["keep"], "val_score": cv.get("val_score"),
           "floor_val": floor.get("val_score"), "package": pk, "target": TARGET, "tol": TOL}
    out["pass"] = abs(cv["mean"] - TARGET) <= TOL or cv["mean"] >= TARGET
    print(json.dumps({k: out[k] for k in ("floor_cv", "stack_cv", "kept", "keep", "val_score", "pass")}), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=Path, required=True)
    ap.add_argument("--tabular", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "s10_acceptance")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pair = _copy(args.pair, args.out / "pair")
    tab = _copy(args.tabular, args.out / "tabular")
    summary = {"diagnostics_pair": diagnostics_check(pair, "near_duplicate"),
               "diagnostics_tabular": diagnostics_check(tab, "categorical"),
               "stack_pair": stack_check(pair)}
    summary["pass"] = all(v["pass"] for v in summary.values() if isinstance(v, dict))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("PASS" if summary["pass"] else "FAIL", {k: v["pass"] for k, v in summary.items() if isinstance(v, dict)})
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
