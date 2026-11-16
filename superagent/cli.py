"""Command line entry point (module 1.13). One command per action, no prompts.

    superagent run <task_dir> --out <run_dir> [--timeout-min M]
        Stages (each recorded in run/state.json; a re-run resumes after the last finished stage):
        load -> structure -> profile -> seal -> folds -> floor -> package
    superagent verify <run_dir>
        Manifest hashes unchanged, standalone predict.py re-run byte-identical to final/predictions.csv,
        row count and ID order match the sealed test features.

Exit code 0 = success, 1 = a check or stage failed (message on stderr).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FLOOR_EXP = "floor"


class CliError(RuntimeError):
    pass


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- run

def run(task_dir: Path, run_dir: Path, timeout_min: float = 120) -> dict:
    from . import folds as F
    from .evaluate import route_floor
    from .executor import run_experiment
    from .package import package
    from .profile import profile
    from .seal import seal
    from .state import State, atomic_write_json
    from .structure import detect_structure
    from .task import TARGET_COL, TaskSpec, load_task, validate_contract

    task_dir = Path(task_dir).resolve()
    run_dir = Path(run_dir).resolve()
    st = State.load_or_new(run_dir)
    prev = st.get("task_dir")
    if prev is not None and prev != str(task_dir):
        raise CliError(f"{run_dir} belongs to another task ({prev}); use a new --out folder")
    st.set("task_dir", str(task_dir))

    cache: dict = {}

    def lt():  # loaded lazily: a resumed run only reloads when a stage still needs the raw task
        if "lt" not in cache:
            cache["lt"] = load_task(task_dir, work_dir=run_dir / "work")
        return cache["lt"]

    def spec() -> TaskSpec:
        return TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))

    def structure() -> dict:
        return json.loads((run_dir / "structure.json").read_text(encoding="utf-8"))

    def s_load():
        t = lt()
        validate_contract(t.spec, t.train, t.val, t.test)
        (run_dir / "spec.json").write_text(t.spec.to_json(), encoding="utf-8")
        return {"modality": t.spec.modality, "metric": t.spec.metric, "n_classes": t.spec.n_classes,
                "n_rows": t.spec.n_rows, "warnings": t.spec.warnings}

    def s_structure():
        s = detect_structure(lt())
        atomic_write_json(run_dir / "structure.json", s)
        anti = s.get("antisymmetry") or {}
        return {"parallel": [(p["a"], p["b"], p["kind"]) for p in s.get("parallel", [])],
                "antisymmetric": bool(anti.get("antisymmetric")),
                "group_source": (s.get("entities") or {}).get("group_source")}

    def s_profile():
        p = profile(lt(), structure())
        atomic_write_json(run_dir / "profile.json", p)
        return {"leak_suspects": len(p.get("leak_suspects", []))}

    def s_seal():
        return seal(lt(), run_dir)

    def s_folds():
        import pandas as pd
        y = pd.read_parquet(run_dir / "data" / "train.parquet", columns=[TARGET_COL])[TARGET_COL].to_numpy()
        plan = F.make_folds(y, structure())
        problems = F.check_contract(plan)
        if problems:
            raise CliError(f"fold plan breaks the data-split contract: {problems}")
        return F.save(plan, run_dir)

    def s_floor():
        cfg = route_floor(spec(), structure())
        res = run_experiment(run_dir, FLOOR_EXP, cfg, timeout_s=timeout_min * 60)
        if res["status"] != "ok":
            err = (res.get("error") or {}).get("message", "")
            raise CliError(f"floor experiment {res['status']}: {err[:500]}")
        cv = res["cv"]
        return {"exp_id": FLOOR_EXP, "family": cfg["family"], "metric": cv["metric"], "cv": cv["mean"],
                "se": cv["se"], "val": cv.get("val_score"), "minutes": res["minutes"]}

    def s_package():
        return package(run_dir, st.result("floor")["exp_id"])

    stages = [("load", s_load), ("structure", s_structure), ("profile", s_profile), ("seal", s_seal),
              ("folds", s_folds), ("floor", s_floor), ("package", s_package)]
    for name, fn in stages:
        if st.done(name):
            _log(f"{name}: done earlier, skipped")
            continue
        _log(f"{name} ...")
        try:
            res = st.stage(name, fn)
        except BaseException as e:
            st.event("stage_failed", stage=name, error=f"{type(e).__name__}: {str(e)[:500]}")
            raise
        _log(f"{name}: {json.dumps(res, default=str)[:300]}")
    st.event("finished")
    return {name: st.result(name) for name, _ in stages}


# ----------------------------------------------------------------------------- verify

def verify(run_dir: Path) -> list[str]:
    """Return a list of problems (empty = submission files are consistent)."""
    import pandas as pd

    from .seal import check_manifest, load_sealed_test

    run_dir = Path(run_dir).resolve()
    final = run_dir / "final"
    pred_path = final / "predictions.csv"
    sol = final / "solution"
    for p in (run_dir / "manifest.json", run_dir / "sealed" / "test_X.parquet", pred_path, sol / "predict.py"):
        if not p.exists():
            return [f"missing: {p.relative_to(run_dir)}"]
    problems = check_manifest(run_dir)

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = json.loads((sol / "meta.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(pred_path)
    test = load_sealed_test(run_dir)
    if len(pred) != manifest["test_rows"] or len(pred) != len(test):
        problems.append(f"row count: predictions {len(pred)}, manifest {manifest['test_rows']}, sealed {len(test)}")
    id_col = meta.get("id_col")
    want_cols = [id_col or "id", meta["target"]]
    if list(pred.columns) != want_cols:
        problems.append(f"columns {list(pred.columns)} != {want_cols}")
    elif len(pred) == len(test):
        want_ids = test[id_col] if id_col and id_col in test.columns else pd.Series(range(len(test)))
        got = pred[want_cols[0]].astype(str).to_numpy()
        if not (got == want_ids.astype(str).to_numpy()).all():
            problems.append("ID order differs from the sealed test features")
        bad = set(pred[meta["target"]].astype(str)) - {str(c) for c in meta["classes"]}
        if bad:
            problems.append(f"unknown labels in predictions: {sorted(bad)[:5]}")

    with tempfile.TemporaryDirectory(prefix="sa_verify_") as td:
        out = Path(td) / "pred.csv"
        proc = subprocess.run([sys.executable, "-I", str(sol / "predict.py"),
                               str((run_dir / "sealed" / "test_X.parquet")), str(out)],
                              cwd=str(sol), capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0:
            problems.append(f"standalone predict.py failed: {proc.stderr[-1000:]}")
        elif out.read_bytes() != pred_path.read_bytes():
            problems.append("standalone predict.py output differs from final/predictions.csv")
    return problems


# ----------------------------------------------------------------------------- entry point

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="superagent", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the agent on a task folder (resumes if --out already has a run)")
    r.add_argument("task_dir", type=Path)
    r.add_argument("--out", type=Path, required=True, help="run folder")
    r.add_argument("--timeout-min", type=float, default=120, help="per-experiment timeout in minutes")
    v = sub.add_parser("verify", help="pre-submission check of a finished run folder")
    v.add_argument("run_dir", type=Path)
    a = ap.parse_args(argv)

    if a.cmd == "run":
        try:
            res = run(a.task_dir, a.out, a.timeout_min)
        except Exception as e:  # noqa: BLE001 - one clear line for the user; details are in state.json
            print(f"superagent run failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        fl = res["floor"]
        val = "n/a" if fl["val"] is None else f"{fl['val']:.4f}"
        print(f"done: {fl['family']} CV {fl['cv']:.4f} +/- {fl['se']:.4f} ({fl['metric']}), val {val}; "
              f"predictions: {Path(a.out) / 'final' / 'predictions.csv'}")
        return 0

    problems = verify(a.run_dir)
    if problems:
        print("verify FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print(f"verify ok: {a.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
