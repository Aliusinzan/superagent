"""Command line entry point (module 1.13). One command per action, no prompts.

    superagent run <task_dir> --out <run_dir> [--timeout-min M] [--strategy S] [--budget-min B]
        Stages (each recorded in run/state.json; a re-run resumes after the last finished stage):
        load -> structure -> profile -> seal -> folds -> floor -> search -> select -> package
        search, by strategy (default from config.yaml):
          hybrid+  LLM planner (needs models in config.yaml, their prices in prices.yaml, and the base URL and key
                   environment variables named in config.yaml `llm`); when the LLM is unavailable or fails, the no-LLM default ladder takes over
          ladder   the default ladder only (no LLM calls)
          floor    no search
        select: simplest gate-confirmed candidate within one SE, holdout overfit guard (selection.py).
        The floor is the fallback at every step: a failed search, selection or packaging of the pick ends in
        the floor's submission.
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

STRATEGIES = ("hybrid+", "ladder", "floor")


def load_config() -> dict:
    import yaml

    from .menu import CONFIG_YAML
    return yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8")) or {}


def build_llm(cfg: dict, task_dir: Path, run_dir: Path, attempt: str):
    """(LLMClient, None) or (None, reason). Builds nothing that sends a request; a bad key shows on the first call.

    Task ledger and response cache live in <ledger root>/<task folder name>/ so every attempt, restart and
    repetition of a task shares one ledger (root: env SA_LEDGER_ROOT, else <run_dir>/../ledgers)."""
    import os

    from .ledger import Caps, Ledger, load_prices
    from .llm import API_KEY_ENV, BASE_URL_ENV, LLMClient
    from .menu import ROOT

    llm = cfg.get("llm") or {}
    models = llm.get("models") or {}
    if not models.get("pro") or not models.get("flash"):
        return None, "no pro/flash models in config.yaml"
    prices = load_prices(ROOT / "prices.yaml")
    missing = [m for m in (models["pro"], models["flash"]) if m not in prices]
    if missing:
        return None, f"no price in prices.yaml for {missing}"
    env = [llm.get("base_url_env", BASE_URL_ENV), llm.get("api_key_env", API_KEY_ENV)]
    unset = [e for e in env if not os.environ.get(e)]
    if unset:
        return None, f"environment variables not set: {unset}"
    root = Path(os.environ.get("SA_LEDGER_ROOT") or (run_dir.parent / "ledgers"))
    tdir = root / task_dir.name
    ledger = Ledger(tdir, attempt, prices, Caps.from_config(cfg), run_dir=run_dir)
    return LLMClient.from_config(cfg, ledger, tdir / "cache"), None


def search(run_dir: Path, task_dir: Path, cfg: dict, strategy: str, floor_cfg: dict, *, t_start: float,
           budget_min: float, timeout_s: float, attempt: str) -> dict:
    """The search stage. Never raises for an LLM problem: it falls through to the ladder, then to the floor."""
    from .ladder import ladder_planner
    from .planner import Planner

    out: dict = {"strategy": strategy, "incumbent": FLOOR_EXP, "llm": None, "planner": None, "ladder": None}
    if strategy == "floor":
        return out

    def brief(s: dict) -> dict:
        hs = s.get("hypotheses") or []
        return {"rounds": s["rounds"], "stop_reason": s["stop_reason"], "incumbent": s["incumbent"],
                "llm_error": s.get("llm_error"), "minutes_used": s["minutes_used"],
                "confirmed": sum(h.get("status") == "confirmed" for h in hs),
                "refuted": sum(h.get("status") == "refuted" for h in hs),
                "inconclusive": sum(h.get("status") == "inconclusive" for h in hs)}

    use_ladder = strategy == "ladder"
    if strategy == "hybrid+":
        try:
            client, reason = build_llm(cfg, task_dir, run_dir, attempt)
        except Exception as e:  # noqa: BLE001 - a broken LLM setup must not stop the run
            client, reason = None, f"{type(e).__name__}: {str(e)[:300]}"
        out["llm"] = {"available": client is not None, "reason": reason}
        if client is None:
            _log(f"search: LLM unavailable ({reason}); default ladder instead")
            use_ladder = True
        else:
            try:
                s = Planner(run_dir, client, incumbent=out["incumbent"], t_budget_min=budget_min, t_start=t_start,
                            timeout_s=timeout_s).run()
                out["planner"] = brief(s)
                out["incumbent"] = s["incumbent"]
                if s.get("llm_error"):
                    _log(f"search: LLM failed ({s['llm_error'][:120]}); default ladder continues")
                    use_ladder = True
            except Exception as e:  # noqa: BLE001
                out["planner"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
                _log(f"search: planner failed ({out['planner']['error'][:120]}); default ladder continues")
                use_ladder = True
    if use_ladder:
        try:
            s = ladder_planner(run_dir, floor_cfg, incumbent=out["incumbent"], t_budget_min=budget_min,
                               t_start=t_start, timeout_s=timeout_s).run()
            out["ladder"] = brief(s)
            out["incumbent"] = s["incumbent"]
        except Exception as e:  # noqa: BLE001
            out["ladder"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
    return out


def _package_current(st) -> bool:
    """The finished package stage holds the selected experiment (or the floor after a failed package of it)."""
    packaged = (st.result("package") or {}).get("exp_id")
    final = (st.result("select") or {}).get("final", FLOOR_EXP)
    if packaged == final:
        return True
    return packaged == FLOOR_EXP and any(e.get("event") == "package_fallback" and e.get("exp_id") == final
                                         for e in st.data.get("events", []))


def run(task_dir: Path, run_dir: Path, timeout_min: float = 120, strategy: str | None = None,
        budget_min: float | None = None) -> dict:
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
    cfg = load_config()
    strategy = strategy or st.get("strategy") or cfg.get("strategy", "hybrid+")
    if strategy not in STRATEGIES:
        raise CliError(f"unknown strategy {strategy!r}; one of {STRATEGIES}")
    st.set("strategy", strategy)
    budget_min = float(budget_min if budget_min is not None
                       else st.get("budget_min") or (cfg.get("budget") or {}).get("t_budget_min", 240))
    st.set("budget_min", budget_min)
    if st.get("t_start") is None:  # the time budget runs from the first attempt; a resume continues the clock
        st.set("t_start", time.time())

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

    def s_search():
        return search(run_dir, task_dir, cfg, strategy, route_floor(spec(), structure()),
                      t_start=float(st.get("t_start")), budget_min=budget_min, timeout_s=timeout_min * 60,
                      attempt=f"{run_dir.name}-a{st.get('attempts')}")

    def s_select():
        from .selection import final_selection
        try:
            sel = final_selection(run_dir, FLOOR_EXP)
        except Exception as e:  # noqa: BLE001 - the floor is always packageable
            return {"final": FLOOR_EXP, "pick": None, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        ho = sel.get("holdout") or {}
        return {"final": sel["final"], "pick": sel["pick"], "candidates": [c["name"] for c in sel["candidates"]],
                "fallback": bool(ho.get("fallback")), "reason": sel["pick_final"]["reason"]}

    def s_package():
        final = st.result("select")["final"]
        if final != FLOOR_EXP:
            try:
                return package(run_dir, final)
            except Exception as e:  # noqa: BLE001
                st.event("package_fallback", exp_id=final, error=f"{type(e).__name__}: {str(e)[:500]}")
                _log(f"package of {final} failed ({type(e).__name__}); packaging the floor")
        return package(run_dir, FLOOR_EXP)

    stages = [("load", s_load), ("structure", s_structure), ("profile", s_profile), ("seal", s_seal),
              ("folds", s_folds), ("floor", s_floor), ("search", s_search), ("select", s_select),
              ("package", s_package)]
    for name, fn in stages:
        if name == "package" and st.done(name) and not _package_current(st):
            st.data["stages"].pop(name)  # packaged before the current selection (e.g. an older run folder)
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
    r.add_argument("--strategy", choices=STRATEGIES, default=None,
                   help="search strategy (default: config.yaml; a resumed run keeps its strategy)")
    r.add_argument("--budget-min", type=float, default=None,
                   help="wall-clock budget in minutes (default: config.yaml budget.t_budget_min)")
    v = sub.add_parser("verify", help="pre-submission check of a finished run folder")
    v.add_argument("run_dir", type=Path)
    a = ap.parse_args(argv)

    if a.cmd == "run":
        try:
            res = run(a.task_dir, a.out, a.timeout_min, a.strategy, a.budget_min)
        except Exception as e:  # noqa: BLE001 - one clear line for the user; details are in state.json
            print(f"superagent run failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        fl = res["floor"]
        exp = res["package"]["exp_id"]
        cv = json.loads((Path(a.out) / "exps" / exp / "cv.json").read_text(encoding="utf-8"))
        fam = json.loads((Path(a.out) / "exps" / exp / "result.json").read_text(encoding="utf-8"))["config"]["family"]
        val = "n/a" if cv.get("val_score") is None else f"{cv['val_score']:.4f}"
        print(f"done: {exp} ({fam}) CV {cv['mean']:.4f} +/- {cv['se']:.4f} ({fl['metric']}), val {val}; "
              f"floor CV {fl['cv']:.4f}; predictions: {Path(a.out) / 'final' / 'predictions.csv'}")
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
