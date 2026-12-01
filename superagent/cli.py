"""Command line entry point (module 1.13). One command per action, no prompts.

    superagent run <task_dir> --out <run_dir> [--timeout-min M] [--strategy S] [--budget-min B] [--no-diagnostics]
                   [--no-pool-val]
        Stages (each recorded in run/state.json; a re-run resumes after the last finished stage):
        load -> structure -> profile -> seal -> folds -> floor -> search -> select -> package
        search, by strategy (default from config.yaml):
          hybrid+  LLM planner (needs models in config.yaml, their prices in prices.yaml, and the base URL and key
                   environment variables named in config.yaml `llm`); when the LLM is unavailable or fails, the no-LLM default ladder takes over
          ladder   the default ladder only (no LLM calls)
          random   menu configs sampled uniformly (ablation arm 4.1, no LLM calls; random_policy.py)
          portfolio  six fixed pipelines per route screened on a subsample, top three on all rows, then a stack
                   (ablation arm 4.4, no LLM calls; portfolio.py, portfolio.yaml)
          whitelist  flash planner over low-risk configs (no codegen, no fine-tunes above 120M parameters, hard stop
                   at CNY 15), then gated seed averaging and cross-fitted decision rules (mode 4.3; whitelist.py,
                   postprocess.py); without an LLM the ladder runs under the same whitelist
          floor    no search
          naive    ablation arm 0: the Nov 6 floor (modality-only router, library defaults, plain stratified
                   folds that ignore detected structure), no search
        select: simplest gate-confirmed candidate within one SE, holdout overfit guard (selection.py).
        The floor is the fallback at every step: a failed search, selection or packaging of the pick ends in
        the floor's submission.
        --no-diagnostics: the hybrid+ planner sees profile and leaderboard only (mode 4.2; config.yaml
        `planner.diagnostics`; a resumed run keeps its setting).
        --no-pool-val: keep the given val split out of fitting (selection score only). Default: config.yaml
        `pool_val` (true since the TA's 2026-11-19 answer: val rows join the folds, holdout and final refit);
        a resumed run keeps its setting.
        --watchdog: also schedule `superagent watchdog <run_dir>` every 10 minutes (removed when the run finishes).
    superagent verify <run_dir>
        Input manifest hashes unchanged, final/hashes.json (predictions + solution files) unchanged, the packaged
        experiment is the selected one, standalone predict.py re-run byte-identical to final/predictions.csv,
        row count and ID order match the sealed test features, the task ledger sums within the caps with no
        duplicate lines.
    superagent watchdog <run_dir> [--install | --uninstall]
        One check: a dead run (stale heartbeat, process gone) is re-issued, at most three times (watchdog.py).

Exit code 0 = success, 1 = a check or stage failed (message on stderr).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

FLOOR_EXP = "floor"
RESTART_PREFIX = [sys.executable, "-m", "superagent"]  # how the watchdog re-issues `run` (tests override it)


class CliError(RuntimeError):
    pass


def _fatal_errors() -> tuple:
    from .metrics import UnknownMetricError
    return (UnknownMetricError,)


FATAL_ERRORS = _fatal_errors()  # deterministic input errors: stop at minute 0, no restart


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- run

STRATEGIES = ("hybrid+", "ladder", "random", "portfolio", "whitelist", "floor", "naive")
LLM_STRATEGIES = ("hybrid+", "whitelist")


def load_config() -> dict:
    import yaml

    from .menu import CONFIG_YAML
    return yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8")) or {}


def _note_task_folder(tdir: Path, task_dir: Path) -> None:
    """Human-readable record of which task folders used this ledger id (local file; nothing is sent)."""
    import json
    f = Path(tdir) / "task.json"
    try:
        d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except (OSError, json.JSONDecodeError):
        d = {}
    seen = d.get("task_folders", [])
    name = str(Path(task_dir).resolve())
    if name not in seen:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"task_id": Path(tdir).name, "task_folders": seen + [name]}, indent=1),
                     encoding="utf-8")


def build_llm(cfg: dict, task_dir: Path, run_dir: Path, attempt: str):
    """(LLMClient, None) or (None, reason). Builds nothing that sends a request; a bad key shows on the first call.

    Task ledger and response cache live in <ledger root>/<task id>/ so every attempt, restart and repetition of
    a task shares one ledger (root: env SA_LEDGER_ROOT, else <run_dir>/../ledgers). The id is
    ledger.task_identity: env SA_TASK_ID, else a hash of the task files' contents, so a renamed folder keeps its
    ledger and two datasets with the same folder name do not share one."""
    import os

    from .ledger import Caps, Ledger, load_prices, task_identity
    from .llm import API_KEY_ENV, BASE_URL_ENV, LLMClient, api_key, models_from_config, setting
    from .menu import ROOT

    llm = cfg.get("llm") or {}
    try:
        models = models_from_config(cfg)
    except ValueError as exc:
        return None, str(exc)
    if not models.get("pro") or not models.get("flash"):
        return None, "no pro/flash models in config.yaml"
    prices = load_prices(ROOT / "prices.yaml")
    missing = [m for m in (models["pro"], models["flash"]) if m not in prices]
    if missing:
        return None, f"no price in prices.yaml for {missing}"
    base_env, key_env = llm.get("base_url_env", BASE_URL_ENV), llm.get("api_key_env", API_KEY_ENV)
    unset = [base_env] if not setting(base_env) else []
    if api_key(key_env) is None:
        unset.append(f"{key_env} (or key file)")
    if unset:
        return None, f"environment variables not set: {unset}"
    root = Path(os.environ.get("SA_LEDGER_ROOT") or (run_dir.parent / "ledgers"))
    tdir = root / task_identity(task_dir)   # content-derived (or SA_TASK_ID), never the folder name
    _note_task_folder(tdir, task_dir)
    ledger = Ledger(tdir, attempt, prices, Caps.from_config(cfg), run_dir=run_dir)
    return LLMClient.from_config(cfg, ledger, tdir / "cache", redact=(task_dir.name,)), None


def search(run_dir: Path, task_dir: Path, cfg: dict, strategy: str, floor_cfg: dict, *, t_start: float,
           budget_min: float, timeout_s: float, attempt: str, diagnostics: bool = True) -> dict:
    """The search stage. Never raises for an LLM problem: it falls through to the ladder, then to the floor."""
    from .ladder import ladder_planner
    from .planner import DIVERSITY_ROUNDS, MAX_REJECTIONS, MIN_STOP_SHARE, ROUNDS_PER_HOUR, Planner, round_cap
    from .random_policy import random_planner

    out: dict = {"strategy": strategy, "incumbent": FLOOR_EXP, "llm": None, "planner": None, "ladder": None,
                 "heavy": None,
                 "random": None, "portfolio": None, "whitelist": None, "diagnostics": diagnostics}
    if strategy in ("floor", "naive"):  # naive: ablation arm 0, the Nov 6 floor alone
        return out

    def brief(s: dict) -> dict:
        hs = s.get("hypotheses") or []
        return {"rounds": s["rounds"], "stop_reason": s["stop_reason"], "incumbent": s["incumbent"],
                "llm_error": s.get("llm_error"), "llm_transient": s.get("llm_transient"),
                "minutes_used": s["minutes_used"],
                "confirmed": sum(h.get("status") == "confirmed" for h in hs),
                "refuted": sum(h.get("status") == "refuted" for h in hs),
                "inconclusive": sum(h.get("status") == "inconclusive" for h in hs)}

    if strategy == "random":
        try:
            seed = int((cfg.get("seeds") or [42])[0])
            s = random_planner(run_dir, incumbent=out["incumbent"], t_budget_min=budget_min, t_start=t_start,
                               timeout_s=timeout_s, seed=seed).run()
            out["random"] = brief(s)
            out["incumbent"] = s["incumbent"]
        except Exception as e:  # noqa: BLE001 - the floor still ships
            out["random"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        return out

    if strategy == "portfolio":
        from .portfolio import Portfolio
        try:
            seed = int((cfg.get("seeds") or [42])[0])
            s = Portfolio(run_dir, floor_cfg, incumbent=out["incumbent"], t_budget_min=budget_min, t_start=t_start,
                          timeout_s=timeout_s, seed=seed).run()
            out["portfolio"] = {**brief(s), "kept": s.get("kept"), "halving": s.get("halving"),
                                "screens": [{k: x.get(k) for k in ("name", "role", "status", "mean", "se")}
                                            for x in s.get("screens") or []]}
            out["incumbent"] = s["incumbent"]
        except Exception as e:  # noqa: BLE001 - the floor still ships
            out["portfolio"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        return out

    if strategy == "whitelist":
        from . import whitelist as W
        try:
            client, reason = build_llm(cfg, task_dir, run_dir, attempt)
        except Exception as e:  # noqa: BLE001 - a broken LLM setup must not stop the run
            client, reason = None, f"{type(e).__name__}: {str(e)[:300]}"
        out["llm"] = {"available": client is not None, "reason": reason,
                      "ledger": str(client.ledger.path) if client is not None else None}
        if client is None:
            _log(f"search: LLM unavailable ({reason}); default ladder under the whitelist instead")
        try:
            s = W.run(run_dir, client, floor_cfg, incumbent=out["incumbent"], budget_min=budget_min,
                      t_start=t_start, timeout_s=timeout_s, diagnostics=diagnostics, cfg=cfg, reason=reason)
            pl, la = s.get("planner"), s.get("ladder")
            if isinstance(pl, dict) and "error" not in pl:
                out["planner"] = brief(pl)
                if pl.get("llm_error") and not pl.get("llm_transient"):
                    out["llm"]["refused"] = True
            elif pl:
                out["planner"] = pl
            if isinstance(la, dict) and "error" not in la:
                out["ladder"] = brief(la)
            elif la:
                out["ladder"] = la
            out["whitelist"] = {"settings": s["settings"], "postprocess": s.get("postprocess")}
            out["incumbent"] = s["incumbent"]
        except Exception as e:  # noqa: BLE001 - the floor still ships
            out["whitelist"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        return out

    def _n_experiments(rd: Path) -> int:
        """Experiment folders so far (a ladder call that adds none had nothing left to run)."""
        d = Path(rd) / "exps"
        return sum(1 for p in d.iterdir() if p.is_dir()) if d.is_dir() else 0

    def ladder() -> None:
        try:
            pl = ladder_planner(run_dir, floor_cfg, incumbent=out["incumbent"], t_budget_min=budget_min,
                                t_start=t_start, timeout_s=timeout_s)
            pl.incumbent = _better_exp(run_dir, pl.incumbent, out["incumbent"])
            s = pl.run()
            out["ladder"] = brief(s)
            out["incumbent"] = s["incumbent"]
        except Exception as e:  # noqa: BLE001
            out["ladder"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}

    use_ladder = strategy == "ladder"
    client = None
    # hybrid+: the LLM client exists before the heavy stage (s82: the LLM decides the escalation)
    if strategy == "hybrid+":
        try:
            client, reason = build_llm(cfg, task_dir, run_dir, attempt)
        except Exception as e:  # noqa: BLE001 - a broken LLM setup must not stop the run
            client, reason = None, f"{type(e).__name__}: {str(e)[:300]}"
        out["llm"] = {"available": client is not None, "reason": reason,
                      "ledger": str(client.ledger.path) if client is not None else None, "outages": 0}
        if client is None:
            _log(f"search: LLM unavailable ({reason}); default ladder instead")
            use_ladder = True
        else:
            pc = run_dir / "parse_check.json"
            pc_rec = json.loads(pc.read_text(encoding="utf-8")) if pc.exists() else {}
            if pc_rec.get("refused"):  # the key was refused at the load stage: no further LLM call this run
                out["llm"]["refused"] = True
                out["planner"] = {"rounds": 0, "stop_reason": "LLM refused the parse-check call",
                                  "incumbent": out["incumbent"], "llm_error": pc_rec.get("error"),
                                  "llm_transient": False}
                _log("search: LLM refused at the parse check; default ladder instead")
                use_ladder = True
                client = None
    if strategy in ("hybrid+", "ladder"):
        # heavy stage (s79c; evidence-gated s81): a cheap probe of the route's kind first; the large fine-tunes the
        # menu admits on this machine run only when the probe beats the floor on the run's own folds (ladder.
        # escalation_gate), within ladder.HEAVY_SHARE of the budget; no heavy rungs for most routes (stays None)
        try:
            from .ladder import heavy_stage
            hs = heavy_stage(run_dir, floor_cfg, incumbent=out["incumbent"], t_budget_min=budget_min,
                             t_start=t_start, timeout_s=timeout_s, log=_log,
                             llm=client if strategy == "hybrid+" else None)
            if hs is not None:
                out["heavy"] = {"probe": hs["probe"], "gate": hs["gate"], "decision": hs.get("decision"),
                                **(brief(hs["heavy"]) if hs["heavy"] else {"skipped": hs["gate"]["reason"]})}
                out["incumbent"] = _better_exp(run_dir, out["incumbent"], hs["incumbent"])
                _log(f"heavy: {json.dumps(out['heavy'])}")
        except Exception as e:  # noqa: BLE001 - the search still runs
            out["heavy"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
            _log(f"heavy: failed ({out['heavy']['error'][:160]}); search continues")

        if client is not None:
            # An outage (every retry failed with a retryable error) is not the end of the LLM: the ladder runs
            # meanwhile and the planner is asked again after `llm.outage_retry_min`, while time remains.
            # A refusal (revoked key, 401/403) ends the LLM for this run.
            from .analyst import open_hypotheses
            from .planner import TIME_FRACTION
            retry_s = 60.0 * float((cfg.get("llm") or {}).get("outage_retry_min", 5))
            # s80: idle limit once the ladder has nothing left to run: max(cap, share of the budget)
            idle_cap_s = 60.0 * max(float((cfg.get("llm") or {}).get("max_idle_outage_min", 30)),
                                    float((cfg.get("llm") or {}).get("max_idle_outage_share", 0.1)) * budget_min)
            t_idle = None
            while True:
                try:
                    from .ladder import ladder_fallback
                    try:  # empty rounds run the next unrun ladder rung instead of ending the search
                        fb = ladder_fallback(run_dir, floor_cfg)
                    except Exception as e:  # noqa: BLE001 - the planner runs without a fallback
                        fb = None
                        _log(f"search: no ladder fallback ({type(e).__name__}: {str(e)[:120]})")
                    pl = Planner(run_dir, client, incumbent=out["incumbent"], t_budget_min=budget_min,
                                 t_start=t_start, timeout_s=timeout_s, diagnostics=diagnostics, fallback=fb,
                                 max_rejections=int((cfg.get("planner") or {}).get("max_rejections", MAX_REJECTIONS)),
                                 min_stop_share=float((cfg.get("planner") or {}).get("min_stop_share", MIN_STOP_SHARE)),
                                 diversity_rounds=int((cfg.get("planner") or {}).get("diversity_rounds", DIVERSITY_ROUNDS)),
                                 min_detectable=bool((cfg.get("planner") or {}).get("min_detectable", False)),
                                 max_rounds=round_cap(budget_min, float((cfg.get("planner") or {}).get(
                                     "rounds_per_hour", ROUNDS_PER_HOUR))))
                    pl.incumbent = _better_exp(run_dir, pl.incumbent, out["incumbent"])
                    outage, schema_now = None, False
                    if "schema" not in out and (cfg.get("planner") or {}).get("schema", True):
                        # once per run (schema/schema.json): feature ops from names, README and values (2.8)
                        from .schema import run_schema
                        try:
                            sc = run_schema(pl)
                            if sc.get("transient") and not sc.get("rounds"):
                                # an outage: no record written; the ladder runs meanwhile, the stage is retried
                                outage = {"llm_error": f"schema: {sc.get('error')}", "llm_transient": True}
                                raise _Outage
                            out["schema"] = {"rounds": len(sc.get("rounds") or []), "skipped": sc.get("skipped"),
                                             "fallback": (sc.get("fallback") or {}).get("reason"),
                                             "error": sc.get("error"), "refused": bool(sc.get("refused")),
                                             "incumbent": sc.get("incumbent", pl.incumbent)}
                        except _Outage:
                            pass
                        except Exception as e:  # noqa: BLE001 - the planner starts without the schema stage
                            out["schema"] = {"rounds": 0, "error": f"{type(e).__name__}: {str(e)[:300]}",
                                             "refused": False, "incumbent": pl.incumbent}
                        schema_now = outage is None
                    if schema_now:
                        out["incumbent"] = pl.incumbent
                        _log(f"search: schema stage {out['schema']['rounds']} round(s), incumbent {pl.incumbent}"
                             + (f" ({out['schema'].get('skipped') or out['schema']['error'] or ''})"[:140]
                                if out["schema"].get("skipped") or out["schema"]["error"] else ""))
                        if out["schema"]["refused"]:  # same as a planner refusal: no further LLM call, ladder
                            out["planner"] = {"rounds": 0, "stop_reason": "LLM refused the schema call",
                                              "incumbent": out["incumbent"], "llm_error": out["schema"]["error"],
                                              "llm_transient": False}
                            out["llm"]["refused"] = True
                            _log("search: LLM refused; default ladder continues")
                            use_ladder = True
                            break
                    if outage is None and "backends" not in out \
                            and (cfg.get("planner") or {}).get("backend_stage", True):
                        # s84: tables: the incumbent's features on the other GBDT backends + a stack (no LLM)
                        from .ladder import backend_stage
                        try:
                            bs = backend_stage(run_dir, incumbent=pl.incumbent, t_budget_min=budget_min,
                                               t_start=t_start, timeout_s=timeout_s, log=_log)
                        except Exception as e:  # noqa: BLE001 - the planner starts without it
                            bs = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                        out["backends"] = bs
                        if bs and bs.get("incumbent"):
                            pl.incumbent = _better_exp(run_dir, pl.incumbent, bs["incumbent"])
                            out["incumbent"] = pl.incumbent
                            _log(f"backends: {json.dumps({k: bs.get(k) for k in ('base', 'incumbent', 'rounds', 'stop_reason')})}")
                    if outage is None:
                        if "analyst" not in out:  # once per run (planner/analyst.json); a resume reads the record
                            try:
                                an = open_hypotheses(pl)
                                out["analyst"] = {"queued": len(an.get("queued", [])), "error": an.get("error"),
                                                  "refused": bool(an.get("refused"))}
                            except Exception as e:  # noqa: BLE001 - the planner starts without opening hypotheses
                                out["analyst"] = {"queued": 0, "error": f"{type(e).__name__}: {str(e)[:300]}",
                                                  "refused": False}
                            _log(f"search: analyst queued {out['analyst']['queued']} opening hypotheses"
                                 + (f" ({out['analyst']['error'][:120]})" if out["analyst"]["error"] else ""))
                            if out["analyst"]["refused"]:  # same as a planner refusal: no planner call, ladder
                                out["planner"] = {"rounds": 0, "stop_reason": "LLM refused the analyst call",
                                                  "incumbent": out["incumbent"], "llm_error": out["analyst"]["error"],
                                                  "llm_transient": False}
                                out["llm"]["refused"] = True
                                _log("search: LLM refused; default ladder continues")
                                use_ladder = True
                                break
                    if outage is None and "rubric" not in out and (cfg.get("rubric") or {}).get("enabled", False):
                        # 4.5, once per run (rubric/rubric.json): label-free LLM rubric scores of the text rows
                        from .rubric import run_rubric
                        try:
                            rb = run_rubric(pl, share=float((cfg.get("rubric") or {}).get("time_share", 0.25)),
                                            cost_share=float((cfg.get("rubric") or {}).get("cost_share", 0.4)))
                            if rb.get("transient") and not (run_dir / "rubric" / "rubric.json").exists():
                                outage = {"llm_error": f"rubric: {rb.get('error')}", "llm_transient": True}
                            else:
                                out["rubric"] = {"skipped": rb.get("skipped"), "stop": rb.get("stop"),
                                                 "error": rb.get("error"), "refused": bool(rb.get("refused")),
                                                 "hypothesis": rb.get("hypothesis"), "incumbent": pl.incumbent}
                        except Exception as e:  # noqa: BLE001 - the planner starts without rubric features
                            out["rubric"] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "refused": False,
                                             "incumbent": pl.incumbent}
                        if "rubric" in out:
                            out["incumbent"] = pl.incumbent
                            r = out["rubric"]
                            _log(f"search: rubric stage {(r.get('hypothesis') or {}).get('status') or 'no test'}"
                                 f", incumbent {pl.incumbent}"
                                 + (f" ({(r.get('skipped') or r.get('stop') or r.get('error') or '')[:120]})"
                                    if r.get("skipped") or r.get("stop") or r.get("error") else ""))
                            if r["refused"]:
                                out["planner"] = {"rounds": 0, "stop_reason": "LLM refused the rubric call",
                                                  "incumbent": out["incumbent"], "llm_error": r["error"],
                                                  "llm_transient": False}
                                out["llm"]["refused"] = True
                                _log("search: LLM refused; default ladder continues")
                                use_ladder = True
                                break
                    if outage is not None:
                        s = outage
                    else:
                        s = pl.run()
                        out["planner"] = brief(s)
                        out["incumbent"] = s["incumbent"]
                except Exception as e:  # noqa: BLE001
                    out["planner"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
                    _log(f"search: planner failed ({out['planner']['error'][:120]}); default ladder continues")
                    use_ladder = True
                    break
                if not s.get("llm_error"):
                    break
                if not s.get("llm_transient"):
                    out["llm"]["refused"] = True
                    _log(f"search: LLM failed ({s['llm_error'][:120]}); default ladder continues")
                    use_ladder = True
                    break
                out["llm"]["outages"] += 1
                t_fail = time.time()
                _log(f"search: LLM outage {out['llm']['outages']} ({s['llm_error'][:120]}); "
                     f"default ladder runs meanwhile, LLM retried in {retry_s / 60:g} min")
                n_before = _n_experiments(run_dir)
                ladder()
                if _n_experiments(run_dir) > n_before:
                    t_idle = None          # the ladder still had work: the wait was not idle
                elif t_idle is None:
                    t_idle = t_fail        # nothing left to run: idle from this outage on
                wait = max(0.0, retry_s - (time.time() - t_fail))
                left = TIME_FRACTION * budget_min * 60 - (time.time() - t_start)
                if left <= wait + 60:
                    _log("search: no time left to retry the LLM after the outage; ladder result stands")
                    break
                if t_idle is not None and (time.time() - t_idle) + wait > idle_cap_s:
                    # s80: the ladder is exhausted and the LLM stays down: waiting on would only burn the budget
                    idle_min = (time.time() - t_idle) / 60
                    out["llm"]["gave_up"] = (f"LLM unreachable for {idle_min:.0f} min with the ladder exhausted "
                                             f"(cap {idle_cap_s / 60:g} min); ladder result stands")
                    _log(f"search: {out['llm']['gave_up']}")
                    break
                time.sleep(wait)
                _log("search: retrying the LLM after the outage")
    if use_ladder:
        ladder()
    return out


class _Outage(Exception):
    """Internal: the schema call hit an LLM outage (handled like a planner outage in search)."""


LEAK_MI = 0.95  # normalized mutual information above which a column is taken to determine the label


def drop_leaks(run_dir: Path, prof: dict) -> list[str]:
    """Fault case 6: a column that (nearly) determines the label on the training rows is a leak suspect, most often
    an ID or key assigned with the label. Its relation is not expected to hold on new rows, so it is taken out of the
    model inputs before the floor (spec.json feature_cols; the data files keep it). The planner still sees it in
    the profile's `leak_suspects` and may argue for it. Never drops the last input."""
    from .task import TaskSpec
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    sus = [s for s in prof.get("leak_suspects", []) if s.get("strength", s.get("normalized_mi", 0)) >= LEAK_MI
           and s["column"] in spec.feature_cols]
    drop = [s["column"] for s in sus]
    if not drop or len(drop) >= len(spec.feature_cols):
        return []
    spec.feature_cols = [c for c in spec.feature_cols if c not in drop]
    spec.sources["dropped_leak_columns"] = drop
    spec.warnings.append(f"leak suspects dropped from the inputs: {drop}")
    (run_dir / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    for s in sus:
        _log(f"profile: leak suspect {s['column']!r} (label strength {s['strength']}, "
             f"id-like {s['id_like']}) dropped from the inputs")
    return drop


def _disk_full(e: BaseException) -> bool:
    """True when e (or an exception it wraps) is 'No space left on device'."""
    import errno
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, OSError) and e.errno == errno.ENOSPC:
            return True
        e = e.__cause__ or e.__context__
    return False


def prune_models(run_dir: Path, floor_exp: str = "floor") -> int:
    """Delete exps/<id>/model.pkl of every experiment final selection cannot pick: not a candidate
    (selection.candidates: floor + confirmed hypotheses) and not a member, at any depth, of a candidate stack.
    Scores, OOF and configs stay. Returns the bytes freed."""
    from .selection import candidates
    run_dir = Path(run_dir)
    keep, todo = set(), [c["name"] for c in candidates(run_dir, floor_exp)] + [floor_exp]
    while todo:
        e = todo.pop()
        if e in keep:
            continue
        keep.add(e)
        try:
            cfg = json.loads((run_dir / "exps" / e / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if cfg.get("family") == "stack":
            todo.extend(cfg.get("members") or [])
    freed = 0
    for p in (run_dir / "exps").glob("*/model.pkl"):
        if p.parent.name not in keep:
            try:
                n = p.stat().st_size
                p.unlink()
                freed += n
            except OSError:
                pass
    return freed


def _better_exp(run_dir: Path, a: str, b: str) -> str:
    """The better of two finished experiments by CV mean (a on a tie or when either score is missing). Keeps the
    planner's and the ladder's incumbents consistent when the search switches between them."""
    if a == b:
        return a
    try:
        from .metrics import get_metric
        cv = {e: json.loads((Path(run_dir) / "exps" / e / "cv.json").read_text(encoding="utf-8")) for e in (a, b)}
        m = get_metric(cv[a]["metric"])
        return b if m.better(float(cv[b]["mean"]), float(cv[a]["mean"])) else a
    except Exception:  # noqa: BLE001
        return a


def llm_summary(run_dir: Path, task_dir: Path, cfg: dict, attempt: str) -> dict:
    """The LLM summary section of final/run_report.md (report.py), after packaging. Never raises."""
    from .report import write_summary
    try:
        client, reason = build_llm(cfg, task_dir, run_dir, attempt)
        if client is None:
            return {"included": False, "error": f"LLM unavailable: {reason}"}
        out = write_summary(run_dir, client)
    except Exception as e:  # noqa: BLE001 - the package is already complete
        out = {"included": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    _log(f"report: LLM summary {'included' if out.get('included') else 'left out'}"
         + (f" ({str(out['error'])[:120]})" if out.get("error") else ""))
    return out


def _rubric_test(run_dir: Path, task_dir: Path, cfg: dict, final: str, attempt: str, st) -> str:
    """Package stage, 4.5: score the test rows with the frozen rubric when the selected model reads rubric
    scores (else release the test hold). Returns the experiment to package: the floor when scoring fails."""
    from .rubric import prepare_test
    try:
        client, reason = build_llm(cfg, task_dir, run_dir, attempt)
    except Exception as e:  # noqa: BLE001
        client, reason = None, f"{type(e).__name__}: {str(e)[:300]}"
    try:
        out = prepare_test(run_dir, final, client)
    except Exception as e:  # noqa: BLE001 - the floor needs no rubric scores
        st.event("package_fallback", exp_id=final, error=f"rubric test scoring: {type(e).__name__}: {str(e)[:400]}")
        _log(f"package: rubric test scoring failed ({type(e).__name__}: {str(e)[:120]}); packaging the floor")
        if client is not None:
            from .rubric import RECORD, SUBDIR
            hold = (json.loads((run_dir / SUBDIR / RECORD).read_text(encoding="utf-8")).get("hold") or {})
            if hold.get("call_id"):
                client.ledger.release(hold["call_id"])
        return FLOOR_EXP
    if out.get("uses_rubric"):
        _log(f"package: rubric scores for {out.get('scored', '?')} test items"
             + (" (reused)" if out.get("reused") else "") + (f"; LLM {reason}" if client is None else ""))
    return final


def _package_current(st) -> bool:
    """The finished package stage holds the selected experiment (or the floor after a failed package of it)."""
    packaged = (st.result("package") or {}).get("exp_id")
    final = (st.result("select") or {}).get("final", FLOOR_EXP)
    if packaged == final:
        return True
    return packaged == FLOOR_EXP and any(e.get("event") == "package_fallback" and e.get("exp_id") == final
                                         for e in st.data.get("events", []))


def run(task_dir: Path, run_dir: Path, timeout_min: float = 120, strategy: str | None = None,
        budget_min: float | None = None, diagnostics: bool | None = None, pool_val: bool | None = None) -> dict:
    """Run (or resume) every stage. Holds the run folder: a second live process is refused, and a heartbeat
    thread keeps <run_dir>/heartbeat.json fresh for the watchdog."""
    from .watchdog import Heartbeat, run_lock

    task_dir = Path(task_dir).resolve()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    run_lock(run_dir)
    hb = Heartbeat(run_dir).start()
    try:
        out = _run(task_dir, run_dir, timeout_min, strategy, budget_min, diagnostics, pool_val)
    except FATAL_ERRORS as e:
        # the same input fails the same way again: the watchdog must not restart it (heartbeat status "fatal")
        from .state import State
        State.load_or_new(run_dir).event("fatal", error=f"{type(e).__name__}: {str(e)[:500]}")
        hb.stop("fatal")
        raise
    except BaseException:
        hb.stop("failed")
        raise
    hb.stop("finished")
    return out


def _run(task_dir: Path, run_dir: Path, timeout_min: float, strategy: str | None, budget_min: float | None,
         diagnostics: bool | None = None, pool_val: bool | None = None) -> dict:
    from . import folds as F
    from .evaluate import route_floor
    from .executor import run_experiment
    from .package import package
    from .profile import profile
    from .seal import seal
    from .state import State, atomic_write_json
    from .structure import detect_structure
    from .task import TARGET_COL, TaskSpec, validate_contract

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
    if diagnostics is None:  # mode 4.2: flag, else the run's earlier setting, else config.yaml
        diagnostics = st.get("diagnostics")
    if diagnostics is None:
        diagnostics = bool((cfg.get("planner") or {}).get("diagnostics", True))
    st.set("diagnostics", bool(diagnostics))
    if pool_val is None:  # P1: flag, else the run's earlier setting, else config.yaml
        pool_val = st.get("pool_val")
    if pool_val is None:
        pool_val = bool(cfg.get("pool_val", False))
    st.set("pool_val", bool(pool_val))
    if st.get("t_start") is None:  # the time budget runs from the first attempt; a resume continues the clock
        st.set("t_start", time.time())

    cache: dict = {}

    def lt():  # loaded lazily: a resumed run only reloads when a stage still needs the raw task
        if "lt" not in cache:
            from .loadgen import load_or_synthesize
            factory = None  # loader synthesis (3.3): LLM runs only, when the built-in reader fails or guesses
            if strategy in LLM_STRATEGIES and (cfg.get("loader") or {}).get("synthesis", True):
                def factory():
                    return build_llm(cfg, task_dir, run_dir, f"{run_dir.name}-a{st.get('attempts')}")
            t = load_or_synthesize(task_dir, run_dir, factory, log=_log)
            if strategy in LLM_STRATEGIES and (cfg.get("loader") or {}).get("parse_check", True):
                from .parsecheck import check  # 2.3: the LLM reads the README; the rule parse wins on disagreement
                t = check(t, run_dir, lambda: build_llm(cfg, task_dir, run_dir,
                                                        f"{run_dir.name}-a{st.get('attempts')}"), log=_log)
            cache["lt"] = t
        return cache["lt"]

    def spec() -> TaskSpec:
        return TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))

    def structure() -> dict:
        return json.loads((run_dir / "structure.json").read_text(encoding="utf-8"))

    def s_load():
        t = lt()
        validate_contract(t.spec, t.train, t.val, t.test)
        (run_dir / "spec.json").write_text(t.spec.to_json(), encoding="utf-8")
        for w in t.spec.warnings:  # one line each: the stage summary line is cut short
            _log(f"load: {w}")
        return {"modality": t.spec.modality, "metric": t.spec.metric, "n_classes": t.spec.n_classes,
                "n_rows": t.spec.n_rows, "warnings": t.spec.warnings}

    def s_weights():  # s78j: the run caches the pretrained weights its route needs (no human setup step)
        from .menu import load_switches
        from .weights import ensure, needed
        rec = ensure(needed(spec(), load_switches()), cfg, budget_min, log=_log)
        atomic_write_json(run_dir / "weights.json", rec)
        out = {"needed": len(rec["needed"]), "missing_before": rec["missing_before"]}
        if rec.get("fetched"):
            out.update(minutes=rec.get("minutes"), missing_after=rec.get("missing_after"))
        return out

    def s_structure():
        s = detect_structure(lt())
        if pool_val and lt().val is not None:  # P1: group ids for every pooled row (train then val)
            from .structure import pooled_entity_groups
            s["entities"].update(pooled_entity_groups(lt(), s))
            s["pooled_val_rows"] = len(lt().val)
        atomic_write_json(run_dir / "structure.json", s)
        anti = s.get("antisymmetry") or {}
        return {"parallel": [(p["a"], p["b"], p["kind"]) for p in s.get("parallel", [])],
                "antisymmetric": bool(anti.get("antisymmetric")),
                "group_source": (s.get("entities") or {}).get("group_source")}

    def s_profile():
        p = profile(lt(), structure())
        atomic_write_json(run_dir / "profile.json", p)
        out = {"leak_suspects": len(p.get("leak_suspects", []))}
        if p.get("profiled_rows"):
            pr = p["profiled_rows"]
            out["profiled_rows"] = pr["sampled"]
            _log(f"profile: column statistics from a seeded sample of {pr['sampled']:,} of {pr['of']:,} training rows "
                 "(row counts, class balance and duplicate rows use every row)")
        if p.get("text_truncation"):
            tt = p["text_truncation"]
            out["text_max_len"] = tt["max_len"]
            _log(f"profile: text encoder input {tt['max_len']} tokens (p95 row ~{tt['tokens_p95']} subword tokens; "
                 f"per column {tt['max_len_per_column']}); longer rows keep their head")
        dropped = drop_leaks(run_dir, p)
        if dropped:
            out["dropped_leak_columns"] = dropped
        return out

    def s_seal():
        res = seal(lt(), run_dir, pool_val=bool(pool_val))
        # later stages read run_dir/data and sealed/; free the raw frames before the workers start (fault case 2:
        # ~3 GB at 2M x 200 held through floor and search). lt() reloads lazily if anything still asks.
        cache.pop("lt", None)
        import gc
        gc.collect()
        return res

    def s_folds():
        import pandas as pd
        y = pd.read_parquet(run_dir / "data" / "train.parquet", columns=[TARGET_COL])[TARGET_COL].to_numpy()
        # arm 0 (naive): plain stratified folds, structure ignored (no grouping by detected entities)
        pooled = bool(json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")).get("pooled_val_rows"))
        plan = F.make_folds(y, {} if strategy == "naive" else structure(), pool_val=pooled)
        problems = F.check_contract(plan)
        if problems:
            raise CliError(f"fold plan breaks the data-split contract: {problems}")
        return F.save(plan, run_dir)

    def s_floor():
        from .evaluate import route_floor_naive
        from .executor import family_param
        cfg = route_floor_naive(spec()) if strategy == "naive" else route_floor(spec(), structure())
        res = run_experiment(run_dir, FLOOR_EXP, cfg, timeout_s=timeout_min * 60)
        if res["status"] == "failed:oom" and family_param(cfg["family"], "device") is not None:
            # the floor is the run's safety net: out of GPU memory even at half batch -> once more on the CPU
            _log("floor: out of GPU memory at half batch too; floor re-run on the CPU")
            st.event("floor_cpu_fallback", status=res["status"])
            res = run_experiment(run_dir, FLOOR_EXP, {**res["config"], "device": "cpu"}, timeout_s=timeout_min * 60)
        if res["status"] != "ok":
            err = (res.get("error") or {}).get("message", "")
            raise CliError(f"floor experiment {res['status']}: {err[:500]}")
        cv = res["cv"]
        return {"exp_id": FLOOR_EXP, "family": cfg["family"], "metric": cv["metric"], "cv": cv["mean"],
                "se": cv["se"], "val": cv.get("val_score"), "minutes": res["minutes"],
                **({"decision": cv["decision"]} if cv.get("decision") else {})}

    def s_search():
        try:
            return search(run_dir, task_dir, cfg, strategy, route_floor(spec(), structure()),
                          t_start=float(st.get("t_start")), budget_min=budget_min, timeout_s=timeout_min * 60,
                          attempt=f"{run_dir.name}-a{st.get('attempts')}", diagnostics=bool(diagnostics))
        except OSError as e:
            if not _disk_full(e):
                raise
            # s81: a full disk ended the run with nothing shipped. The finished experiments still stand: free the
            # model files no candidate needs, then select and package from what the search reached.
            freed = prune_models(run_dir, FLOOR_EXP)
            st.event("search_disk_full", error=str(e)[:300], freed_gb=round(freed / 1e9, 2))
            _log(f"search: disk full ({e}); search stopped, freed {freed / 1e9:.1f} GB of non-candidate "
                 "models; selecting from the finished experiments")
            return {"error": f"{type(e).__name__}: {str(e)[:500]}", "disk_full": True,
                    "freed_gb": round(freed / 1e9, 2)}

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
        res = None
        if (run_dir / "rubric" / "rubric.json").exists():  # 4.5: after the lock, score test rows or release the hold
            final = _rubric_test(run_dir, task_dir, cfg, final, f"{run_dir.name}-a{st.get('attempts')}", st)
        if final != FLOOR_EXP:
            try:
                res = package(run_dir, final)
            except Exception as e:  # noqa: BLE001
                # s84: keep the END of the message - a failed standalone predict.py ends with the real exception
                # (s83 headlines kept the first 500 chars, mid-traceback, and lost it)
                msg = str(e)
                st.event("package_fallback", exp_id=final, error=f"{type(e).__name__}: {msg if len(msg) <= 3000 else '...' + msg[-3000:]}")
                last = msg.strip().splitlines()[-1] if msg.strip() else ""
                _log(f"package of {final} failed ({type(e).__name__}: {last[:200]}); packaging the floor")
        if res is None:
            res = package(run_dir, FLOOR_EXP)
        llm_info = (st.result("search") or {}).get("llm") or {}
        if strategy == "hybrid+" and llm_info.get("available") and not llm_info.get("refused"):
            res = dict(res, report=llm_summary(run_dir, task_dir, cfg, f"{run_dir.name}-a{st.get('attempts')}"))
        return res

    stages = [("load", s_load), ("weights", s_weights), ("structure", s_structure), ("profile", s_profile),
              ("seal", s_seal),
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
    return verify_report(run_dir)[0]


def verify_report(run_dir: Path) -> tuple[list[str], dict]:
    """(problems, info). Module 3.7: every check runs; one problem never hides another."""
    import pandas as pd

    from .package import check_hashes
    from .predict_core import output_columns
    from .seal import check_manifest, load_sealed_test

    run_dir = Path(run_dir).resolve()
    final = run_dir / "final"
    pred_path = final / "predictions.csv"
    sol = final / "solution"
    info: dict = {}
    for p in (run_dir / "manifest.json", run_dir / "sealed" / "test_X.parquet", pred_path, sol / "predict.py",
              sol / "meta.json"):
        if not p.exists():
            return [f"missing: {p.relative_to(run_dir)}"], info
    problems = check_manifest(run_dir)
    problems += check_hashes(run_dir)

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = json.loads((sol / "meta.json").read_text(encoding="utf-8"))
    info["exp_id"] = meta.get("exp_id")
    problems += _check_selection(run_dir, meta.get("exp_id"))
    try:
        pred = pd.read_csv(pred_path)
    except Exception as e:  # noqa: BLE001 - an unreadable file is a finding, not a crash
        pred = None
        problems.append(f"final/predictions.csv unreadable: {type(e).__name__}: {str(e)[:200]}")
    test = load_sealed_test(run_dir)
    if pred is not None:
        if len(pred) != manifest["test_rows"] or len(pred) != len(test):
            problems.append(f"row count: predictions {len(pred)}, manifest {manifest['test_rows']}, "
                            f"sealed {len(test)}")
        id_col = meta.get("id_col")
        want_cols = output_columns(meta)
        if list(pred.columns) != want_cols:
            problems.append(f"columns {list(pred.columns)} != {want_cols}")
        elif len(pred) == len(test):
            want_ids = test[id_col] if id_col and id_col in test.columns else pd.Series(range(len(test)))
            got = pred[want_cols[0]].astype(str).to_numpy()
            if not (got == want_ids.astype(str).to_numpy()).all():
                problems.append("ID order differs from the sealed test features")
            ml = meta.get("multilabel") or {}
            if ml.get("format") == "indicator":
                bad = {str(v) for c in want_cols[1:] for v in pd.unique(pred[c])} - {"0", "1"}
            elif ml.get("format") == "list":
                known = set(ml["labels"])
                bad = {str(c) for c in pred[meta["target"]] if not set(json.loads(c)) <= known}
            else:
                bad = set(pred[meta["target"]].astype(str)) - {str(c) for c in meta["classes"]}
            if bad:
                problems.append(f"unknown labels in predictions: {sorted(bad)[:5]}")

    with tempfile.TemporaryDirectory(prefix="sa_verify_") as td:
        # s84: the packager's own check (GPU, GPU retry, CPU with the agreement floor) so verify accepts exactly
        # what package accepted
        from .package import PackageError, _standalone_check
        try:
            _standalone_check(sol, run_dir / "sealed" / "test_X.parquet", pred_path, Path(td) / "pred.csv", 7200)
        except PackageError as e:
            problems.append(str(e)[-1500:])

    lp, li = _check_ledger(run_dir)
    problems += lp
    info["ledger"] = li
    return problems, info


def _check_selection(run_dir: Path, exp_id: str | None) -> list[str]:
    """The packaged experiment is the one the selection stage designated (or the floor after a failed package)."""
    sp = run_dir / "state.json"
    if not sp.exists():
        return []  # a folder packaged by hand (no stages) has nothing to compare against
    st = json.loads(sp.read_text(encoding="utf-8"))
    stages = st.get("stages") or {}
    if "select" not in stages:
        return []  # a run folder from before the select stage existed
    sel = stages["select"].get("result")
    if stages["select"].get("status") != "done" or not sel:
        return ["select stage did not finish"]
    final = sel.get("final", FLOOR_EXP)
    if exp_id == final:
        return []
    if exp_id == FLOOR_EXP and any(e.get("event") == "package_fallback" and e.get("exp_id") == final
                                   for e in st.get("events", [])):
        return []
    return [f"packaged experiment {exp_id!r} is not the selected one ({final!r})"]


def _check_ledger(run_dir: Path) -> tuple[list[str], dict]:
    """Sum the task ledger, check both caps, and look for duplicate or double-billed lines."""
    from collections import Counter, defaultdict
    from decimal import Decimal

    from .ledger import Caps, dec, fmt, ledger_total, platform_totals
    from .state import read_jsonl

    problems: list[str] = []
    sp = run_dir / "state.json"
    st = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    llm = (((st.get("stages") or {}).get("search") or {}).get("result") or {}).get("llm") or {}
    exps = read_jsonl(run_dir / "experiments.jsonl")
    dup_exp = [k for k, n in Counter(r.get("exp_id") for r in exps).items() if n > 1]
    if dup_exp:
        problems.append(f"experiments.jsonl has duplicate lines for {sorted(map(str, dup_exp))[:5]}")
    path = llm.get("ledger")
    if not path:
        return problems, {"used": False, "reason": llm.get("reason") or "no LLM in this run"}
    path = Path(path)
    if not path.exists():
        return problems + [f"ledger file missing: {path}"], {"used": True, "path": str(path)}
    raw = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = read_jsonl(path)
    seen = Counter((r.get("call_id"), r.get("status")) for r in rows)
    dups = [k for k, n in seen.items() if n > 1]
    if dups:
        problems.append(f"ledger has {len(dups)} duplicated lines, e.g. call {dups[0][0]} ({dups[0][1]})")
    billed = Counter(r.get("cache_key") for r in rows if r.get("status") == "ok" and r.get("cache_key"))
    twice = [k for k, n in billed.items() if n > 1]
    if twice:
        problems.append(f"ledger billed the same request {billed[twice[0]]} times (cache key {twice[0][:12]}...)")
    settled = {r.get("call_id") for r in rows if r.get("status") != "pending"}
    per_attempt: dict[str, Decimal] = defaultdict(Decimal)
    orphans = 0
    for r in rows:
        if r.get("status") == "pending":
            if r.get("call_id") in settled:
                continue
            orphans += 1
            c = dec(r.get("reserved_cny", "0"))
        else:
            c = dec(r.get("cost_cny", "0"))
        per_attempt[str(r.get("attempt"))] += c
    total = ledger_total(path)
    if sum(per_attempt.values(), Decimal(0)) != total:
        problems.append("ledger sum disagrees with ledger_total()")
    caps = Caps.from_config(load_config())
    if total > caps.task:
        problems.append(f"ledger total CNY {fmt(total)} exceeds the task cap {caps.task}")
    over = {a: fmt(v) for a, v in per_attempt.items() if v > caps.attempt}
    if over:
        problems.append(f"attempts over the CNY {caps.attempt} attempt cap: {over}")
    status = Counter(r.get("status") for r in rows)
    plat = platform_totals(path)
    return problems, {"used": True, "path": str(path), "total_cny": fmt(total), "lines": len(rows),
                      "platform_total_cny": fmt(plat["total"]), "platform_unpriced_calls": plat["unpriced_calls"],
                      "platform_per_attempt": {a: fmt(v) for a, v in plat["per_attempt"].items()},
                      "torn_lines": len(raw) - len(rows), "orphaned_pending": orphans,
                      "status": dict(status), "per_attempt": {a: fmt(v) for a, v in per_attempt.items()}}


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
    r.add_argument("--no-diagnostics", action="store_true",
                   help="mode 4.2: the planner sees profile and leaderboard only (default: config.yaml planner.diagnostics)")
    r.add_argument("--no-pool-val", action="store_true",
                   help="keep val out of fitting (default: config.yaml pool_val; P1, TA 2026-11-19)")
    r.add_argument("--watchdog", action="store_true",
                   help="schedule a watchdog check every 10 minutes that restarts this run if it dies")
    v = sub.add_parser("verify", help="pre-submission check of a finished run folder")
    v.add_argument("run_dir", type=Path)
    w = sub.add_parser("watchdog", help="one check: restart the run in run_dir if it died (at most 3 times)")
    w.add_argument("run_dir", type=Path)
    w.add_argument("--stale-min", type=float, default=5.0, help="heartbeat age that counts as dead")
    g = w.add_mutually_exclusive_group()
    g.add_argument("--install", action="store_true", help="schedule this check every 10 minutes")
    g.add_argument("--uninstall", action="store_true", help="remove the scheduled check")
    c = sub.add_parser("costs", help="LLM spend per task ledger and run attempt under a folder (read-only)")
    c.add_argument("path", type=Path, nargs="?", default=Path("runs"),
                   help="runs folder, run batch, run dir or ledger file (default: runs)")
    c.add_argument("--detail", action="store_true", help="split each attempt by purpose and model")
    a = ap.parse_args(argv)

    if a.cmd == "costs":
        from .costs import report
        print(report(a.path, detail=a.detail))
        return 0
    if a.cmd == "run":
        return _main_run(a)
    if a.cmd == "watchdog":
        return _main_watchdog(a)

    problems, info = verify_report(a.run_dir)
    if problems:
        print("verify FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    led = info.get("ledger") or {}
    spent = (f"ledger CNY {led['total_cny']} official, CNY {led.get('platform_total_cny')} platform bill, "
             f"over {led['lines']} lines" if led.get("used") else "no LLM calls")
    print(f"verify ok: {a.run_dir} ({info.get('exp_id')}; {spent})")
    return 0


def _main_run(a) -> int:
    import os

    from . import watchdog as W

    out_dir = Path(a.out).resolve()
    sched = None
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        W.run_lock(out_dir)
        # s89: a machine without its own bench/hardware.json benchmarks itself first (before the watchdog and the
        # run's clock: a 10-min benchmark must not look like a dead heartbeat)
        from .hwbench import ensure as ensure_hardware
        ensure_hardware(out_dir, load_config(), log=_log)
        cmd = RESTART_PREFIX + ["run", str(Path(a.task_dir).resolve()), "--out", str(out_dir),
                                "--timeout-min", f"{a.timeout_min:g}"]
        if a.strategy:
            cmd += ["--strategy", a.strategy]
        if a.budget_min is not None:
            cmd += ["--budget-min", f"{a.budget_min:g}"]
        if a.no_diagnostics:
            cmd += ["--no-diagnostics"]
        if a.no_pool_val:
            cmd += ["--no-pool-val"]
        if a.watchdog:
            cmd += ["--watchdog"]
        watch = W.write_watch(out_dir, cmd, os.getcwd(), schedule=a.watchdog)
        sched = watch.get("schedule")
        if a.watchdog:
            W.install(out_dir, os.getcwd())
        res = run(a.task_dir, a.out, a.timeout_min, a.strategy, a.budget_min,
                  False if a.no_diagnostics else None, False if a.no_pool_val else None)
    except Exception as e:  # noqa: BLE001 - one clear line for the user; details are in state.json
        print(f"superagent run failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if sched:
        W.uninstall(out_dir, sched)
    fl = res["floor"]
    exp = res["package"]["exp_id"]
    cv = json.loads((Path(a.out) / "exps" / exp / "cv.json").read_text(encoding="utf-8"))
    fam = json.loads((Path(a.out) / "exps" / exp / "result.json").read_text(encoding="utf-8"))["config"]["family"]
    val = "n/a" if cv.get("val_score") is None else f"{cv['val_score']:.4f}"
    print(f"done: {exp} ({fam}) CV {cv['mean']:.4f} +/- {cv['se']:.4f} ({fl['metric']}), val {val}; "
          f"floor CV {fl['cv']:.4f}; predictions: {Path(a.out) / 'final' / 'predictions.csv'}")
    return 0


def _main_watchdog(a) -> int:
    import os

    from . import watchdog as W

    if a.install:
        print(f"installed: {W.install(a.run_dir, os.getcwd(), stale_s=a.stale_min * 60)}")
        return 0
    if a.uninstall:
        print("removed" if W.uninstall(a.run_dir) else "no schedule entry found")
        return 0
    res = W.check(a.run_dir, stale_s=a.stale_min * 60)
    print(json.dumps(res))
    return 0 if res["action"] in ("finished", "alive", "restarted") else 1


if __name__ == "__main__":
    sys.exit(main())
