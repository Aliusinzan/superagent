"""Whitelist and post-processing mode (module 4.3, strategy S3 alone): `superagent run --strategy whitelist`.

  1. Search. The planner loop with one `flash` proposal per round, up to `whitelist.rounds` (30) rounds, restricted
     to low-risk configs: whatever the menu admits, minus fine-tunes of encoders above
     `whitelist.max_finetune_params_m` (120M) parameters, minus codegen (switched off; loader synthesis, which
     runs before the search, is the only generated code). Hard stop once the task ledger reaches
     `whitelist.cost_stop_cny` (CNY 15), on top of the usual governor and caps. Own folder `planner_whitelist/`,
     exps `wNN`, hyps `hwNN`. Without an LLM, or when it fails, the default ladder runs under the same whitelist.
     The search plans against `whitelist.search_share` of the budget, so post-processing has time left.
  2. Post-processing (postprocess.py): a gated seed-averaging experiment of the incumbent, then the decision rule
     (argmax / tuned thresholds or class weights / prior correction for kappa and MCC) chosen by cross-fitting
     on OOF predictions for every selection candidate.
Final selection (selection.py) is unchanged.
"""
from __future__ import annotations

from pathlib import Path

SUBDIR = "planner_whitelist"
EXP_PREFIX = "w"
HYP_PREFIX = "hw"
DEFAULTS = {"rounds": 30, "max_rejections": 10, "max_finetune_params_m": 120, "cost_stop_cny": 15.0,
            "search_share": 0.75, "seed_avg": 3}
PROMPT_NOTE = ("Whitelist mode: only low-risk configs are run. Fine-tuning an encoder above {m}M parameters and "
               "codegen are refused; propose menu configs only.")


def settings(cfg: dict | None) -> dict:
    return {**DEFAULTS, **((cfg or {}).get("whitelist") or {})}


def _walk(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def refusal(runner: dict, max_params_m: float = 120) -> str | None:
    """Why an admitted runner config is outside the whitelist, or None."""
    from .encoders import REGISTRY
    if runner.get("generated"):
        return "codegen is outside the whitelist"
    for d in _walk(runner):
        fam = str(d.get("family", ""))
        if fam.startswith("finetune"):
            model = d.get("model")
            pm = (REGISTRY.get(model) or {}).get("params_m")
            if pm is None:
                return f"fine-tune of {model!r}: parameter count unknown"
            if pm > max_params_m:
                return f"fine-tune of {model} ({pm}M parameters) is above the {max_params_m:g}M whitelist limit"
    return None


def run(run_dir: Path, client, floor_cfg: dict, *, incumbent: str, budget_min: float, t_start: float,
        timeout_s: float, diagnostics: bool = True, cfg: dict | None = None, reason: str | None = None,
        hw: dict | None = None, switches: dict | None = None) -> dict:
    """Search (flash planner, or the ladder without an LLM) then post-processing. Returns the search record."""
    from .ladder import ladder_planner
    from .planner import Planner
    from .postprocess import run_postprocess
    w = settings(cfg)
    run_dir = Path(run_dir)
    lim = float(w["max_finetune_params_m"])

    def wl(r):
        return refusal(r, lim)

    search_budget = float(budget_min) * float(w["search_share"])
    out: dict = {"settings": w, "planner": None, "ladder": None, "postprocess": None, "llm_reason": reason}
    use_ladder = client is None
    if client is not None:
        try:
            pl = Planner(run_dir, client, incumbent=incumbent, t_budget_min=search_budget, t_start=t_start,
                         max_rounds=int(w["rounds"]), diagnostics=diagnostics, timeout_s=timeout_s, slots=("A",),
                         max_rejections=int(w["max_rejections"]), subdir=SUBDIR, exp_prefix=EXP_PREFIX,
                         hyp_prefix=HYP_PREFIX, codegen=False, role="flash", whitelist=wl,
                         cost_stop_cny=float(w["cost_stop_cny"]), prompt_note=PROMPT_NOTE.format(m=f"{lim:g}"),
                         hw=hw, switches=switches)
            pl.source = "whitelist"
            s = pl.run()
            out["planner"] = s
            incumbent = s["incumbent"]
            use_ladder = bool(s.get("llm_error"))
        except Exception as e:  # noqa: BLE001 - the ladder still searches
            out["planner"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
            use_ladder = True
    if use_ladder:
        try:
            lp = ladder_planner(run_dir, floor_cfg, incumbent=incumbent, t_budget_min=search_budget,
                                t_start=t_start, timeout_s=timeout_s, whitelist=wl, hw=hw, switches=switches)
            s = lp.run()
            out["ladder"] = s
            incumbent = s["incumbent"]
        except Exception as e:  # noqa: BLE001 - post-processing and the floor still ship
            out["ladder"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
    try:
        pp = run_postprocess(run_dir, incumbent=incumbent, t_budget_min=float(budget_min), t_start=t_start,
                             timeout_s=timeout_s, seed_avg=int(w["seed_avg"]), hw=hw, switches=switches)
        out["postprocess"] = pp
        incumbent = pp["incumbent"]
    except Exception as e:  # noqa: BLE001
        out["postprocess"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
    out["incumbent"] = incumbent
    return out
