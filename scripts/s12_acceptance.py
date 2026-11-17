"""S12 acceptance on a real task (module 2.10 planner, offline).

A scratch copy of a finished `superagent run` folder; the planner runs through the real LLMClient + ledger against
a local stub server that replays a fixed script (the stand-in for the model until S13). Two rounds of proposals:
  round 1: slot A = the floor's gbdt settings plus feature ops built from the structure report's ordinal hints
           (the kind of proposal the model should make from the state); slot B = a heavily regularised linear model.
  round 2: two `stop` answers.
Pass: hypotheses.jsonl closes one hypothesis as confirmed or inconclusive and the linear one as refuted, every
call is in the ledger, and no prompt mentions the holdout.

    python scripts/s12_acceptance.py --run runs/cli_in_vehicle_coupon_recommendation
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def main() -> int:
    from superagent.ledger import Caps, Ledger, load_prices
    from superagent.llm import LLMClient
    from superagent.planner import Planner, hypotheses
    from superagent.state import read_jsonl
    from test_llm_ledger import MODELS, PRICES_YAML, Stub

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "s12_acceptance")
    a = ap.parse_args()

    if a.out.exists():
        shutil.rmtree(a.out)
    run = a.out / "run"
    shutil.copytree(a.run, run, ignore=shutil.ignore_patterns("final", "state.json"))
    st = json.loads((run / "structure.json").read_text(encoding="utf-8"))
    floor_cfg = json.loads((run / "exps" / "floor" / "config.json").read_text(encoding="utf-8"))
    ops = [{"op": "ordinal_map", "col": o["column"], "order": o["order"]} for o in st.get("ordinal", [])]
    cand = {k: v for k, v in floor_cfg.items() if k != "name"}
    cand["feature_ops"] = ops
    cand["name"] = "floor_plus_ordinals"

    def reply(action, config=None, gain=0.0, hyp="", ev=""):
        return (200, json.dumps({"action": action, "config": config, "hypothesis": hyp, "evidence": ev,
                                 "predicted_gain": gain}), {"prompt_tokens": 4000, "completion_tokens": 200})

    stub = Stub()
    stub.script = [
        reply("experiment", cand, 0.003, "ordered levels as numbers let trees split on thresholds",
              f"structure: {len(ops)} ordinal candidates"),
        reply("experiment", {"family": "linear", "C": 0.001, "name": "linear_strong_l2"}, 0.001,
              "a strongly regularised linear model generalises better", "floor CV-to-val gap"),
        reply("stop", ev="no further idea"), reply("stop", ev="no further idea"),
    ]
    try:
        p = a.out / "prices.yaml"
        p.write_text(PRICES_YAML, encoding="utf-8")
        led = Ledger(a.out / "task_ledger", "a1", load_prices(p), Caps(), run_dir=run)
        cli = LLMClient(led, a.out / "task_ledger" / "cache", MODELS, base_url=stub.url, api_key="k", backoff_s=0)
        out = Planner(run, cli, t_budget_min=60, max_rounds=5, timeout_s=1800).run()
    finally:
        stub.close()

    hy = {h["id"]: h for h in hypotheses(run)}
    calls = [r for r in read_jsonl(a.out / "task_ledger" / "llm_calls.jsonl") if r["status"] == "ok"]
    prompts = [json.loads(f.read_text(encoding="utf-8"))[1]["content"] for f in (run / "planner" / "prompts").glob("*.json")]
    first = {h["id"]: h for h in hy.values()}
    statuses = sorted(h["status"] for h in first.values())
    summary = {
        "stop_reason": out["stop_reason"], "rounds": out["rounds"], "incumbent": out["incumbent"],
        "hypotheses": [{k: h.get(k) for k in ("id", "exp_id", "status", "cv", "observed_gain", "predicted_gain")}
                       | {"gate_lower": (h.get("gate") or {}).get("lower")} for h in hy.values()],
        "floor_cv": json.loads((run / "exps" / "floor" / "cv.json").read_text(encoding="utf-8"))["mean"],
        "llm_calls": len(calls), "requests": len(stub.requests),
        "cost_cny": str(sum(__import__("decimal").Decimal(c["cost_cny"]) for c in calls)),
        "holdout_in_prompt": any("holdout" in t.lower() for t in prompts),
        "prompt_chars": max(len(t) for t in prompts),
    }
    ok = (len(hy) == 2 and "refuted" in statuses and any(s in statuses for s in ("confirmed", "inconclusive"))
          and len(calls) == 4 and not summary["holdout_in_prompt"])
    summary["pass"] = ok
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
