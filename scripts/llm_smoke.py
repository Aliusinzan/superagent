"""S13: live smoke test of one LLM profile, and the official-price budget plan for every profile.

    python scripts/llm_smoke.py --plan                       # offline: projected cost per task, every profile
    python scripts/llm_smoke.py --list-models                # model ids the platform offers (free)
    python scripts/llm_smoke.py --profile deepseek           # one live call per role, then a cached rerun
    python scripts/llm_smoke.py --profile qwen

Live calls go through superagent/llm.py (base URL and key from the environment variables named in
config.yaml `llm`). Every live smoke gets its own ledger and cache in runs/llm_smoke/<profile>/<run id>/ (a
timestamp), so pass 1 always reaches the endpoint; the smoke fails if pass 1 replays from a cache or pass 2
sends a request. The latest summary is also copied to runs/llm_smoke/<profile>/summary.json. Costs are official
prices (the caps' basis); the platform's own price is shown where prices.yaml `platform:` has one.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from superagent.ledger import Caps, Ledger, Price, fmt, load_prices  # noqa: E402
from superagent.llm import LLMClient, models_from_config  # noqa: E402

# Worst-case call plan for one attempt (max_tokens caps the completion, so completion = max_tokens
# is a true upper bound once the prompt estimate holds). (purpose, role, calls, prompt tokens, max_tokens)
CALL_PLAN = [
    ("planner", "pro", 60, 10_000, 1_500),      # 30 rounds x 2 slots (planner.MAX_ROUNDS, max_tokens 1500)
    ("analyst", "pro", 1, 10_000, 2_000),       # S14 opening hypotheses
    ("codegen", "pro", 3, 8_000, 3_000),        # codegen_max 3 rounds
    ("codegen:repair", "flash", 9, 10_000, 3_000),  # up to 3 repairs each
    ("loader", "pro", 1, 6_000, 4_000),         # 3.3 synthesis, once
    ("loader:repair", "flash", 3, 8_000, 4_000),
    ("schema:repair", "flash", 10, 4_000, 1_500),  # JSON validation repairs
    ("report", "flash", 1, 15_000, 3_000),      # S14 run_report.md
]


class Ping(BaseModel):
    ok: bool
    answer: int
    model_family: str


PING = [
    {"role": "system", "content": "You are a test endpoint. Reply with one JSON object only."},
    {"role": "user", "content": 'Return {"ok": true, "answer": <17 * 23 as an integer>, '
                                '"model_family": "<the model family you belong to, one word>"}.'},
]


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def plan_cost(models: dict, prices: dict[str, Price], prompt_scale: float = 1.0) -> dict:
    rows, total = [], Decimal(0)
    for purpose, role, n, p_tok, max_tok in CALL_PLAN:
        price = prices[models[role]]
        p = int(p_tok * prompt_scale)
        c = price.cost(p, max_tok) * n
        total += c
        rows.append({"purpose": purpose, "role": role, "model": models[role], "calls": n,
                     "prompt_tokens": p, "max_tokens": max_tok, "cny": fmt(c)})
    return {"rows": rows, "total": total}


def cmd_plan(cfg: dict, prices: dict[str, Price], prompt_scale: float) -> int:
    caps = Caps.from_config(cfg)
    profiles = (cfg.get("llm") or {}).get("profiles") or {}
    print(f"Worst-case LLM spend per attempt at official prices (prompt scale x{prompt_scale}); "
          f"caps: attempt CNY {caps.attempt}, task CNY {caps.task}, pro->flash at "
          f"{caps.switch_to_flash_at:.0%}, planner stop at {caps.stop_planner_at:.0%}\n")
    out = {}
    for name, models in profiles.items():
        missing = [m for m in models.values() if m not in prices]
        if missing:
            print(f"{name}: no price for {missing}\n")
            continue
        r = plan_cost(models, prices, prompt_scale)
        t = r["total"]
        print(f"[{name}] pro={models['pro']} flash={models['flash']}")
        for row in r["rows"]:
            print(f"  {row['purpose']:<15} {row['role']:<5} {row['calls']:>3} x "
                  f"{row['prompt_tokens']:>6}+{row['max_tokens']:<5} CNY {Decimal(row['cny']):>8.3f}")
        verdict = "fits" if t <= caps.attempt * caps.switch_to_flash_at else (
            "fits, governor switches pro->flash" if t <= caps.attempt else "EXCEEDS the attempt cap (governor/caps cut it)")
        print(f"  total CNY {t:.3f} = {t / caps.attempt:.0%} of the attempt cap, {t / caps.task:.0%} of the task cap: "
              f"{verdict}; full attempts within the task cap: {int(caps.task // t) if t else 'inf'}\n")
        out[name] = {"models": models, "total_cny": fmt(t), "rows": r["rows"]}
    dest = ROOT / "runs" / "llm_smoke" / "plan.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"prompt_scale": prompt_scale, "profiles": out}, indent=2), encoding="utf-8")
    print(f"written {dest.relative_to(ROOT)}")
    return 0


def run_id() -> str:
    """A fresh id per live smoke: its ledger and cache start empty (RUN_1 FAULT-1)."""
    return time.strftime("%Y%m%d-%H%M%S")


def client_for(cfg: dict, prices: dict, models: dict, tag: str, rid: str | None = None) -> LLMClient:
    d = ROOT / "runs" / "llm_smoke" / tag
    if rid:
        d = d / rid
        if (d / "ledger" / "cache").exists() and any((d / "ledger" / "cache").iterdir()):
            raise SystemExit(f"smoke cache {d / 'ledger' / 'cache'} is not empty; refusing to replay a live smoke")
    led = Ledger(d / "ledger", "smoke", prices, Caps.from_config(cfg), run_dir=d)
    llm = cfg.get("llm") or {}
    kw = {k: llm[k] for k in ("base_url_env", "api_key_env", "extra_body") if llm.get(k)}
    return LLMClient(led, d / "ledger" / "cache", models, **kw)


def cmd_live(cfg: dict, prices: dict, models: dict, tag: str, max_tokens: int) -> int:
    for role in ("pro", "flash"):
        if models.get(role) not in prices:
            print(f"{role}: model {models.get(role)!r} has no price in prices.yaml; not called")
            return 2
    rid = run_id()
    cli = client_for(cfg, prices, models, tag, rid)
    report: dict = {"profile": tag, "run_id": rid, "models": models, "calls": []}
    ok = True
    for pass_no in (1, 2):
        before = cli.requests_sent
        for role in ("pro", "flash"):
            res = cli.chat(role, PING, max_tokens=max_tokens, temperature=0.0, purpose="smoke", schema=Ping)
            price = prices[res.model or models[role]]
            u = res.usage or {}
            cost = price.cost(u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0) if not res.replay else Decimal(0)
            plat = (price.platform.cost(u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0)
                    if price.platform is not None and not res.replay else None)
            good = (res.parsed is not None and res.parsed.ok and res.parsed.answer == 391)
            ok &= good and not res.skipped
            row = {"pass": pass_no, "role": role, "model": res.model, "replay": res.replay, "usage": u,
                   "finish_reason": res.finish_reason, "official_cny": fmt(cost),
                   "platform_cny": fmt(plat) if plat is not None else None,
                   "valid_json": res.parsed is not None, "answer_correct": good,
                   "model_family": getattr(res.parsed, "model_family", None), "error": res.error}
            report["calls"].append(row)
            print(f"pass {pass_no} {role:<5} {res.model}: replay={res.replay} usage={u} finish={res.finish_reason} "
                  f"official CNY {cost:.6f}" + (f" platform CNY {plat:.6f}" if plat is not None else "")
                  + f" json={'ok' if res.parsed else 'FAILED'} answer={'ok' if good else 'WRONG'}"
                  + (f" self-reported family={res.parsed.model_family}" if res.parsed else ""))
        sent = cli.requests_sent - before
        replayed = [c["role"] for c in report["calls"] if c["pass"] == 1 and c["replay"]]
        if pass_no == 1 and (replayed or sent != 2):
            print(f"pass 1 must reach the endpoint for both roles: sent {sent} requests (expected 2)"
                  + (f", replayed from cache: {replayed}" if replayed else ""))
            ok = False
        if pass_no == 2 and sent:
            print(f"cached rerun sent {sent} requests (expected 0)")
            ok = False
    task, _ = cli.ledger.spent()
    report.update({"ledger_total_cny": fmt(task), "requests_sent": cli.requests_sent, "ok": ok,
                   "ledger": str(cli.ledger.path.relative_to(ROOT))})
    dest = ROOT / "runs" / "llm_smoke" / tag / rid / "summary.json"
    text = json.dumps(report, indent=2, default=str)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    (dest.parent.parent / "summary.json").write_text(text, encoding="utf-8")  # latest run
    print(f"ledger total CNY {task:.6f}; {'OK' if ok else 'PROBLEMS'}; summary {dest.relative_to(ROOT)}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="offline cost plan for every profile")
    ap.add_argument("--prompt-scale", type=float, default=1.0, help="scale the plan's prompt sizes")
    ap.add_argument("--list-models", action="store_true", help="list the endpoint's model ids")
    ap.add_argument("--profile", help="profile from config.yaml llm.profiles")
    ap.add_argument("--pro", help="override the pro model id")
    ap.add_argument("--flash", help="override the flash model id")
    ap.add_argument("--max-tokens", type=int, default=1500, help="per call (planner default 1500)")
    a = ap.parse_args()

    cfg = load_cfg()
    prices = load_prices(ROOT / "prices.yaml")
    if a.plan:
        return cmd_plan(cfg, prices, a.prompt_scale)
    profiles = (cfg.get("llm") or {}).get("profiles") or {}
    if a.profile:
        if a.profile not in profiles:
            ap.error(f"unknown profile {a.profile!r}; have {sorted(profiles)}")
        models = dict(profiles[a.profile])
    else:
        models = models_from_config(cfg)
    models["pro"] = a.pro or models.get("pro")
    models["flash"] = a.flash or models.get("flash")
    tag = a.profile or "custom"
    if a.list_models:
        cli = client_for(cfg, prices, {"pro": models["pro"] or "-", "flash": models["flash"] or "-"}, tag)
        ids = cli.list_models()
        priced = set(prices)
        for m in ids:
            print(("* " if m in priced else "  ") + m)
        print(f"{len(ids)} models; * = priced in prices.yaml (official id or platform mapping)")
        return 0
    if not models.get("pro") or not models.get("flash"):
        ap.error("give --profile or --pro and --flash (config.yaml llm.profile is unset)")
    return cmd_live(cfg, prices, models, tag, a.max_tokens)


if __name__ == "__main__":
    sys.exit(main())
