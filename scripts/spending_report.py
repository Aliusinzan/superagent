"""Regenerate TRACKER.md (the one canonical LLM spend tracker) from every ledger and prices.yaml.

Run after every paid run (on the main device, where the gitignored runs/ ledgers live) and
commit the refreshed TRACKER.md together with that run's results:

    python scripts/spending_report.py                 # reads ./runs, writes ./docs/project_log/TRACKER.md
    python scripts/spending_report.py --runs D:/x/runs --out docs/project_log/TRACKER.md

Two prices are shown for every billed call, both recomputed from the ledger's token counts:
  * official: prices.yaml `official:` (vendor list prices as of 2026-10-21; DeepSeek off-peak,
    uncached input, per TA Chengwei). This is the course accounting basis.
  * platform: prices.yaml `platform:` (what the HKUST(GZ) AIGC platform bills), cross-checked
    against the `platform_cost_cny` the ledger recorded at call time.
A call counts once, at its final state: `ok`, or `failed` with reported usage. Replays cost 0.
Ledgers whose model is not priced in prices.yaml (loopback stubs, fake test clients) are listed
separately as not billed.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from superagent.ledger import Price, dec, load_prices, q9  # noqa: E402

CST = timezone(timedelta(hours=8))
ZERO = Decimal("0")
OPEN_ITEMS = [  # edit when a paid item runs or is approved
    "Done s50 (2026-11-20, user cap CNY 8 official for both): K2 codegen count (`runs/k2_s50`, CNY 0.1374) and "
    "K9 rubric check (`runs/k9_s50`, CNY 3.1500; p03 stopped after its pilot by the check's CNY 4.76 cap).",
    "Not counted: `runs/k9_s50_p03` (s50 p03 rerun, 20:03): the process died before its first call settled; "
    "one unsettled `pro` reservation of CNY 0.0376 with no reported usage (TA rule: no usage, not counted). "
    "No extra spend approved for it.",
    "Done s52 (2026-11-20, user-approved CNY 3.0 cap, p03 only, `--budget-min 1000`): K9 on p03 "
    "(`runs/k9_s52_p03`, CNY 2.1471, confirmed +1.15 pts). K9 + K2 total CNY 5.4345 official, under the CNY 8 cap.",
    "Done s53 (2026-11-20, user-approved CNY 1.5 cap): K2 live rerun on s51's fixes (`runs/k2_s53`, "
    "CNY 0.1341, FAIL 28.6%). K9 + K2 + K7 total CNY 5.7497 official, under the CNY 8 cap.",
    "Done s55 (2026-11-21, user-approved CNY 1.5 cap, one run): K2 live confirmation of s54's fixes "
    "(`runs/k2_s55`, CNY 0.0853, PASS 0/16 = 0%). K9 + K2 + K7 total CNY 5.8350 official, under the CNY 8 cap.",
    "Done s70 (2026-11-24, user-approved CNY 5 total cap = CNY 2.5 per task via SA_CNY_CAP_TASK/ATTEMPT, on gpu2): "
    "Gate 2 hybrid+ on coupon + headlines (`runs/gate2_s70`, `--budget-min 60`): coupon CNY 0.6775 (s01 gbdt CV "
    "76.16 vs floor 75.51), headlines CNY 1.4494 (p11 stack CV 73.54 vs floor 68.17); total CNY 2.1269 official, "
    "0 failed calls, under the cap.",
    "Done s70 (2026-11-24, user-approved CNY 20 cap, on gpu2): 'spend more' comparison (`runs/cmp_s70`, hybrid+ "
    "`--budget-min 120`): base = config.yaml (cap 2.5/task) vs ext = rubric on + planner.max_rejections 8 + "
    "codegen_max 6 (cap 6/task), plus ext headlines at cap 10; 5 runs, CNY 6.3278 official, 0 failed calls. "
    "Result: no gain from ext (rubric never ran: cost share at cap 6, time share at 120 min; codegen never used).",
    "Done s70 (2026-11-24, same CNY 20 approval): rubric-only headlines run (`runs/cmp_s70/rubric`, config.yaml + "
    "rubric.enabled, `--budget-min 720`, cap 10): full annotation ran (8,941 items, 94 min); rubric hypothesis "
    "confirmed only over the floor (r02 68.31 vs 68.17); final p06 finetune_text CV 73.00 (base 73.69); CNY 2.4466 "
    "official; 2 failed calls without usage (CNY 0); test-row hold CNY 1.2182 released unspent. Comparison total "
    "CNY 8.7744 of the CNY 20 cap.",
    "Still deferred until the user gives a go-ahead: Gate 2 practice-set runs, K4, final-run evidence on the "
    "released and unseen tasks. Their ledgers appear here once run.",
]


def money(x: Decimal) -> str:
    return f"{q9(x):.4f}"


def read_ledger(path: Path) -> list[dict]:
    """Final state of each call_id, in first-seen order."""
    last: dict[str, dict] = {}
    replays: list[dict] = []
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("status") == "replay":
            replays.append(rec)
        else:
            last[rec.get("call_id") or f"line{n}"] = rec  # a later line is the call's final state
    return list(last.values()) + replays


def billed(rec: dict) -> bool:
    if rec.get("status") == "ok":
        return True
    return rec.get("status") == "failed" and bool(rec.get("prompt_tokens") or rec.get("completion_tokens"))


def call_costs(rec: dict, price: Price) -> tuple[Decimal, Decimal | None]:
    """(official, platform) for one billed call, from its tokens and today's prices.yaml."""
    pin, pout = rec.get("prompt_tokens"), rec.get("completion_tokens")
    if pin is None or pout is None:  # usage missing: the ledger charged the reserved worst case
        c = dec(rec.get("cost_cny") or 0)
        return c, dec(rec["platform_cost_cny"]) if rec.get("platform_cost_cny") else None
    off = price.cost(int(pin), int(pout))
    plat = price.platform.cost(int(pin), int(pout)) if price.platform is not None else None
    return off, plat


def collect(runs: Path, prices: dict[str, Price]) -> tuple[list[dict], list[dict], dict]:
    rows, unbilled, by_model = [], [], {}
    for path in sorted(runs.glob("**/llm_calls.jsonl")):
        recs = read_ledger(path)
        src = "runs/" + path.relative_to(runs).as_posix()  # same label for any clone's runs/
        calls = [r for r in recs if billed(r)]
        replays = sum(1 for r in recs if r.get("status") == "replay")
        unpriced = [r for r in calls if str(r.get("model")) not in prices]
        stamps = [r["ts"] for r in recs if isinstance(r.get("ts"), (int, float))]
        when = datetime.fromtimestamp(min(stamps), CST).strftime("%Y-%m-%d %H:%M") if stamps else ""
        if calls and len(unpriced) == len(calls):
            unbilled.append({"source": src, "when": when, "calls": len(calls),
                             "models": ", ".join(sorted({str(r.get("model")) for r in calls}))})
            continue
        row = {"source": src, "when": when, "calls": 0, "replays": replays, "failed": 0,
               "tin": 0, "tout": 0, "official": ZERO, "platform": ZERO, "recorded_official": ZERO,
               "recorded_platform": ZERO, "platform_missing": 0,
               "attempts": sorted({str(r.get("attempt", "")) for r in calls}),
               "purposes": sorted({str(r.get("purpose", "")) for r in calls})}
        for r in calls:
            model = str(r.get("model"))
            if model not in prices:
                continue
            p = prices[model]
            off, plat = call_costs(r, p)
            row["calls"] += 1
            row["failed"] += r.get("status") == "failed"
            row["tin"] += int(r.get("prompt_tokens") or 0)
            row["tout"] += int(r.get("completion_tokens") or 0)
            row["official"] += off
            row["recorded_official"] += dec(r.get("cost_cny") or 0)
            row["recorded_platform"] += dec(r.get("platform_cost_cny") or 0)
            if plat is None:
                row["platform_missing"] += 1
            else:
                row["platform"] += plat
            m = by_model.setdefault(model, {"official_id": p.official_id or model, "calls": 0,
                                            "tin": 0, "tout": 0, "official": ZERO, "platform": ZERO,
                                            "price": p})
            m["calls"] += 1
            m["tin"] += int(r.get("prompt_tokens") or 0)
            m["tout"] += int(r.get("completion_tokens") or 0)
            m["official"] += off
            m["platform"] += plat or ZERO
        if row["calls"] or replays:
            rows.append(row)
    rows.sort(key=lambda r: (r["when"], r["source"]))
    return rows, unbilled, by_model


def rate(p: Price | None) -> str:
    if p is None:
        return "–"
    if p.tiers:
        return "tiered"
    return f"{p.input_per_m} / {p.output_per_m}"


def render(rows: list[dict], unbilled: list[dict], by_model: dict, raw: dict, runs_label: str) -> str:
    tot = {k: sum((r[k] for r in rows), ZERO if k in ("official", "platform", "recorded_official",
                                                         "recorded_platform") else 0)
           for k in ("calls", "replays", "failed", "tin", "tout", "official", "platform",
                     "recorded_official", "recorded_platform", "platform_missing")}
    now = datetime.now(CST).strftime("%Y-%m-%d %H:%M CST")
    o = []
    o += ["# TRACKER: LLM spend to date", "",
          f"Generated {now} by `python scripts/spending_report.py` from every `llm_calls.jsonl` "
          f"under `{runs_label}` and `prices.yaml`. **Do not edit by hand.** This is the one "
          "canonical spend tracker (it replaces `SPENDING.md`).", "",
          "## How to regenerate (after every run)", "",
          "1. On the main device (the ledgers live in the gitignored `runs/`), after the run "
          "exits: `.venv\\Scripts\\python scripts\\spending_report.py`",
          "2. Check the totals below against the run's own `costs` output; a mismatch line under "
          "\"Checks\" means a ledger or `prices.yaml` changed.",
          "3. Log the new totals in `docs/project_log/DEVELOPMENT.md` and commit `docs/project_log/TRACKER.md` with that run's "
          "results; push to `origin` and `gpu2`.",
          "4. A ledger outside `runs/` (another clone or worktree): `--runs <dir>`.", "",
          "## Accounting basis", "",
          f"- **Official (course basis)**: `prices.yaml` `official:`, vendor list prices as of "
          f"**{raw.get('as_of')}** (TA Chengwei, 2026-11-16: official vendor prices, not platform "
          "prices). DeepSeek at the official **off-peak** price whatever the call time (TA, "
          "2026-11-19). Cache hits are charged at the full uncached input price; no promotions or "
          "free credits. Reasoning is off, so output tokens are the API-reported completion "
          "tokens. The ¥18 task / ¥16 attempt caps and the governor use only these prices.",
          "- **Platform bill**: `prices.yaml` `platform:`, what the HKUST(GZ) AIGC platform "
          "charges (http://docs.hpc.hkust-gz.edu.cn/en/docs/aigc/api-model-list/). Logged per call "
          "as `platform_cost_cny`; never used for the caps.",
          "- Both columns are **recomputed from each call's token counts** with the current "
          "`prices.yaml`, so calls logged before the 2026-11-19 off-peak switch (priced then at the "
          "standard rate) are restated on today's basis. The ledger's own recorded figures are "
          "kept under \"Checks\".",
          "- A call counts once, at its final state: `ok`, or `failed` with reported usage (TA: "
          "retries and failed calls with usage count). A failed call with no usage costs 0. "
          "Replays from the cache cost 0. No ledger reports cached tokens (column omitted; they "
          "would be charged as uncached input anyway).",
          "- Budget scope (TA, 2026-11-19): RMB 20 applies to the final evaluation run of each "
          "task. **Everything below is development / gate / ablation spend and does not count "
          "toward any task's RMB 20.**", ""]
    o += ["## Totals", "",
          "| | Calls | Input tokens | Output tokens | Official ¥ (course) | Platform ¥ (billed) |",
          "|---|---:|---:|---:|---:|---:|",
          f"| **All billed calls** | **{tot['calls']}** | **{tot['tin']:,}** | **{tot['tout']:,}** "
          f"| **{money(tot['official'])}** | **{money(tot['platform'])}** |", ""]
    if tot["official"]:
        o.append(f"Platform bill = {tot['platform'] / tot['official'] * 100:.1f}% of the official "
                 f"amount. Replays: {tot['replays']} (cost 0). Failed calls with usage: "
                 f"{tot['failed']}.")
    o.append("")
    o += ["### By model", "",
          "| Model id sent | Official model | Official ¥/M in / out | Platform ¥/M in / out | Calls "
          "| In tokens | Out tokens | Official ¥ | Platform ¥ |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in sorted(by_model.items()):
        p = m["price"]
        o.append(f"| {name} | {m['official_id']} | {rate(p)} | {rate(p.platform)} | {m['calls']} "
                 f"| {m['tin']:,} | {m['tout']:,} | {money(m['official'])} | {money(m['platform'])} |")
    o.append("")
    o += ["## Per ledger (one row per run ledger, oldest first)", "",
          "| First call (CST) | Ledger | Purposes | Calls | In tokens | Out tokens | Official ¥ "
          "| Platform ¥ |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        extra = f" (+{r['replays']} replays)" if r["replays"] else ""
        o.append(f"| {r['when']} | `{r['source']}` | {', '.join(r['purposes']) or '–'} "
                 f"| {r['calls']}{extra} | {r['tin']:,} | {r['tout']:,} | {money(r['official'])} "
                 f"| {money(r['platform'])} |")
    o.append(f"| **TOTAL** | | | **{tot['calls']}** | **{tot['tin']:,}** | **{tot['tout']:,}** "
             f"| **{money(tot['official'])}** | **{money(tot['platform'])}** |")
    o.append("")
    o += ["## Not billed (stub or test clients, excluded from the totals)", ""]
    if unbilled:
        o += ["| First call (CST) | Ledger | Calls | Model ids |", "|---|---|---:|---|"]
        for u in unbilled:
            o.append(f"| {u['when']} | `{u['source']}` | {u['calls']} | {u['models']} |")
    else:
        o.append("None.")
    o.append("")
    o += ["## Checks", ""]
    lines = []
    for r in rows:
        if q9(r["official"]) != q9(r["recorded_official"]):
            lines.append(f"- `{r['source']}`: official restated {money(r['recorded_official'])} "
                         f"(as recorded at call time) -> {money(r['official'])} (current prices.yaml).")
        if r["platform_missing"] == 0 and q9(r["platform"]) != q9(r["recorded_platform"]):
            lines.append(f"- `{r['source']}`: platform recomputed {money(r['platform'])} differs "
                         f"from recorded {money(r['recorded_platform'])}.")
        if r["platform_missing"]:
            lines.append(f"- `{r['source']}`: {r['platform_missing']} call(s) on a model with no "
                         "platform price.")
    o += lines or ["- Recomputed official and platform costs match the ledgers' recorded figures."]
    o.append(f"- Recorded at call time, all billed ledgers: official {money(tot['recorded_official'])}, "
             f"platform {money(tot['recorded_platform'])}.")
    o.append("")
    o += ["## Open paid items (not yet run)", ""] + [f"- {x}" for x in OPEN_ITEMS] + [""]
    return "\n".join(o)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=ROOT / "runs", help="folder searched for ledgers")
    ap.add_argument("--prices", type=Path, default=ROOT / "prices.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "project_log" / "TRACKER.md")
    a = ap.parse_args(argv)
    raw = yaml.safe_load(a.prices.read_text(encoding="utf-8")) or {}
    prices = load_prices(a.prices)
    rows, unbilled, by_model = collect(a.runs, prices)
    label = "runs/" if a.runs.name == "runs" else a.runs.as_posix()
    text = render(rows, unbilled, by_model, raw, label)
    a.out.write_text(text, encoding="utf-8")
    off = sum((r["official"] for r in rows), ZERO)
    plat = sum((r["platform"] for r in rows), ZERO)
    print(f"Wrote {a.out.name}: {len(rows)} ledgers, {sum(r['calls'] for r in rows)} calls, "
          f"official CNY {money(off)}, platform CNY {money(plat)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
