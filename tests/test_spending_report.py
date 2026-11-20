"""scripts/spending_report.py: TRACKER.md from ledgers, both price bases, stubs excluded."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("spending_report", ROOT / "scripts" / "spending_report.py")
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)

PRICES = """as_of: 2026-10-21
official:
  deepseek-v4-pro: {vendor: deepseek, release_date: 2026-08-13, input_per_m: 4.5, output_per_m: 13.5}
platform:
  DeepSeek-V4-Pro: {official: deepseek-v4-pro, input_per_m: 2.25, output_per_m: 6.75}
"""


def _write(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def test_tracker_reprices_counts_failed_usage_and_skips_stubs(tmp_path):
    runs = tmp_path / "runs"
    base = {"ts": 1795112485.0, "attempt": "a1", "role": "pro", "model": "DeepSeek-V4-Pro",
            "purpose": "planner"}
    _write(runs / "r1" / "llm_calls.jsonl", [
        {**base, "call_id": "c1", "status": "pending"},
        # logged at the old standard price (9/27): restated to off-peak 4.5/13.5
        {**base, "call_id": "c1", "status": "ok", "prompt_tokens": 1_000_000,
         "completion_tokens": 0, "cost_cny": "9.000000000", "platform_cost_cny": "2.250000000"},
        {**base, "call_id": "c2", "status": "failed", "prompt_tokens": 0, "completion_tokens": 1_000_000,
         "cost_cny": "13.500000000", "platform_cost_cny": "6.750000000"},
        {**base, "call_id": "c3", "status": "failed", "prompt_tokens": None, "completion_tokens": None,
         "cost_cny": "0"},
        {**base, "call_id": "c4", "status": "replay"},
    ])
    _write(runs / "stub" / "llm_calls.jsonl", [
        {**base, "model": "fault-pro", "call_id": "s1", "status": "ok", "prompt_tokens": 10,
         "completion_tokens": 10, "cost_cny": "1"}])
    prices = tmp_path / "prices.yaml"
    prices.write_text(PRICES, encoding="utf-8")
    out = tmp_path / "TRACKER.md"
    assert sr.main(["--runs", str(runs), "--prices", str(prices), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    # 1M in at 4.5 + 1M out at 13.5 = 18.0 official; 2.25 + 6.75 = 9.0 platform
    assert "| **All billed calls** | **2** | **1,000,000** | **1,000,000** | **18.0000** | **9.0000** |" in text
    assert "(+1 replays)" in text
    assert "official restated 22.5000" in text
    assert "`runs/stub/llm_calls.jsonl` | 1 | fault-pro" in text
    assert "How to regenerate" in text and "Do not edit by hand" in text
