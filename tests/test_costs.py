"""Cost viewer (superagent costs): read-only per-ledger, per-attempt totals that agree with the ledger's own sums."""
import json
from decimal import Decimal

from superagent import costs as C
from superagent.ledger import ledger_total, platform_totals


def _rows():
    return [
        {"call_id": "1", "ts": 100.0, "attempt": "t-a1", "status": "pending", "role": "pro", "model": "P",
         "purpose": "planner", "reserved_cny": "0.5"},
        {"call_id": "1", "ts": 101.0, "attempt": "t-a1", "status": "ok", "role": "pro", "model": "P",
         "purpose": "planner", "prompt_tokens": 1000, "completion_tokens": 100, "cost_cny": "0.010000000",
         "platform_cost_cny": "0.005000000"},
        {"call_id": "2", "ts": 102.0, "attempt": "t-a1", "status": "failed", "role": "pro", "model": "P",
         "purpose": "planner", "prompt_tokens": None, "completion_tokens": None, "cost_cny": "0.000000000"},
        {"call_id": "3", "ts": 103.0, "attempt": "t-a1", "status": "replay", "role": "pro", "model": "P",
         "purpose": "planner", "cost_cny": "0.000000000"},
        {"call_id": "4", "ts": 200.0, "attempt": "t-a2", "status": "ok", "role": "flash", "model": "F",
         "purpose": "report", "prompt_tokens": 500, "completion_tokens": 50, "cost_cny": "0.002000000",
         "platform_cost_cny": "0.001000000"},
        {"call_id": "5", "ts": 201.0, "attempt": "t-a2", "status": "pending", "role": "pro", "model": "P",
         "purpose": "planner", "reserved_cny": "0.300000000"},          # crashed mid-call: counts at reserve
    ]


def _ledger(tmp_path, name="task"):
    p = tmp_path / "ledgers" / name / "llm_calls.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in _rows()), encoding="utf-8")
    return p


def test_summary_matches_ledger_sums(tmp_path):
    p = _ledger(tmp_path)
    s = C.summarize(p)
    assert s["_file"]["official_cny"] == ledger_total(p) == Decimal("0.312")
    assert s["_file"]["platform_cny"] == platform_totals(p)["total"]
    a1, a2 = s["t-a1"]["total"], s["t-a2"]["total"]
    assert (a1["calls"], a1["ok"], a1["failed"], a1["replay"]) == (3, 1, 1, 1)
    assert a1["prompt_tokens"] == 1000 and a1["official_cny"] == Decimal("0.01")
    assert a2["unsettled"] == 1 and a2["official_cny"] == Decimal("0.302")
    assert set(s["t-a2"]["by_purpose"]) == {"report", "planner"} and set(s["t-a2"]["by_model"]) == {"F", "P"}


def test_report_finds_ledgers_and_run_dirs(tmp_path):
    p = _ledger(tmp_path, "task")
    _ledger(tmp_path, "other")
    txt = C.report(tmp_path, detail=True)
    assert "t-a1" in txt and "purpose planner" in txt and "ALL (2 ledgers)" in txt
    run = tmp_path / "run1"
    run.mkdir()
    (run / "spec.json").write_text("{}", encoding="utf-8")
    (run / "state.json").write_text(json.dumps({"search": {"llm": {"ledger": str(p)}}}), encoding="utf-8")
    assert C.find_ledgers(run) == [p]                                 # only the ledger the run names
    (run / "state.json").write_text("{}", encoding="utf-8")
    assert len(C.find_ledgers(run)) == 2                              # unnamed: every sibling ledger
    assert C.report(tmp_path / "nothing").startswith("no llm_calls.jsonl")


def test_cli_costs(tmp_path, capsys):
    from superagent.cli import main
    _ledger(tmp_path)
    assert main(["costs", str(tmp_path)]) == 0
    assert "t-a2" in capsys.readouterr().out
