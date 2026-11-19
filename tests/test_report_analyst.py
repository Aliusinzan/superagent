"""Module 2.13 offline: analyst opening hypotheses and the LLM run summary, against the local stub server."""
import json

import pytest

from superagent import analyst as AN
from superagent import planner as PL
from superagent import report as RP
from superagent.state import read_jsonl
from test_llm_ledger import Stub
from test_planner import GBDT, SWITCHES, WEAK, _client, _reply, _run_dir


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


def _text(t):
    return (200, t, {"prompt_tokens": 5000, "completion_tokens": 300})


def _opening(*props):
    return (200, json.dumps({"hypotheses": list(props)}), {"prompt_tokens": 6000, "completion_tokens": 600})


def _prop(cfg, gain, hyp="h", ev="e"):
    return {"action": "experiment", "config": cfg, "hypothesis": hyp, "evidence": ev, "predicted_gain": gain}


# ---- number check ------------------------------------------------------------------------------------------
def test_numbers_in_skips_ids_and_list_markers():
    t = "1. The floor `p01` scored 74.63% over 5 folds\n2) see exp r12, cost 0.42 CNY"
    assert RP.numbers_in(t) == ["74.63", "5", "0.42"]


def test_traceable_rounding_and_percent():
    vals = RP.logged_values({"cv": 0.746312, "folds": 5, "note": "took 12.5 min"})
    assert RP.traceable("0.7463", vals) and RP.traceable("74.63", vals) and RP.traceable("75", vals)
    assert RP.traceable("5", vals) and RP.traceable("12.5", vals)
    assert not RP.traceable("0.7500", vals) and not RP.traceable("74.70", vals) and not RP.traceable("3", vals)
    ck = RP.check("CV 0.7463 vs 0.81 on 5 folds", vals)
    assert ck == {"numbers": 3, "untraceable": ["0.81"], "ok": False}


# ---- report ------------------------------------------------------------------------------------------------
def _report_run(tmp_path):
    run = _run_dir(tmp_path)
    (run / "final").mkdir()
    (run / "final" / "run_report.md").write_text("# Run report: x\n\n## Selected\n- `floor`\n", encoding="utf-8")
    cv = json.loads((run / "exps" / "floor" / "cv.json").read_text(encoding="utf-8"))["mean"]
    return run, cv


def test_summary_included_after_one_repair(tmp_path, stub):
    """Acceptance: every number in the generated report is traceable to a log line."""
    run, cv = _report_run(tmp_path)
    stub.script = [_text(f"The floor `floor` reached {cv:.4f}, a gain of 0.1234 over chance."),
                   _text(f"The floor `floor` reached {100 * cv:.2f}% accuracy on 5 folds.")]
    cli = _client(tmp_path, stub)
    out = RP.write_summary(run, cli)
    assert out == {"included": True, "error": None, "attempts": 2}
    rep = (run / "final" / "run_report.md").read_text(encoding="utf-8")
    assert rep.startswith("# Run report: x") and RP.HEADING in rep and f"{100 * cv:.2f}%" in rep
    assert "0.1234" not in rep
    rec = json.loads((run / "report" / "summary.json").read_text(encoding="utf-8"))
    assert rec["attempts"][0]["untraceable"] == ["0.1234"] and rec["attempts"][1]["ok"]
    # the repair names the bad number; both calls are flash, logged and priced
    assert "0.1234" in stub.requests[1]["messages"][-1]["content"]
    calls = [r for r in read_jsonl(tmp_path / "task_ledger" / "llm_calls.jsonl") if r["status"] == "ok"]
    assert [c["purpose"] for c in calls] == ["report", "report:repair"] and all(c["role"] == "flash" for c in calls)
    facts = json.loads((run / "report" / "facts.json").read_text(encoding="utf-8"))
    assert facts["counts"]["experiments"] == 1 and "llm_cost_cny" in facts
    # a rerun replaces the summary instead of stacking a second one
    stub.script = [_text("Nothing numeric to add.")]
    RP.write_summary(run, cli)
    assert (run / "final" / "run_report.md").read_text(encoding="utf-8").count(RP.HEADING) == 1


def test_summary_left_out_when_numbers_stay_untraceable(tmp_path, stub):
    run, _ = _report_run(tmp_path)
    stub.script = [_text("Accuracy 0.9999."), _text("Accuracy 0.8888.")]
    out = RP.write_summary(run, _client(tmp_path, stub))
    rep = (run / "final" / "run_report.md").read_text(encoding="utf-8")
    assert out["included"] is False and "left out" in rep and "0.8888" in rep.split(RP.HEADING)[1]
    assert "Accuracy 0.8888." not in rep          # the number only appears in the reason line, not as a claim


def test_summary_llm_error_keeps_deterministic_report(tmp_path, stub):
    run, _ = _report_run(tmp_path)
    stub.script = [(401, None, None)]
    out = RP.write_summary(run, _client(tmp_path, stub))
    assert out["included"] is False and out["error"]
    rep = (run / "final" / "run_report.md").read_text(encoding="utf-8")
    assert rep.startswith("# Run report: x") and "left out" in rep


# ---- analyst -----------------------------------------------------------------------------------------------
def test_analyst_queues_admitted_hypotheses_and_planner_runs_them(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [
        _opening(_prop(GBDT, 0.2, "interaction: trees", "linear floor near chance"),
                 _prop({"family": "nope"}, 0.5), _prop(WEAK, 0.01, "regularise", "floor")),
        _reply("stop", ev="analyst ideas suffice"), _reply("stop", ev="analyst ideas suffice"),
    ]
    cli = _client(tmp_path, stub)
    pl = PL.Planner(run, cli, t_budget_min=120, max_rounds=10, switches=SWITCHES, timeout_s=300)
    rec = AN.open_hypotheses(pl)
    assert [o["outcome"] for o in rec["outcomes"]] == ["admitted", "refused", "admitted"]
    assert len(rec["queued"]) == 2 and rec["failed"][0]["stage"] == "schema"
    assert [q["source"] for q in pl.queue] == ["analyst", "analyst"] and pl.queue[0]["runner"]["family"] == "gbdt"
    first = stub.requests[0]
    assert first["temperature"] == AN.TEMPERATURE and "analyst" in first["messages"][0]["content"]

    # once per run: a second ask (resume) sends nothing; a new Planner reloads the queue and the refusal
    n = len(stub.requests)
    assert AN.open_hypotheses(pl) == rec and len(stub.requests) == n
    pl2 = PL.Planner(run, cli, t_budget_min=120, max_rounds=10, switches=SWITCHES, timeout_s=300)
    assert len(pl2.queue) == 2 and any(f["stage"] == "schema" for f in pl2.failed)

    out = pl2.run()     # round 1: two stops, but the queued analyst trees run (and win); then the stop rule
    assert out["rounds"] == 1 and out["incumbent"] == "p01"
    hyps = {h["id"]: h for h in PL.hypotheses(run)}
    assert hyps["h01"]["status"] == "confirmed"
    opened = [h for h in read_jsonl(run / "hypotheses.jsonl") if h["status"] == "open"]
    assert opened[0]["source"] == "analyst" and opened[0]["hypothesis"] == "interaction: trees"
    calls = [r for r in read_jsonl(tmp_path / "task_ledger" / "llm_calls.jsonl") if r["status"] == "ok"]
    assert calls[0]["purpose"] == "analyst" and calls[0]["role"] == "pro"
    assert RP.facts(run)["counts"]["from_analyst"] == 1


def test_analyst_failure_lets_planner_start_clean(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [(401, None, None)]
    pl = PL.Planner(run, _client(tmp_path, stub), t_budget_min=120, switches=SWITCHES, timeout_s=300)
    rec = AN.open_hypotheses(pl)
    assert rec["error"] and rec["queued"] == [] and pl.queue == []
    assert (run / "planner" / AN.RECORD).exists()


# ---- platform bill -----------------------------------------------------------------------------------------
def test_platform_totals_per_attempt_and_unpriced(tmp_path):
    from decimal import Decimal

    from superagent.ledger import platform_totals
    rows = [
        {"call_id": "a", "status": "pending", "attempt": "r-a1", "reserved_cny": "0.5"},
        {"call_id": "a", "status": "ok", "attempt": "r-a1", "cost_cny": "0.04", "platform_cost_cny": "0.01"},
        {"call_id": "b", "status": "ok", "attempt": "r-a2", "cost_cny": "0.08", "platform_cost_cny": "0.02"},
        {"call_id": "c", "status": "ok", "attempt": "r-a2", "cost_cny": "0.08"},             # no platform price
        {"call_id": "d", "status": "failed", "attempt": "r-a2", "cost_cny": "0"},           # nothing billed
        {"call_id": "e", "status": "pending", "attempt": "r-a2", "reserved_cny": "0.5"},    # never settled
    ]
    p = tmp_path / "llm_calls.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pt = platform_totals(p)
    assert pt["total"] == Decimal("0.03") and pt["unpriced_calls"] == 2
    assert pt["per_attempt"] == {"r-a1": Decimal("0.01"), "r-a2": Decimal("0.02")}


def test_report_ends_with_cost_section_including_its_own_call(tmp_path, stub):
    run, cv = _report_run(tmp_path)
    stub.script = [_text("Nothing numeric to add.")]
    cli = _client(tmp_path, stub)
    RP.write_summary(run, cli)
    rep = (run / "final" / "run_report.md").read_text(encoding="utf-8")
    assert rep.index(RP.HEADING) < rep.index(RP.COST_HEADING)
    cost = rep.split(RP.COST_HEADING)[1]
    assert "Platform bill" in cost and "Official prices" in cost
    from superagent.ledger import ledger_total, fmt
    assert f"CNY {fmt(ledger_total(cli.ledger.path))} for the task" in cost and ledger_total(cli.ledger.path) > 0
    RP.write_summary(run, cli)    # a rerun replaces both sections
    assert (run / "final" / "run_report.md").read_text(encoding="utf-8").count(RP.COST_HEADING) == 1


def test_report_narrative_gets_no_pre_call_spend(tmp_path, stub):
    """RUN_1 FAULT-2: the facts snapshot predates the report call, so spend must not reach the narrative.
    A spend figure the LLM writes is untraceable; the only spend in the report is the final ledger total."""
    run, cv = _report_run(tmp_path)
    cli = _client(tmp_path, stub)
    cli.chat("flash", [{"role": "user", "content": "earlier planner call"}], max_tokens=50, purpose="planner")
    from superagent.ledger import ledger_total, fmt
    before = ledger_total(cli.ledger.path)
    assert before > 0
    stub.script = [_text(f"Task spend was {float(before):.4f} CNY."), _text("The run stayed inside its caps.")]
    out = RP.write_summary(run, cli)
    assert out["included"] and out["attempts"] == 2
    facts = json.loads((run / "report" / "facts.json").read_text(encoding="utf-8"))
    assert set(facts["llm_cost_cny"]) == {"task_cap", "attempt_cap", "spend"}
    rec = json.loads((run / "report" / "summary.json").read_text(encoding="utf-8"))
    assert rec["attempts"][0]["untraceable"] == [f"{float(before):.4f}"]
    rep = (run / "final" / "run_report.md").read_text(encoding="utf-8")
    final = ledger_total(cli.ledger.path)
    assert final > before and f"{float(before):.4f}" not in rep
    assert f"CNY {fmt(final)} for the task" in rep.split(RP.COST_HEADING)[1]
