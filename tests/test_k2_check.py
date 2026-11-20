"""K2 check script (scripts/k2_check.py): crash counting, flash drafts, applicability, spend cap, dry mode."""
import importlib.util
import json
import shutil
from decimal import Decimal
from pathlib import Path

from superagent.ledger import load_prices
from superagent.state import read_jsonl
from test_codegen import FORBIDDEN_IMPORT, FRAME_WIDE, GOOD, ScriptedLLM
from test_planner import _run_dir

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("k2_check", ROOT / "scripts" / "k2_check.py")
K2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K2)

PRICE = load_prices(ROOT / "prices.yaml")["DeepSeek-V4.1-Flash"]
ONE = [("make_features", "product and same-sign flag of x1, x2")]


def test_classify_counts_crashes_not_gate_losses():
    att = [{"exp_id": "k01", "attempt": 0, "stage": "imports", "outcome": "rejected"},
           {"exp_id": "k01", "attempt": 1, "stage": "gate", "outcome": "accepted"},
           {"exp_id": "k02", "attempt": 0, "stage": "gate", "outcome": "not_better"},
           {"exp_id": "k03", "attempt": 0, "stage": "dry_run", "outcome": "rejected"},
           {"exp_id": "k03", "attempt": 1, "stage": "llm", "outcome": "no_code"}]
    c = K2.classify(att)
    assert c["functions"] == 4 and c["crashes"] == 2 and c["draft_functions"] == 3 and c["draft_crashes"] == 2
    assert c["no_code"] == 1 and c["requests"] == 3 and c["unrecovered"] == 1 and c["clean_runs"] == 2
    assert c["accepted"] == 1 and c["crash_stages"] == {"imports": 1, "dry_run": 1}


def test_check_run_flash_draft_and_repairs(tmp_path):
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([FORBIDDEN_IMPORT, FRAME_WIDE, GOOD])
    row = K2.check_run(run, llm, draft_role="flash", base={"family": "linear", "C": 1.0}, cap=None,
                       spent_before=Decimal(0), price=PRICE, requests=ONE, timeout_s=300)
    assert [c["role"] for c in llm.calls] == ["flash", "flash", "flash"]    # K2 measures flash-written code
    assert row["functions"] == 3 and row["crashes"] == 2 and row["clean_runs"] == 1 and row["unrecovered"] == 0
    assert row["crash_stages"] == {"imports": 1, "shape": 1}
    assert Decimal(row["worst_case_cny"]) > 0 and row["stop"] is None


def test_s50_crash_shapes_count_as_normalized_not_crashes(tmp_path):
    """s51: the s50 crash shapes (object dtype, group-less str.extract) and a no-code reply, replayed with stubs."""
    from test_codegen import EXTRACT_NO_GROUP, OBJECT_DTYPE
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([OBJECT_DTYPE, None, EXTRACT_NO_GROUP])
    two = ONE + [("make_features", "parse numbers out of strings")]
    row = K2.check_run(run, llm, draft_role="flash", base={"family": "linear", "C": 1.0}, cap=None,
                       spent_before=Decimal(0), price=PRICE, requests=two, timeout_s=300)
    assert row["crashes"] == 0 and row["functions"] == 2 and row["normalized"] == 2
    assert row["no_code"] == 1 and row["unrecovered"] == 0 and row["clean_runs"] == 2
    assert [c["purpose"] for c in llm.calls] == ["codegen", "codegen", "codegen_redraft"]


def test_s53_shape_crashes_count_as_column_rewrites_not_crashes(tmp_path):
    """s54: the s53 crash shapes (an all-missing parsed number, 82 columns from loops), replayed with stubs: no
    crash, one call each, every rewrite listed in the request log."""
    from test_codegen import MANY_COLUMNS, NO_DIGITS
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([NO_DIGITS, MANY_COLUMNS])
    two = ONE + [("make_features", "parse numbers out of strings")]
    row = K2.check_run(run, llm, draft_role="flash", base={"family": "linear", "C": 1.0}, cap=None,
                       spent_before=Decimal(0), price=PRICE, requests=two, timeout_s=300)
    assert row["crashes"] == 0 and row["functions"] == 2 and row["column_rewrites"] == 2
    assert row["clean_runs"] == 2 and row["unrecovered"] == 0 and len(llm.calls) == 2
    notes = [r["rewrites"] for r in row["request_log"]]
    assert "first_num" in notes[0][0] and "max_num" in notes[0][0]
    assert "first 50 of 82" in notes[1][0]


def test_worst_case_counts_the_json_validation_repair():
    msgs = [{"role": "user", "content": "x" * 400}]
    one = K2.worst_case_cny(msgs, PRICE, 3000, 0)
    from superagent.ledger import estimate_prompt_tokens
    n = estimate_prompt_tokens(msgs)
    assert one == PRICE.cost(n, 3000) + PRICE.cost(n + 3000, 3000)          # draft + its validation repair
    assert K2.worst_case_cny(msgs, PRICE, 3000, 3) > 4 * PRICE.cost(n, 3000) * 2


def test_spend_cap_stops_before_a_request(tmp_path):
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([GOOD])
    row = K2.check_run(run, llm, draft_role="flash", base={"family": "linear", "C": 1.0}, cap=Decimal("0.01"),
                       spent_before=Decimal("0.009"), price=PRICE, requests=ONE, timeout_s=300)
    assert row["stop"].startswith("spend cap") and llm.calls == [] and row["functions"] == 0


def test_image_only_set_is_not_applicable(tmp_path):
    from superagent.task import TaskSpec
    run = _run_dir(tmp_path)
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    assert K2.base_config(run, spec) == ({"family": "linear", "name": "floor_linear"}, None)
    assert K2.requests_for(spec) == K2.REQUESTS
    text_only = TaskSpec(**{**spec.__dict__, "feature_cols": ["t"], "text_cols": ["t"]})
    assert [k for k, _ in K2.requests_for(text_only)] == ["make_features", "make_features"]
    spec.feature_cols, spec.image_col = ["__path__"], "__path__"
    base, why = K2.base_config(run, spec)
    assert base is None and "image" in why


def test_dry_main_writes_summary_with_projection(tmp_path):
    run = _run_dir(tmp_path)
    out = tmp_path / "k2"
    assert K2.main(["--from-run", str(run), "--out", str(out), "--dry"]) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["dry"] and s["applicable_sets"] == 1 and s["requests"] == len(K2.REQUESTS)
    assert s["functions"] >= len(K2.REQUESTS) and s["k2_pass"] is None
    assert Decimal(s["projected_worst_case_cny"]) > 0
    att = read_jsonl(out / "run1" / "codegen" / "attempts.jsonl")
    assert {a["kind"] for a in att} == {"make_features", "augment"}
    shutil.rmtree(out)
