"""S9: llm.py client + ledger/governor, offline against a local stub server."""
from __future__ import annotations

import json
import re
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from pydantic import BaseModel

from superagent.ledger import (BudgetExceeded, Caps, fmt, Ledger, PlannerStopped, Price,
                               UnpricedModel, ledger_total, load_prices)
from superagent.llm import LLMClient, LLMError, cache_key, extract_json, strip_think
from superagent.state import read_jsonl

REPO = Path(__file__).resolve().parents[1]
MODELS = {"pro": "test-pro", "flash": "test-flash"}
PRICES_YAML = """
as_of: 2026-10-21
currency: CNY
models:
  test-pro:   {input_per_m: 4, output_per_m: 16}
  test-flash: {input_per_m: 0.3, output_per_m: 1.2}
  test-embed: {input_per_m: 0.5, output_per_m: 0}
"""


# ---------------------------------------------------------------- stub server
class Stub:
    """OpenAI-compatible stub. `script` is a list of (status, content|None, usage|None);
    when it runs out, every request gets `default`."""

    def __init__(self):
        self.requests: list[dict] = []
        self.script: list[tuple] = []
        self.default = (200, '{"ok": true}', {"prompt_tokens": 100, "completion_tokens": 20})
        self.responder = None
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):  # GET /v1/models
                data = json.dumps({"object": "list", "data": [
                    {"id": m, "object": "model", "created": 0, "owned_by": "stub"}
                    for m in ("test-pro", "test-flash", "other")]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append(body)
                finish = "stop"
                if stub.script:
                    item = stub.script.pop(0)
                    status, content, usage = item[:3]
                    finish = item[3] if len(item) > 3 else "stop"   # optional 4th: finish_reason
                elif stub.responder is not None:  # computed reply from the request (rubric annotation tests)
                    status, content, usage = stub.responder(body)
                else:
                    status, content, usage = stub.default
                if status != 200:
                    out = {"error": {"message": f"stub {status}", "type": "x", "code": status}}
                else:
                    out = {"id": f"req-{len(stub.requests)}", "object": "chat.completion",
                           "created": 0, "model": body["model"],
                           "choices": [{"index": 0, "finish_reason": finish,
                                        "message": {"role": "assistant", "content": content}}]}
                    if usage is not None:
                        out["usage"] = {**usage, "total_tokens": sum(usage.values())}
                data = json.dumps(out).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


@pytest.fixture
def prices(tmp_path):
    p = tmp_path / "prices_test.yaml"
    p.write_text(PRICES_YAML, encoding="utf-8")
    return load_prices(p)


def make(tmp_path, prices, stub=None, attempt="a1", caps=None, **kw):
    led = Ledger(tmp_path / "task_ledger", attempt, prices, caps or Caps(), run_dir=tmp_path / attempt)
    cli = LLMClient(led, tmp_path / "task_ledger" / "cache", MODELS,
                    base_url=stub.url if stub else None, api_key="test-key" if stub else None,
                    backoff_s=0.0, **kw)
    return led, cli


MSG = [{"role": "system", "content": "Reply in JSON."}, {"role": "user", "content": "hello"}]


class Plan(BaseModel):
    family: str
    reason: str


# ---------------------------------------------------------------- acceptance
def test_no_api_call_outside_llm_py():
    """Only superagent/llm.py may import openai or speak to a model API; the package has no
    other HTTP client. scripts/ may download data and weights with urllib, never call a model."""
    offenders = []
    for p in REPO.rglob("*.py"):
        rel = p.relative_to(REPO).as_posix()
        if rel.startswith((".venv/", ".pytest_tmp/", "build/", "runs/")) or "/." in "/" + rel:
            continue
        if rel == "superagent/llm.py":
            continue
        s = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^\s*(import openai|from openai)", s, re.M):
            offenders.append((rel, "imports openai"))
        if re.search(r"chat\.completions|\.responses\.create|SA_LLM_API_KEY", s) and not rel.startswith("tests/"):
            offenders.append((rel, "model API reference"))
        if rel.startswith("superagent/") and re.search(
                r"^\s*(import|from)\s+(requests|httpx|httpx2|http\.client|aiohttp|urllib\.request|urllib3)\b", s, re.M):
            offenders.append((rel, "HTTP client"))
        if rel.startswith("tests/") and re.search(r"^\s*(import|from)\s+(requests|httpx|httpx2|aiohttp|urllib\.request)\b", s, re.M):
            offenders.append((rel, "HTTP client in tests"))
    assert offenders == []


def test_cost_exact_to_nine_decimals(tmp_path, prices, stub):
    stub.default = (200, '{"ok": 1}', {"prompt_tokens": 1234, "completion_tokens": 567})
    led, cli = make(tmp_path, prices, stub)
    cli.chat("pro", MSG)
    cli.chat("flash", MSG + [{"role": "user", "content": "again"}])
    ok = [r for r in read_jsonl(led.path) if r["status"] == "ok"]
    # 1234*4 + 567*16 = 14,008 per M ; 1234*0.3 + 567*1.2 = 1050.6 per M
    assert [r["cost_cny"] for r in ok] == ["0.014008000", "0.001050600"]
    assert ok[1]["cum_task_cny"] == "0.015058600"
    assert ledger_total(led.path) == Decimal("0.015058600")
    # rounding at the ninth decimal: 1 token at 0.3 per M = 0.0000003 exactly; 1/3 rounds half up
    assert fmt(Price(Decimal("0.3"), Decimal("1.2")).cost(1, 1)) == "0.000001500"
    assert fmt(Price(Decimal("1"), Decimal("0")).cost(1, 0)) == "0.000001000"
    assert fmt(Price(Decimal("0.0015"), Decimal("0")).cost(1, 0)) == "0.000000002"


def test_replay_makes_zero_requests(tmp_path, prices, stub, monkeypatch):
    led, cli = make(tmp_path, prices, stub)
    a = cli.chat("pro", MSG, purpose="planner")
    b = cli.chat("flash", [{"role": "user", "content": "x"}])
    n, total = len(stub.requests), ledger_total(led.path)
    assert n == 2
    # a fresh process: new ledger + client, no key, no URL in the environment
    monkeypatch.delenv("SA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SA_LLM_BASE_URL", raising=False)
    led2 = Ledger(tmp_path / "task_ledger", "a2", prices)
    cli2 = LLMClient(led2, tmp_path / "task_ledger" / "cache", MODELS, backoff_s=0.0)
    a2 = cli2.chat("pro", MSG, purpose="planner")
    b2 = cli2.chat("flash", [{"role": "user", "content": "x"}])
    assert (a2.text, b2.text) == (a.text, b.text) and a2.replay and b2.replay
    assert len(stub.requests) == n and cli2.requests_sent == 0 and cli2._client is None
    assert ledger_total(led2.path) == total
    rows = read_jsonl(led2.path)
    rep = [r for r in rows if r["status"] == "replay"]
    assert len(rep) == 2 and all(r["attempt"] == "a2" and r["cost_cny"] == "0.000000000" for r in rep)
    first_ok = [r for r in rows if r["status"] == "ok"][0]
    assert rep[0]["replay_of"] == first_ok["call_id"]


def test_call_crossing_task_cap_raises_before_sending(tmp_path, prices, stub):
    caps = Caps(task=Decimal("0.01"), attempt=Decimal("0.01"))
    led, cli = make(tmp_path, prices, stub, caps=caps)
    with pytest.raises(BudgetExceeded, match="cap"):
        cli.chat("pro", MSG, max_tokens=1000)  # 16 CNY/M x 1000 = 0.016 > 0.01
    assert stub.requests == [] and read_jsonl(led.path) == []
    cli.chat("flash", MSG, max_tokens=1000)  # 0.0012 worst case fits
    assert len(stub.requests) == 1


def test_attempt_cap_and_task_cap_span_attempts(tmp_path, prices, stub):
    stub.default = (200, "{}", {"prompt_tokens": 0, "completion_tokens": 1000})  # 0.016 on pro
    caps = Caps(task=Decimal("0.05"), attempt=Decimal("0.035"),
                switch_to_flash_at=Decimal("2"), stop_planner_at=Decimal("2"))  # caps only
    led, cli = make(tmp_path, prices, stub, caps=caps)
    for i in range(2):
        cli.chat("pro", [{"role": "user", "content": str(i)}], max_tokens=1000)
    with pytest.raises(BudgetExceeded, match="attempt cap"):  # 0.032 + 0.016+ > 0.035
        cli.chat("pro", [{"role": "user", "content": "2"}], max_tokens=1000)
    sent = len(stub.requests)
    # next attempt: attempt spend resets, task spend (0.032) carries over
    led2, cli2 = make(tmp_path, prices, stub, attempt="a2", caps=caps)
    assert led2.spent() == (Decimal("0.032"), Decimal("0"))
    with pytest.raises(BudgetExceeded, match="task cap"):  # 0.032 + 0.016+ > 0.05 ... at 0.048+
        cli2.chat("pro", [{"role": "user", "content": "3"}], max_tokens=1000)
        cli2.chat("pro", [{"role": "user", "content": "4"}], max_tokens=1000)
    assert len(stub.requests) == sent + 1  # the 4th is refused unsent


def test_attempt_cap_may_not_exceed_task_cap():
    with pytest.raises(ValueError):
        Caps.from_config({"budget": {"cny_cap_task": 10, "cny_cap_attempt": 12}})
    c = Caps.from_config({"budget": {"cny_cap_task": 17.0, "cny_cap_attempt": 12.0,
                                     "switch_to_flash_at": 0.75, "stop_planner_at": 0.90}})
    assert (c.task, c.attempt, c.switch_to_flash_at) == (Decimal("17.0"), Decimal("12.0"), Decimal("0.75"))


def test_env_caps_only_lower_the_config_caps(monkeypatch):
    cfg = {"budget": {"cny_cap_task": 18, "cny_cap_attempt": 16}}
    monkeypatch.setenv("SA_CNY_CAP_TASK", "2.5")
    c = Caps.from_config(cfg)
    assert (c.task, c.attempt) == (Decimal("2.5"), Decimal("2.5"))   # the attempt follows a lower task cap
    monkeypatch.setenv("SA_CNY_CAP_ATTEMPT", "1.5")
    assert Caps.from_config(cfg).attempt == Decimal("1.5")
    monkeypatch.setenv("SA_CNY_CAP_TASK", "40")                       # never raised above config
    monkeypatch.setenv("SA_CNY_CAP_ATTEMPT", "30")
    c = Caps.from_config(cfg)
    assert (c.task, c.attempt) == (Decimal("18"), Decimal("16"))
    monkeypatch.setenv("SA_CNY_CAP_TASK", "0")
    with pytest.raises(ValueError):
        Caps.from_config(cfg)


# ---------------------------------------------------------------- governor
def _spend(led: Ledger, model: str, completion_tokens: int):
    r = led.reserve(model, 0, completion_tokens, role="pro", purpose="seed")
    led.settle(r, ok=True, prompt_tokens=0, completion_tokens=completion_tokens, role="pro", purpose="seed")


def test_pro_switches_to_flash_at_75pct(tmp_path, prices, stub):
    caps = Caps(task=Decimal("1"), attempt=Decimal("1"))
    led, cli = make(tmp_path, prices, stub, caps=caps)
    cli.chat("pro", MSG)
    assert stub.requests[-1]["model"] == "test-pro"
    _spend(led, "test-pro", 47_000)  # 0.752 CNY -> past 75%
    assert led.fraction() >= Decimal("0.75")
    r = cli.chat("pro", [{"role": "user", "content": "new"}])
    assert stub.requests[-1]["model"] == "test-flash" and r.model == "test-flash"
    # a replay of the earlier pro call still hits the pro model's cache entry
    n = len(stub.requests)
    r2 = cli.chat("pro", MSG)
    assert r2.replay and r2.model == "test-pro" and len(stub.requests) == n


def test_planner_stops_at_90pct(tmp_path, prices, stub):
    caps = Caps(task=Decimal("1"), attempt=Decimal("1"))
    led, cli = make(tmp_path, prices, stub, caps=caps)
    cli.chat("flash", MSG, purpose="planner")  # cached for later
    _spend(led, "test-pro", 57_000)  # 0.912
    assert not led.planner_allowed()
    n = len(stub.requests)
    with pytest.raises(PlannerStopped):
        cli.chat("flash", [{"role": "user", "content": "plan more"}], purpose="planner")
    assert len(stub.requests) == n
    assert cli.chat("flash", MSG, purpose="planner").replay  # cached planner replies still served
    cli.chat("flash", [{"role": "user", "content": "schema"}], purpose="schema", max_tokens=100)
    assert len(stub.requests) == n + 1


def test_attempt_fraction_drives_governor(tmp_path, prices):
    caps = Caps(task=Decimal("10"), attempt=Decimal("1"))
    led = Ledger(tmp_path / "l", "a1", prices, caps)
    _spend(led, "test-pro", 50_000)  # 0.8 of attempt cap, 0.08 of task cap
    assert led.model_for("pro", MODELS) == "test-flash"
    assert Ledger(tmp_path / "l", "a2", prices, caps).model_for("pro", MODELS) == "test-pro"


# ---------------------------------------------------------------- failures, retries, crash
def test_retries_with_backoff_then_success(tmp_path, prices, stub):
    stub.script = [(503, None, None), (429, None, None)]
    led, cli = make(tmp_path, prices, stub)
    r = cli.chat("flash", MSG)
    assert r.text == '{"ok": true}' and len(stub.requests) == 3 and len(r.call_ids) == 3
    st = [x["status"] for x in read_jsonl(led.path) if x["status"] != "pending"]
    assert st == ["failed", "failed", "ok"]
    failed = [x for x in read_jsonl(led.path) if x["status"] == "failed"]
    assert all(x["cost_cny"] == "0.000000000" and "503" in failed[0]["error"] for x in failed)


def test_platform_extras_extra_body_think_strip_and_425(tmp_path, prices, stub):
    """extra_body reaches the request body; a 425 is retried; <think> blocks never reach callers or the cache."""
    stub.script = [(425, None, None), (200, '<think>\nlong musing\n</think>\n{"family": "gbm", "reason": "r"}', None)]
    led, cli = make(tmp_path, prices, stub,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    r = cli.chat("pro", MSG, schema=Plan)
    assert len(stub.requests) == 2 and r.parsed.family == "gbm" and r.text.startswith("{")
    assert all(b["chat_template_kwargs"] == {"enable_thinking": False} for b in stub.requests)
    rec = json.loads(next((tmp_path / "task_ledger" / "cache").glob("*.json")).read_text(encoding="utf-8"))
    assert "<think>" not in rec["text"]
    assert strip_think("<think>cut off at max_tokens") == "" and strip_think("plain") == "plain"


def test_config_extra_body_and_platform_profile():
    """config.yaml sends the platform's thinking switch; the deepseek profile uses platform ids priced officially."""
    import yaml
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["llm"]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    pr = load_prices(root / "prices.yaml")
    ds = cfg["llm"]["profiles"]["deepseek"]
    assert pr[ds["pro"]].official_id == "deepseek-v4-pro" and pr[ds["flash"]].official_id == "deepseek-flash"


def test_config_selects_deepseek_profile():
    """User decision 2026-11-18: DeepSeek-V4-Pro (pro) + DeepSeek-V4.1-Flash (flash); Qwen parked."""
    import yaml
    from superagent.llm import models_from_config
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["llm"]["profile"] == "deepseek"
    assert models_from_config(cfg) == {"pro": "DeepSeek-V4-Pro", "flash": "DeepSeek-V4.1-Flash"}


def test_non_retryable_error_and_exhausted_retries(tmp_path, prices, stub):
    stub.script = [(400, None, None)]
    led, cli = make(tmp_path, prices, stub)
    with pytest.raises(LLMError):
        cli.chat("flash", MSG)
    assert len(stub.requests) == 1
    stub.script = [(500, None, None)] * 10
    with pytest.raises(LLMError):
        cli.chat("flash", [{"role": "user", "content": "b"}])
    assert len(stub.requests) == 1 + 4  # 1 + max_retries(3)
    assert ledger_total(led.path) == 0


def test_missing_key_raises_without_ledger_line(tmp_path, prices, monkeypatch):
    monkeypatch.delenv("SA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SA_LLM_BASE_URL", raising=False)
    led, cli = make(tmp_path, prices, None)
    with pytest.raises(LLMError, match="SA_LLM_API_KEY"):
        cli.chat("flash", MSG)
    assert read_jsonl(led.path) == []


def test_unpriced_model_is_refused_before_sending(tmp_path, prices, stub):
    led = Ledger(tmp_path / "l", "a1", prices)
    cli = LLMClient(led, tmp_path / "c", {"pro": "nope", "flash": "test-flash"},
                    base_url=stub.url, api_key="k")
    with pytest.raises(UnpricedModel):
        cli.chat("pro", MSG)
    assert stub.requests == []


def test_missing_usage_charged_at_reserve(tmp_path, prices, stub):
    stub.script = [(200, "{}", None)]
    led, cli = make(tmp_path, prices, stub)
    cli.chat("flash", MSG, max_tokens=500)
    rows = read_jsonl(led.path)
    pend, ok = rows[0], rows[1]
    assert ok["usage_missing"] and ok["cost_cny"] == pend["reserved_cny"] != "0.000000000"


def test_crash_mid_request_counts_reserved_cost(tmp_path, prices):
    led = Ledger(tmp_path / "l", "a1", prices)
    r = led.reserve("test-pro", 1000, 1000, role="pro", purpose="planner")  # then "crash"
    assert r.reserved == Decimal("0.020000000")
    led2 = Ledger(tmp_path / "l", "a1", prices)
    assert led2.spent() == (Decimal("0.020000000"), Decimal("0.020000000"))
    assert ledger_total(led2.path) == Decimal("0.020000000")
    led.settle(r, ok=True, prompt_tokens=10, completion_tokens=10, role="pro", purpose="planner")
    assert ledger_total(led.path) == Decimal("0.000200000")


def test_local_embedding_tokens_at_api_price(tmp_path, prices):
    led = Ledger(tmp_path / "l", "a1", prices)
    assert fmt(led.log_local("test-embed", 2_000_000, purpose="embed")) == "1.000000000"
    assert ledger_total(led.path) == Decimal("1")


def test_experiments_jsonl(tmp_path, prices):
    led = Ledger(tmp_path / "l", "a1", prices, run_dir=tmp_path / "run")
    led.experiment({"exp_id": "e1", "family": "gbdt", "cv_mean": 0.7})
    rows = read_jsonl(tmp_path / "run" / "experiments.jsonl")
    assert rows[0]["exp_id"] == "e1" and rows[0]["attempt"] == "a1"


# ---------------------------------------------------------------- JSON output
def test_json_valid_fenced_and_mode(tmp_path, prices, stub):
    stub.script = [(200, 'Sure:\n```json\n{"family": "gbdt", "reason": "tabular"}\n```', None)]
    led, cli = make(tmp_path, prices, stub)
    r = cli.chat("pro", MSG, schema=Plan)
    assert r.parsed == Plan(family="gbdt", reason="tabular") and not r.skipped
    assert stub.requests[0]["response_format"] == {"type": "json_object"}
    assert extract_json('noise {"a": [1, 2]} tail') == {"a": [1, 2]}


def test_json_one_repair_on_flash_then_ok(tmp_path, prices, stub):
    stub.script = [(200, '{"family": "gbdt"}', {"prompt_tokens": 5, "completion_tokens": 5}),
                   (200, '{"family": "gbdt", "reason": "fixed"}', {"prompt_tokens": 5, "completion_tokens": 5})]
    led, cli = make(tmp_path, prices, stub)
    r = cli.chat("pro", MSG, schema=Plan, purpose="planner")
    assert r.parsed.reason == "fixed" and not r.skipped
    assert [q["model"] for q in stub.requests] == ["test-pro", "test-flash"]
    assert "failed validation" in stub.requests[1]["messages"][-1]["content"]
    assert "reason" in stub.requests[1]["messages"][-1]["content"]  # carries the error
    assert [x["purpose"] for x in read_jsonl(led.path) if x["status"] == "ok"] == ["planner", "planner:repair"]


def test_json_cut_at_max_tokens_repair_asks_shorter_without_the_cut_text(tmp_path, prices, stub):
    """K2 s50: a flash code reply ran into a literal-list loop and hit max_tokens twice ("Unterminated string").
    The repair after a cut-off reply must not resend the cut text; it asks for a shorter complete object."""
    cut = '{"family": "gbdt", "reason": "' + "aaaa " * 50
    stub.script = [(200, cut, {"prompt_tokens": 5, "completion_tokens": 64}, "length"),
                   (200, '{"family": "gbdt", "reason": "short"}', {"prompt_tokens": 5, "completion_tokens": 9})]
    led, cli = make(tmp_path, prices, stub)
    r = cli.chat("pro", MSG, schema=Plan, max_tokens=64)
    assert r.parsed.reason == "short" and not r.skipped
    last = stub.requests[1]["messages"]
    assert "cut off at the 64-token limit" in last[-1]["content"] and "SHORTER" in last[-1]["content"]
    assert all(cut not in (m.get("content") or "") for m in last)
    # cut off twice: a clear error, no third call
    stub.script = [(200, cut, None, "length"), (200, cut, None, "length")]
    led, cli = make(tmp_path, prices, stub, attempt="a2")
    r = cli.chat("pro", MSG + [{"role": "user", "content": "again"}], schema=Plan, max_tokens=64)
    assert r.skipped and "both replies cut off at max_tokens" in r.error and len(stub.requests) == 4


def test_json_invalid_twice_skips(tmp_path, prices, stub):
    stub.script = [(200, "not json", None), (200, '{"family": 3}', None)]
    led, cli = make(tmp_path, prices, stub)
    r = cli.chat("pro", MSG, schema=Plan)
    assert r.skipped and r.parsed is None and "validation failed twice" in r.error
    assert len(stub.requests) == 2  # exactly one repair
    # the skip replays identically with zero requests
    led2, cli2 = make(tmp_path, prices, None, attempt="a2")
    r2 = cli2.chat("pro", MSG, schema=Plan)
    assert r2.skipped and len(stub.requests) == 2 and cli2.requests_sent == 0


def test_cache_key_and_provenance(tmp_path, prices, stub):
    led, cli = make(tmp_path, prices, stub)
    cli.chat("flash", MSG, purpose="schema")
    k = cache_key("flash", "test-flash", MSG)
    assert k != cache_key("pro", "test-flash", MSG) != cache_key("flash", "test-pro", MSG)
    rec = json.loads((tmp_path / "task_ledger" / "cache" / f"{k}.json").read_text(encoding="utf-8"))
    assert rec["attempt"] == "a1" and rec["purpose"] == "schema" and rec["request_id"] == "req-1"
    assert rec["usage"] == {"prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": None}
    assert rec["finish_reason"] == "stop"


def test_real_prices_file_prices_every_profile_model():
    """Every model of every config profile has an official price dated on or before as_of."""
    import yaml
    prices = load_prices(REPO / "prices.yaml")
    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    profiles = cfg["llm"]["profiles"]
    assert {"deepseek", "qwen"} <= set(profiles)
    for name, pair in profiles.items():
        for role in ("pro", "flash"):
            assert pair[role] in prices, (name, role)
            off = prices[pair[role]].official_id  # a platform id maps to an official one
            assert off in prices and prices[off].official_id == off, (name, role)


TIERED_YAML = """
as_of: 2026-10-21
official:
  off-tiered:
    release_date: 2026-07-21
    tiers:
      - {max_input_tokens: 32000, input_per_m: 0.2, output_per_m: 0.8}
      - {max_input_tokens: 256000, input_per_m: 0.6, output_per_m: 2.4}
      - {max_input_tokens: null, input_per_m: 1.2, output_per_m: 4.8}
  off-flat: {release_date: 2026-08-13, input_per_m: 4.5, output_per_m: 13.5}
platform:
  plat/flat: {official: off-flat, input_per_m: 1, output_per_m: 2}
  plat/tiered: {official: off-tiered}
"""


def test_tiered_and_platform_prices(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text(TIERED_YAML, encoding="utf-8")
    pr = load_prices(p)
    t = pr["off-tiered"]
    assert t.cost(32000, 1000) == Decimal("0.007200000")          # lowest tier at the bound
    assert t.cost(32001, 1000) == Decimal("0.021600600")          # next tier above it
    assert t.cost(300000, 0) == Decimal("0.360000000")            # unbounded last tier
    # platform ids carry the official price (caps) and their own price (logged only)
    assert pr["plat/flat"].cost(1000, 1000) == pr["off-flat"].cost(1000, 1000)
    assert pr["plat/flat"].official_id == "off-flat" and pr["plat/flat"].platform.cost(10**6, 0) == 1
    assert pr["plat/tiered"].platform is None and pr["plat/tiered"].tiers == t.tiers


def test_price_file_rejects_late_release_and_unknown_official(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text("as_of: 2026-10-21\nofficial:\n  late: {release_date: 2026-11-16, input_per_m: 1, output_per_m: 1}\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="after the price date"):
        load_prices(p)
    p.write_text("official: {}\nplatform:\n  x: {official: nope}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has no price"):
        load_prices(p)


def test_platform_call_charged_at_official_price_with_platform_cost_logged(tmp_path, stub):
    p = tmp_path / "p.yaml"
    p.write_text(TIERED_YAML, encoding="utf-8")
    pr = load_prices(p)
    led = Ledger(tmp_path / "l", "a1", pr, Caps())
    cli = LLMClient(led, tmp_path / "l" / "cache", {"pro": "plat/flat", "flash": "plat/tiered"},
                    base_url=stub.url, api_key="k", backoff_s=0.0)
    stub.default = (200, '{"ok": true}', {"prompt_tokens": 1000, "completion_tokens": 1000})
    r = cli.chat("pro", MSG)
    assert r.finish_reason == "stop" and r.usage["prompt_tokens"] == 1000
    row = [x for x in read_jsonl(led.path) if x["status"] == "ok"][0]
    assert row["cost_cny"] == "0.018000000"           # official: 4.5 + 13.5 per M
    assert row["platform_cost_cny"] == "0.003000000"  # platform: 1 + 2 per M, logged only
    assert row["official_model"] == "off-flat"
    assert led.spent()[0] == Decimal("0.018")


def test_models_from_config_profiles_and_env(monkeypatch):
    from superagent.llm import models_from_config
    monkeypatch.delenv("SA_LLM_PROFILE", raising=False)
    cfg = {"llm": {"profile": "a", "profiles": {"a": {"pro": "pa", "flash": "fa"}, "b": {"pro": "pb", "flash": "fb"}},
                   "models": {"pro": None, "flash": None}}}
    assert models_from_config(cfg) == {"pro": "pa", "flash": "fa"}
    monkeypatch.setenv("SA_LLM_PROFILE", "b")
    assert models_from_config(cfg) == {"pro": "pb", "flash": "fb"}
    cfg["llm"]["models"] = {"pro": "x", "flash": "y"}          # explicit pair wins
    assert models_from_config(cfg) == {"pro": "x", "flash": "y"}
    cfg["llm"]["models"] = {}
    monkeypatch.setenv("SA_LLM_PROFILE", "zz")
    with pytest.raises(ValueError, match="not in config.yaml"):
        models_from_config(cfg)
    monkeypatch.delenv("SA_LLM_PROFILE")
    assert models_from_config({"llm": {"profile": None}}) == {"pro": None, "flash": None}


def test_list_models_is_free(tmp_path, prices, stub):
    led, cli = make(tmp_path, prices, stub)
    assert cli.list_models() == ["other", "test-flash", "test-pro"]
    assert not led.path.exists() or read_jsonl(led.path) == []


def test_api_key_from_env_then_file(tmp_path, monkeypatch):
    """Key: env var first, else the first non-blank line of the key file (BOM and whitespace stripped)."""
    from superagent.llm import KEY_FILE_ENV, api_key
    f = tmp_path / "api_key.txt"
    f.write_text("﻿  \n  sk-from-file  \nsecond line\n", encoding="utf-8")
    monkeypatch.setenv(KEY_FILE_ENV, str(f))
    assert api_key() == "sk-from-file"
    monkeypatch.setenv("SA_LLM_API_KEY", "sk-env")
    assert api_key() == "sk-env"
    monkeypatch.delenv("SA_LLM_API_KEY")
    monkeypatch.setenv(KEY_FILE_ENV, "")                      # disabled
    assert api_key() is None
    monkeypatch.setenv(KEY_FILE_ENV, str(tmp_path / "missing.txt"))
    assert api_key() is None
    f.write_text("\n \n", encoding="utf-8")                   # blank file
    monkeypatch.setenv(KEY_FILE_ENV, str(f))
    assert api_key() is None


def test_repo_key_file_settings_and_template(tmp_path, monkeypatch):
    """s79e: the repo-root api_key.txt (TA's own key) is used when no env var / SA_LLM_API_KEY_FILE is set; it can
    also set the base URL and an LLM-only proxy; the template's placeholder is not a key; env wins over the file."""
    import superagent.llm as L
    for v in ("SA_LLM_API_KEY", "SA_LLM_BASE_URL", "SA_LLM_PROXY", L.KEY_FILE_ENV):
        monkeypatch.delenv(v, raising=False)
    repo = tmp_path / "api_key.txt"
    monkeypatch.setattr(L, "REPO_KEY_FILE", repo)
    monkeypatch.setattr(L, "DEFAULT_KEY_FILE", tmp_path / "home_missing.txt")
    assert L.api_key() is None and L.setting("SA_LLM_BASE_URL") is None
    tpl = (Path(__file__).resolve().parents[1] / "api_key.example.txt").read_text(encoding="utf-8")
    repo.write_text(tpl, encoding="utf-8")
    assert L.api_key() is None                                     # unedited template: no key
    assert L.setting("SA_LLM_BASE_URL").startswith("https://") and L.setting("SA_LLM_PROXY") is None
    repo.write_text(tpl.replace(L.KEY_PLACEHOLDER, "sk-ta").replace("# SA_LLM_PROXY=", "SA_LLM_PROXY="),
                    encoding="utf-8")
    assert L.api_key() == "sk-ta" and L.setting("SA_LLM_PROXY") == "socks5://127.0.0.1:1080"
    monkeypatch.setenv("SA_LLM_API_KEY", "sk-env")
    monkeypatch.setenv("SA_LLM_PROXY", "http://127.0.0.1:9")
    assert L.api_key() == "sk-env" and L.setting("SA_LLM_PROXY") == "http://127.0.0.1:9"
    monkeypatch.setenv(L.KEY_FILE_ENV, "")                          # explicit "no file" also skips the repo file
    monkeypatch.delenv("SA_LLM_API_KEY")
    assert L.api_key() is None


def test_proxy_setting_builds_client(tmp_path, prices, monkeypatch):
    import superagent.llm as L
    monkeypatch.setenv("SA_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("SA_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("SA_LLM_PROXY", "http://127.0.0.1:8")      # an HTTP proxy needs no extra package
    c = L.LLMClient(Ledger(tmp_path / "l", "a1", prices),
                    tmp_path / "cache", MODELS)
    assert c._http() is not None


def test_build_llm_accepts_key_file(tmp_path, monkeypatch):
    from superagent.cli import build_llm
    from superagent.llm import KEY_FILE_ENV
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    monkeypatch.setenv("SA_LLM_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("SA_LEDGER_ROOT", str(tmp_path / "ledgers"))
    client, reason = build_llm(cfg, tmp_path / "task", tmp_path / "run", "a1")
    assert client is None and "key file" in reason
    f = tmp_path / "k.txt"
    f.write_text("sk-test", encoding="utf-8")
    monkeypatch.setenv(KEY_FILE_ENV, str(f))
    client, reason = build_llm(cfg, tmp_path / "task", tmp_path / "run", "a1")
    assert client is not None and reason is None


# ----------------------------------------------------------------------------- cross-process (audit 2026-11-23)

_RACE = r"""
import sys, time
from decimal import Decimal
from pathlib import Path
from superagent.ledger import BudgetExceeded, Caps, Ledger, load_prices
led_dir, prices_yaml, attempt, start = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
while time.time() < start:
    time.sleep(0.005)
led = Ledger(led_dir, attempt, load_prices(prices_yaml), Caps(task=Decimal("1.0"), attempt=Decimal("1.0")))
n = 0
for _ in range(8):
    try:
        led.reserve("test-pro", 10000, 10000, role="pro", purpose="race")   # 0.2 CNY each, never settled
        n += 1
    except BudgetExceeded:
        pass
print(n)
"""


def test_reservations_from_parallel_processes_respect_the_task_cap(tmp_path):
    """threading.Lock only guarded one process: four processes on one task ledger each saw only their own
    reservations and could book 4x the cap. The file lock + re-read makes the cap hold across processes."""
    import subprocess
    import sys
    import time
    p = tmp_path / "prices_test.yaml"
    p.write_text(PRICES_YAML, encoding="utf-8")
    start = time.time() + 3.0
    procs = [subprocess.Popen([sys.executable, "-c", _RACE, str(tmp_path / "led"), str(p), f"a{i}", str(start)],
                              cwd=str(REPO), stdout=subprocess.PIPE, text=True) for i in range(4)]
    booked = [int(pr.communicate(timeout=120)[0].strip()) for pr in procs]
    assert all(pr.returncode == 0 for pr in procs)
    assert sum(booked) == 5, booked                                # 5 x 0.2 = the 1.0 cap, never more
    assert ledger_total(tmp_path / "led" / "llm_calls.jsonl") == Decimal("1.000000000")


def test_ledger_sees_another_process_settle(tmp_path, prices):
    a = Ledger(tmp_path / "l", "a1", prices)
    b = Ledger(tmp_path / "l", "a2", prices)
    r = b.reserve("test-pro", 1000, 1000, role="pro", purpose="x")
    assert a.spent()[0] == r.reserved                             # b's open reservation counts for a
    b.settle(r, ok=True, prompt_tokens=1000, completion_tokens=0, role="pro", purpose="x")
    assert a.spent()[0] == Decimal("0.004000000") and a.spent()[1] == 0


def test_task_identity_follows_contents_not_folder_name(tmp_path, monkeypatch):
    from superagent.ledger import TASK_ID_ENV, task_identity
    monkeypatch.delenv(TASK_ID_ENV, raising=False)
    a = tmp_path / "x" / "task"
    a.mkdir(parents=True)
    (a / "train.csv").write_text("a,y\n1,0\n2,1\n", encoding="utf-8")
    (a / "_w").mkdir()
    (a / "_w" / "scratch.txt").write_text("work files do not count", encoding="utf-8")
    ida = task_identity(a)
    moved = tmp_path / "renamed_elsewhere"
    a.rename(moved)
    assert task_identity(moved) == ida                            # rename/move keeps the ledger
    other = tmp_path / "y" / "task"                               # same folder name, other data
    other.mkdir(parents=True)
    (other / "train.csv").write_text("a,y\n1,1\n2,0\n", encoding="utf-8")
    assert task_identity(other) != ida and ida.startswith("t-")
    monkeypatch.setenv(TASK_ID_ENV, "final coupon/run")
    assert task_identity(other) == "final_coupon_run"


def test_cache_replays_only_responses_from_the_same_code_version(tmp_path, prices, stub, monkeypatch):
    """Audit 2026-11-23: the cache key had no code provenance, so changed code could replay an answer to an
    old prompt version. Records carry `code_version`; another version (or none) is a miss, re-asked."""
    import superagent.llm as L
    led, cli = make(tmp_path, prices, stub)
    cli.chat("flash", MSG, purpose="schema")
    k = cache_key("flash", "test-flash", MSG)
    p = tmp_path / "task_ledger" / "cache" / f"{k}.json"
    assert json.loads(p.read_text(encoding="utf-8"))["code_version"] == L.code_version()
    assert cli.chat("flash", MSG, purpose="schema").replay and len(stub.requests) == 1
    rows = read_jsonl(tmp_path / "task_ledger" / "llm_calls.jsonl")
    rep = [r for r in rows if r["status"] == "replay"][-1]
    assert rep["code_version"] == L.code_version() and rep["replay_of_attempt"] == "a1" and rep["replay_of"]

    monkeypatch.setattr(L, "_CODE_VERSION", "c-someothercode")    # the agent's code changed
    res = cli.chat("flash", MSG, purpose="schema")
    assert not res.replay and len(stub.requests) == 2             # re-asked, then re-stamped
    assert json.loads(p.read_text(encoding="utf-8"))["code_version"] == "c-someothercode"
