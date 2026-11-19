"""RUN_1 FAULT-1: a live smoke must reach the endpoint in pass 1, whatever earlier smokes left on disk."""
import importlib.util
import json
from pathlib import Path

import pytest

from superagent.ledger import Caps, Ledger, load_prices
from superagent.llm import LLMClient
from test_llm_ledger import PRICES_YAML, Stub

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"pro": "test-pro", "flash": "test-flash"}
CFG = {"llm": {"base_url_env": "SA_LLM_BASE_URL", "api_key_env": "SA_LLM_API_KEY"}}
PING_OK = (200, json.dumps({"ok": True, "answer": 391, "model_family": "stub"}),
           {"prompt_tokens": 50, "completion_tokens": 20})


@pytest.fixture
def smoke(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("llm_smoke_under_test", ROOT / "scripts" / "llm_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    ids = iter(f"run{i}" for i in range(100))
    monkeypatch.setattr(mod, "run_id", lambda: next(ids))
    s = Stub()
    s.default = PING_OK
    monkeypatch.setenv("SA_LLM_BASE_URL", s.url)
    monkeypatch.setenv("SA_LLM_API_KEY", "k")
    p = tmp_path / "prices.yaml"
    p.write_text(PRICES_YAML, encoding="utf-8")
    yield mod, s, load_prices(p)
    s.close()


def test_repeat_smoke_reaches_endpoint_every_time(smoke, tmp_path, capsys):
    mod, stub, prices = smoke
    assert mod.cmd_live(CFG, prices, MODELS, "prof", 100) == 0
    assert len(stub.requests) == 2                      # pass 1 live, pass 2 cached
    assert mod.cmd_live(CFG, prices, MODELS, "prof", 100) == 0
    assert len(stub.requests) == 4                      # the repeat smoke went to the endpoint again
    s = json.loads((tmp_path / "runs" / "llm_smoke" / "prof" / "summary.json").read_text(encoding="utf-8"))
    assert s["run_id"] == "run1" and s["ok"]
    assert [c["replay"] for c in s["calls"]] == [False, False, True, True]


def test_smoke_refuses_a_seeded_cache(smoke, tmp_path):
    mod, stub, prices = smoke
    cache = tmp_path / "runs" / "llm_smoke" / "prof" / "run0" / "ledger" / "cache"
    cache.mkdir(parents=True)
    (cache / "stale.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        mod.cmd_live(CFG, prices, MODELS, "prof", 100)
    assert stub.requests == []


def test_smoke_fails_when_pass_1_replays(smoke, tmp_path, monkeypatch, capsys):
    mod, stub, prices = smoke
    assert mod.cmd_live(CFG, prices, MODELS, "prof", 100) == 0   # warms runs/llm_smoke/prof/run0 cache
    d = tmp_path / "runs" / "llm_smoke" / "prof" / "run0"
    warm = LLMClient(Ledger(d / "ledger", "smoke", prices, Caps(), run_dir=d), d / "ledger" / "cache", MODELS)
    monkeypatch.setattr(mod, "client_for", lambda *a, **k: warm)
    capsys.readouterr()
    assert mod.cmd_live(CFG, prices, MODELS, "prof", 100) == 1
    out = capsys.readouterr().out
    assert "pass 1 must reach the endpoint" in out and "PROBLEMS" in out
    assert len(stub.requests) == 2                                 # nothing new was sent
