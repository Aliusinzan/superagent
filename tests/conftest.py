"""Shared test guards.

The real `config.yaml` now names an LLM profile (deepseek, user 2026-11-18) and `SA_LLM_BASE_URL` is set at user
scope, so once `SA_LLM_API_KEY` is set any test that runs `hybrid+` on the real config would make billed calls.
Every test starts with the three LLM variables cleared and no key file; tests that need an LLM point them at a local stub
themselves (monkeypatch.setenv in the test body, which runs after this fixture). Subprocesses inherit the cleared env.
"""
from __future__ import annotations

import pytest

LLM_ENV = ("SA_LLM_API_KEY", "SA_LLM_BASE_URL", "SA_LLM_PROFILE")
KEY_FILE_ENV = "SA_LLM_API_KEY_FILE"   # "" = no key file (the real one in ~/.superagent is never read by tests)


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    for name in LLM_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(KEY_FILE_ENV, "")
