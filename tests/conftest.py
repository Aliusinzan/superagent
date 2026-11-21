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


def calibrated(*keys: str) -> bool:
    """True when bench/hardware.json carries day-1 measured rates for every family key given.

    A fresh clone has no bench/hardware.json (gitignored, machine-local; written by bench/day1_benchmark.py).
    menu.load_hardware() then returns its fallback with families={} (menu.py:520-537), estimate() finds no
    "sec_per_unit" rate for a family (menu.py:834-837 for gbdt, menu.py:936 for the unit_key families) and
    returns minutes=None by design (menu.py:938). Tests whose asserted numbers derive from the measured
    rates skip on an unbenchmarked machine, so the clean-clone nightly is green by design. The check
    mirrors estimate()'s own per-family lookups, not a looser "families is non-empty"; a test that consumes
    an estimate in-process should instead skip at the point of use on minutes is None (tightest).
    """
    from superagent.menu import load_hardware
    fam = load_hardware().get("families") or {}
    return all("sec_per_unit" in (fam.get(k) or {}) for k in keys)
