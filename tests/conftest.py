"""Shared test guards.

The real `config.yaml` now names an LLM profile (deepseek, user 2026-11-18) and `SA_LLM_BASE_URL` is set at user
scope, so once `SA_LLM_API_KEY` is set any test that runs `hybrid+` on the real config would make billed calls.
Every test starts with the three LLM variables cleared and no key file; tests that need an LLM point them at a local stub
themselves (monkeypatch.setenv in the test body, which runs after this fixture). Subprocesses inherit the cleared env.
"""
from __future__ import annotations

import pytest

LLM_ENV = ("SA_LLM_API_KEY", "SA_LLM_BASE_URL", "SA_LLM_PROFILE",
           "SA_LLM_PROXY")   # s80: a set proxy sent stub (localhost) calls through the campus VPN tunnel
KEY_FILE_ENV = "SA_LLM_API_KEY_FILE"   # "" = no key file (the real one in ~/.superagent is never read by tests)


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    for name in LLM_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(KEY_FILE_ENV, "")


@pytest.fixture(autouse=True)
def _no_autobench(monkeypatch):
    """s89: `superagent run` benchmarks a machine without bench/hardware.json (hwbench.py, ~10 min); tests never do
    (a clean clone keeps the calibrated() skips below). test_hwbench.py turns it on with a stub benchmark."""
    monkeypatch.setenv("SA_AUTOBENCH", "0")


@pytest.fixture(autouse=True)
def _stops_count_at_once(monkeypatch, tmp_path_factory):
    """End-to-end tests script `stop` answers to end the search; the repo's hybrid+ guard (planner.min_stop_share,
    s77) would decline them in a 240-min budget. Every test reads a copy of config.yaml with the guard off
    (SA_CONFIG); the guard itself is pinned by test_planner and the repo value by test_repo_config_min_stop_share."""
    import os
    from pathlib import Path

    import yaml
    if os.environ.get("SA_CONFIG"):
        return
    repo = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(repo.read_text(encoding="utf-8")) or {}
    (cfg.setdefault("planner", {}))["min_stop_share"] = 0.0
    (cfg.setdefault("weights", {}))["auto_fetch"] = False   # s78j: tests never download weights (test_weights.py)
    alt = tmp_path_factory.getbasetemp() / "config_stops_at_once.yaml"
    if not alt.exists():
        alt.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("SA_CONFIG", str(alt))
    from superagent import menu
    if menu.CONFIG_YAML == repo:   # resolved at import: in-process readers (cli.load_config) see the copy too
        monkeypatch.setattr(menu, "CONFIG_YAML", alt)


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
