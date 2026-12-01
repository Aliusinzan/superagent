"""s89: `superagent run` benchmarks a machine whose bench/hardware.json is missing, foreign or incomplete
(superagent/hwbench.py). The real benchmark is replaced by a stub script; no weights are fetched."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from superagent import hwbench as H

GPU = {"cuda": True, "gpu_name": "NVIDIA GeForce RTX 4090"}
CPU = {"cuda": False, "gpu_name": None}
RATES = {"finetune_text": {"sec_per_unit": 1e-4}, "embed_text": {"sec_per_unit": 1e-5}}


def _hw(path: Path, ident: dict, families: dict | None = None, guard=21.0) -> Path:
    path.write_text(json.dumps({**ident, "hostname": "box", "vram_guard_gb": guard if ident["cuda"] else None,
                                "families": RATES if families is None else families}), encoding="utf-8")
    return path


def test_needs_bench_reasons(tmp_path):
    p = tmp_path / "hardware.json"
    assert "no bench/hardware.json" in H.needs_bench(p, GPU)
    p.write_text("{not json", encoding="utf-8")
    assert "unreadable" in H.needs_bench(p, GPU)
    _hw(p, {"cuda": True, "gpu_name": "NVIDIA GeForce RTX 3060"})
    assert "another machine" in H.needs_bench(p, GPU)
    _hw(p, CPU)
    assert "another machine" in H.needs_bench(p, GPU)       # a CPU profile on a GPU machine
    _hw(p, GPU, families={"linear": {"sec_per_unit": 1.0}})
    assert "no measured rate" in H.needs_bench(p, GPU)        # the s89 case: no fine-tune rate -> est None
    _hw(p, GPU)
    assert H.needs_bench(p, GPU) is None
    _hw(p, CPU, families={})
    assert H.needs_bench(p, CPU) is None                      # CPU machines need no GPU rates


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """A stub benchmark that writes a profile for GPU (or fails, per env STUB_FAIL), and no weight fetch."""
    script = tmp_path / "stub_bench.py"
    script.write_text(
        "import json, os, sys\n"
        "out = sys.argv[sys.argv.index('--out') + 1]\n"
        "if os.environ.get('STUB_FAIL'):\n"
        "    open(out, 'w').write('{broken'); sys.exit(3)\n"
        f"json.dump({{**{GPU!r}, 'hostname': 'box', 'vram_guard_gb': 21.0, 'families': {RATES!r}}}, open(out, 'w'))\n",
        encoding="utf-8")
    monkeypatch.setattr(H, "BENCH", script)
    monkeypatch.setattr(H, "here", lambda: dict(GPU))
    from superagent import weights as W
    monkeypatch.setattr(W, "ensure", lambda models, cfg, budget_min, log=print: {"missing_after": []})
    monkeypatch.setenv("SA_AUTOBENCH", "1")
    return script


def test_missing_profile_is_benchmarked(tmp_path, stub):
    hw, run = tmp_path / "hardware.json", tmp_path / "run"
    logs: list[str] = []
    rec = H.ensure(run, {}, hw_path=hw, log=logs.append)
    assert rec["ran"] and rec["ok"] and rec["exit"] == 0 and rec["vram_guard_gb"] == 21.0
    assert H.needs_bench(hw, GPU) is None
    assert json.loads((run / H.CHECK_FILE).read_text(encoding="utf-8"))["ok"] is True
    assert any("benchmarking this machine" in m for m in logs)
    # second run on the same machine: nothing to do
    rec2 = H.ensure(tmp_path / "run2", {}, hw_path=hw, log=logs.append)
    assert rec2["ok"] and not rec2["ran"]


def test_foreign_profile_is_replaced_and_backed_up(tmp_path, stub):
    hw = _hw(tmp_path / "hardware.json", {"cuda": True, "gpu_name": "NVIDIA GeForce RTX 3060"}, guard=9.5)
    rec = H.ensure(tmp_path / "run", {}, hw_path=hw, log=lambda m: None)
    assert rec["ok"] and "another machine" in rec["reason"]
    assert json.loads(Path(rec["backup"]).read_text(encoding="utf-8"))["vram_guard_gb"] == 9.5
    assert json.loads(hw.read_text(encoding="utf-8"))["vram_guard_gb"] == 21.0


def test_failed_benchmark_restores_the_previous_file_and_does_not_raise(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("STUB_FAIL", "1")
    hw = _hw(tmp_path / "hardware.json", GPU, families={})
    before = hw.read_text(encoding="utf-8")
    logs: list[str] = []
    rec = H.ensure(tmp_path / "run", {}, hw_path=hw, log=logs.append)
    assert rec["ran"] and not rec["ok"] and rec["exit"] == 3
    assert hw.read_text(encoding="utf-8") == before
    assert any("WARNING" in m for m in logs)
    # no previous file: the broken output is removed (menu falls back) instead of left half-written
    hw2 = tmp_path / "fresh.json"
    rec2 = H.ensure(tmp_path / "run2", {}, hw_path=hw2, log=lambda m: None)
    assert not rec2["ok"] and not hw2.exists()


def test_resumed_run_does_not_benchmark_twice(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("STUB_FAIL", "1")
    hw, run = tmp_path / "hardware.json", tmp_path / "run"
    assert H.ensure(run, {}, hw_path=hw, log=lambda m: None)["ran"]
    rec = H.ensure(run, {}, hw_path=hw, log=lambda m: None)
    assert not rec["ran"] and "already benchmarked" in rec["skipped"]


@pytest.mark.parametrize("how", ["env", "config"])
def test_off_switch_reports_only(tmp_path, stub, monkeypatch, how):
    cfg = {}
    if how == "env":
        monkeypatch.setenv("SA_AUTOBENCH", "0")
    else:
        cfg = {"hardware": {"auto_bench": False}}
    hw = tmp_path / "hardware.json"
    logs: list[str] = []
    rec = H.ensure(tmp_path / "run", cfg, hw_path=hw, log=logs.append)
    assert not rec["ran"] and "auto-bench off" in rec["skipped"] and not hw.exists()
    assert any("WARNING" in m for m in logs)


def test_cli_run_checks_hardware_before_the_run(tmp_path, monkeypatch):
    """_main_run calls the check before the run starts (here: off by the test env, so it only reports)."""
    from superagent import cli
    seen = []
    monkeypatch.setattr(H, "ensure", lambda run_dir, cfg, log=print: seen.append(Path(run_dir)) or {})
    monkeypatch.setattr(cli, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop after the check")))
    assert cli.main(["run", str(tmp_path / "task"), "--out", str(tmp_path / "run")]) == 1
    assert seen == [(tmp_path / "run").resolve()]


def test_bench_script_is_the_real_one():
    assert H.BENCH.name == "day1_benchmark.py" and H.BENCH.exists()
    assert H.REF_MODELS == tuple(m for m, _ in __import__("bench.day1_benchmark", fromlist=["REF_EMBED"])
                                 .REF_EMBED.values())
