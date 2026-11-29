"""3.7 full verify + 3.5 watchdog (restart a dead run; resume without repeated stages or ledger lines)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import psutil
import pytest

from superagent import cli
from superagent import watchdog as W
from superagent.state import append_jsonl, atomic_write_json, read_jsonl
from conftest import calibrated
from test_llm_ledger import Stub
from test_planner import _reply
from test_search import _task


# ----------------------------------------------------------------------------- 3.7 verify

@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("verify")
    task, run = _task(root / "task", n_train=200, n_test=30), root / "run"
    assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "floor"]) == 0
    return run


@pytest.fixture
def run_copy(finished_run, tmp_path):
    dst = tmp_path / "run"
    shutil.copytree(finished_run, dst)
    return dst


def test_verify_ok_on_a_fresh_run_and_reports_no_llm(run_copy, capsys):
    assert json.loads((run_copy / "final" / "hashes.json").read_text(encoding="utf-8"))["predictions.csv"]
    problems, info = cli.verify_report(run_copy)
    assert problems == [] and info["exp_id"] == "floor" and info["ledger"]["used"] is False
    assert cli.main(["verify", str(run_copy)]) == 0
    assert "no LLM calls" in capsys.readouterr().out


def test_verify_fails_loudly_on_a_tampered_prediction_file(run_copy, capsys):
    pred = run_copy / "final" / "predictions.csv"
    df = pd.read_csv(pred)
    col = df.columns[1]
    other = {"pos": "neg", "neg": "pos"}
    df.loc[0, col] = other[df.loc[0, col]]           # one flipped label, still a well-formed file
    df.to_csv(pred, index=False)
    problems = cli.verify(run_copy)
    assert "changed after packaging: final/predictions.csv" in problems
    assert "standalone predict.py output differs from final/predictions.csv" in problems
    assert cli.main(["verify", str(run_copy)]) == 1
    err = capsys.readouterr().err
    assert "verify FAILED" in err and "predictions.csv" in err


def test_verify_catches_solution_changes_and_a_wrong_pick(run_copy):
    (run_copy / "final" / "solution" / "extra.txt").write_text("x", encoding="utf-8")
    meta_p = run_copy / "final" / "solution" / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["exp_id"] = "p07"
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    problems = cli.verify(run_copy)
    assert "added after packaging: final/solution/extra.txt" in problems
    assert "changed after packaging: final/solution/meta.json" in problems
    assert any("'p07' is not the selected one ('floor')" in p for p in problems)
    (run_copy / "final" / "hashes.json").unlink()
    assert "missing: final/hashes.json (package again)" in cli.verify(run_copy)


def _with_ledger(run, rows, exps=()):
    st_p = run / "state.json"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    led = run / "ledgers" / "llm_calls.jsonl"
    for r in rows:
        append_jsonl(led, r)
    for e in exps:
        append_jsonl(run / "experiments.jsonl", e)
    st["stages"]["search"]["result"]["llm"] = {"available": True, "reason": None, "ledger": str(led)}
    atomic_write_json(st_p, st)


def _row(cid, status, cost=None, key=None, attempt="a1", reserved="0.5"):
    r = {"call_id": cid, "status": status, "attempt": attempt, "cache_key": key}
    if status == "pending":
        r["reserved_cny"] = reserved
    else:
        r["cost_cny"] = cost or "0"
    return r


def test_verify_sums_the_ledger(run_copy):
    _with_ledger(run_copy, [_row("c1", "pending"), _row("c1", "ok", "0.012000000", "k1"),
                            _row("c2", "pending"), _row("c2", "ok", "0.030000000", "k2"),
                            _row("c3", "replay", key="k1"),
                            _row("c4", "pending", attempt="a2", reserved="0.100000000")])   # orphan (crash)
    problems, info = cli.verify_report(run_copy)
    assert problems == []
    led = info["ledger"]
    assert led["total_cny"] == "0.142000000" and led["orphaned_pending"] == 1
    assert led["per_attempt"] == {"a1": "0.042000000", "a2": "0.100000000"}


def test_verify_flags_duplicate_double_billed_and_over_cap_ledgers(run_copy):
    _with_ledger(run_copy, [_row("c1", "ok", "0.01", "k1"), _row("c1", "ok", "0.01", "k1"),
                            _row("c2", "ok", "16.5", "k2")],   # over the ¥16 attempt cap, under the ¥18 task cap
                 exps=[{"exp_id": "p01"}, {"exp_id": "p01"}])
    problems = cli.verify(run_copy)
    assert any("duplicated lines" in p for p in problems)
    assert any("billed the same request 2 times" in p for p in problems)
    assert any("attempt cap" in p for p in problems)
    assert any("experiments.jsonl has duplicate lines for ['p01']" in p for p in problems)


# ----------------------------------------------------------------------------- 3.5 watchdog, units

def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _watched(tmp_path, *, hb=None, finished=False):
    run = tmp_path / "run"
    run.mkdir(parents=True)
    atomic_write_json(run / "watch.json", {"cmd": ["x"], "cwd": str(tmp_path), "max_restarts": 3, "restarts": [],
                                           "schedule": None, "created": time.time() - 3600})
    ev = [{"event": "start"}] + ([{"event": "finished"}] if finished else [])
    atomic_write_json(run / "state.json", {"stages": {}, "events": ev})
    if hb is not None:
        atomic_write_json(run / "heartbeat.json", hb)
    return run


def test_heartbeat_thread_and_run_lock(tmp_path):
    hb = W.Heartbeat(tmp_path, interval=0.05).start()
    first = json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))["ts"]
    time.sleep(0.3)
    assert json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))["ts"] > first
    W.run_lock(tmp_path)                                  # our own heartbeat never blocks us
    hb.stop("finished")
    assert json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))["status"] == "finished"
    atomic_write_json(tmp_path / "heartbeat.json", {"pid": os.getppid(), "ts": time.time(), "status": "running"})
    with pytest.raises(W.AlreadyRunning):
        W.run_lock(tmp_path)
    assert cli.main(["run", str(tmp_path / "nope"), "--out", str(tmp_path)]) == 1   # refused before any stage
    assert not (tmp_path / "state.json").exists()


def test_check_states_and_the_restart_cap(tmp_path):
    spawned = []

    def fake_spawn(cmd, cwd, log):
        spawned.append(cmd)
        return _dead_pid()

    assert W.check(tmp_path / "none")["action"] == "no_run"
    fin = _watched(tmp_path / "a", finished=True)
    assert W.check(fin, spawn=fake_spawn)["action"] == "finished"
    live = _watched(tmp_path / "b", hb={"pid": os.getpid(), "ts": time.time(), "status": "running"})
    assert W.check(live, spawn=fake_spawn)["action"] == "alive"
    assert W.check(live, spawn=fake_spawn, now=time.time() + 600)["action"] == "restarted"   # stale heartbeat
    spawned.clear()

    dead = _watched(tmp_path / "c", hb={"pid": _dead_pid(), "ts": time.time(), "status": "running"})
    acts = [W.check(dead, spawn=fake_spawn) for _ in range(5)]
    assert [a["action"] for a in acts] == ["restarted"] * 3 + ["gave_up"] * 2
    assert "gone" in acts[0]["reason"] and len(spawned) == 3
    w = json.loads((dead / "watch.json").read_text(encoding="utf-8"))
    assert len(w["restarts"]) == 3 and w["gave_up"] is True
    log = (dead / "watchdog.log").read_text(encoding="utf-8")
    assert log.count("restart ") == 3 and log.count("giving up") == 1   # gave_up logged once

    failed = _watched(tmp_path / "d", hb={"pid": os.getpid(), "ts": time.time(), "status": "failed"})
    assert W.check(failed, spawn=fake_spawn)["reason"] == "heartbeat status failed"


def test_check_waits_for_a_fresh_restart_to_write_its_heartbeat(tmp_path):
    run = _watched(tmp_path, hb={"pid": _dead_pid(), "ts": time.time() - 30, "status": "running"})
    w = json.loads((run / "watch.json").read_text(encoding="utf-8"))
    w["restarts"] = [{"ts": time.time(), "pid": os.getpid()}]
    atomic_write_json(run / "watch.json", w)
    assert W.check(run, spawn=lambda *a: pytest.fail("must not spawn"))["action"] == "alive"


def test_manual_start_resets_restarts_but_a_watchdog_restart_keeps_them(tmp_path, monkeypatch):
    run = _watched(tmp_path)
    w = json.loads((run / "watch.json").read_text(encoding="utf-8"))
    w["restarts"] = [{"ts": 1, "pid": 1}]
    atomic_write_json(run / "watch.json", w)
    monkeypatch.setenv(W.RESTART_ENV, "1")
    assert len(W.write_watch(run, ["a"], "c", schedule=False)["restarts"]) == 1
    monkeypatch.delenv(W.RESTART_ENV)
    assert W.write_watch(run, ["a"], "c", schedule=False)["restarts"] == []


@pytest.mark.skipif(os.name != "nt", reason="Task Scheduler entry")
def test_schedule_install_and_uninstall(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    name = W.install(run, str(tmp_path))
    try:
        q = subprocess.run(["schtasks", "/query", "/tn", name], capture_output=True, text=True)
        assert q.returncode == 0
        assert "superagent" in (run / "watchdog.cmd").read_text(encoding="utf-8")
    finally:
        assert W.uninstall(run, name)
    assert subprocess.run(["schtasks", "/query", "/tn", name], capture_output=True).returncode != 0


# ----------------------------------------------------------------------------- 3.5 acceptance

WRAPPER = r'''
import sys
from pathlib import Path
sys.path.insert(0, __REPO__)  # this test's code tree, not the venv's editable install (another checkout)
import superagent.cli as cli
import superagent.menu as M
ROOT = Path(sys.argv.pop(1))
M.ROOT = ROOT
cfg = cli.load_config()
cfg["llm"]["models"] = {"pro": "test-pro", "flash": "test-flash"}
cli.load_config = lambda: cfg
cli.RESTART_PREFIX = [sys.executable, __file__, str(ROOT)]
if __name__ == "__main__":
    sys.exit(cli.main(sys.argv[1:]))
'''
PRICES = "as_of: 2026-10-21\ncurrency: CNY\nmodels:\n  test-pro: {input_per_m: 4, output_per_m: 16}\n" \
         "  test-flash: {input_per_m: 0.3, output_per_m: 1.2}\n"
SLOW = {"family": "gbdt", "n_estimators": 3000, "num_leaves": 31, "learning_rate": 0.003}


def _wait(cond, timeout, what):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.1)
    pytest.fail(f"timed out waiting for {what}")


@pytest.mark.skipif(not calibrated("gbdt_lightgbm"),
                    reason="the slow gbdt in flight needs bench/hardware.json rates (minutes=None on a clean clone)")
def test_killed_run_is_restarted_by_the_watchdog_without_repeats(tmp_path, monkeypatch):
    stub = Stub()
    opening = (200, json.dumps({"hypotheses": []}), {"prompt_tokens": 100, "completion_tokens": 10})  # analyst
    parse = (200, json.dumps({"metric": "accuracy", "target": "label", "column_names": None}),
             {"prompt_tokens": 100, "completion_tokens": 10})                                   # 2.3 parse check
    schema = (200, json.dumps({"names_meaningful": True, "ops": []}),
              {"prompt_tokens": 100, "completion_tokens": 10})                                  # 2.8: no ops
    stub.script = [parse, schema, opening, _reply(config=SLOW, gain=0.3), _reply("stop")]
    stub.default = _reply("stop")
    try:
        root = tmp_path / "root"
        root.mkdir()
        (root / "prices.yaml").write_text(PRICES, encoding="utf-8")
        wrapper = tmp_path / "wrap.py"
        wrapper.write_text(WRAPPER.replace("__REPO__", repr(str(Path(__file__).resolve().parents[1]))),
                           encoding="utf-8")
        monkeypatch.setenv("SA_LLM_BASE_URL", stub.url)
        monkeypatch.setenv("SA_LLM_API_KEY", "k")
        monkeypatch.setenv("SA_LEDGER_ROOT", str(tmp_path / "ledgers"))
        monkeypatch.delenv(W.RESTART_ENV, raising=False)
        task, run = _task(tmp_path / "task", n_train=400), tmp_path / "run"
        with open(tmp_path / "first.log", "wb") as log:
            proc = subprocess.Popen([sys.executable, str(wrapper), str(root), "run", str(task), "--out", str(run),
                                     "--timeout-min", "10", "--strategy", "hybrid+"],
                                    stdout=log, stderr=subprocess.STDOUT, cwd=str(tmp_path))
        # kill it while the planner's first experiment runs
        _wait(lambda: (run / "exps" / "p01" / "worker.pid").exists() or proc.poll() is not None, 300,
              "the first planner experiment")
        assert proc.poll() is None, (tmp_path / "first.log").read_text(encoding="utf-8", errors="replace")[-2000:]
        time.sleep(1.0)
        assert not (run / "exps" / "p01" / "result.json").exists()
        parent = psutil.Process(proc.pid)
        killed = parent.children(recursive=True) + [parent]
        for p in killed:
            p.kill()
        proc.wait(timeout=30)
        # TerminateProcess is asynchronous, and on Windows proc.pid is the venv launcher: the interpreter that wrote
        # heartbeat.json is its child, which proc.wait() does not cover. Wait until every killed process is gone,
        # or W.check below can still see the heartbeat pid alive (gpu2 flake S65/S68: 'alive' != 'restarted').
        _, still = psutil.wait_procs(killed, timeout=30)
        assert not still, f"processes still alive after kill: {[p.pid for p in still]}"
        requests_before = len(stub.requests)
        assert requests_before == 5                       # parse check + schema + analyst + round 1 (two slots)

        st = json.loads((run / "state.json").read_text(encoding="utf-8"))
        assert st["stages"]["search"]["status"] == "running"
        act = W.check(run)
        assert act["action"] == "restarted" and "gone" in act["reason"]
        assert W.check(run)["action"] == "alive"          # second check while the restart runs: no new spawn
        _wait(lambda: W._finished(run), 400, "the restarted run to finish")
        assert W.check(run)["action"] == "finished"

        st = json.loads((run / "state.json").read_text(encoding="utf-8"))
        assert st["attempts"] == 2
        runs = st["stage_runs"]
        assert runs.pop("search") == 2 and set(runs.values()) == {1}, runs   # only the stage in flight re-ran
        assert len(runs) == 9   # s78j: + the weights stage, which also ran once
        assert len(json.loads((run / "watch.json").read_text(encoding="utf-8"))["restarts"]) == 1
        # round 1 was decided before the kill: the restart finished it without asking the LLM again
        assert len(stub.requests) == requests_before + 3   # round 2 (two stops) + the report; no analyst again
        hyps = read_jsonl(run / "hypotheses.jsonl")
        assert [h["status"] for h in hyps if h["id"] == "h01"].count("open") == 1
        assert len([h for h in hyps if h["id"] == "h01" and h["status"] != "open"]) == 1
        assert [e["exp_id"] for e in read_jsonl(run / "experiments.jsonl")] == ["p01"]
        led = read_jsonl(next((tmp_path / "ledgers").glob("t-*/llm_calls.jsonl")))
        ids = [(r["call_id"], r["status"]) for r in led]
        assert len(ids) == len(set(ids)) and sum(r["status"] == "ok" for r in led) == 8  # parse, schema, analyst, 2 x 2 planner, report
        problems, info = cli.verify_report(run)
        assert problems == [] and info["ledger"]["lines"] == 16 and info["ledger"]["orphaned_pending"] == 0
        assert "restart 1/3" in (run / "watchdog.log").read_text(encoding="utf-8")
    finally:
        stub.close()


def test_atomic_write_retries_a_briefly_locked_target(tmp_path, monkeypatch):
    """Windows: a reader holding state.json open makes os.replace fail for a moment (S19 coupon run)."""
    import os

    from superagent import state as S
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) <= 2:
            raise PermissionError(5, "Access is denied")
        real(a, b)
    monkeypatch.setattr(S.os, "replace", flaky)
    S.atomic_write_json(tmp_path / "state.json", {"ok": 1})
    assert len(calls) == 3 and json.loads((tmp_path / "state.json").read_text(encoding="utf-8")) == {"ok": 1}
    calls.clear()
    monkeypatch.setattr(S.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError(5, "denied")))
    with pytest.raises(PermissionError):
        S.atomic_write_json(tmp_path / "other.json", {})


def test_restart_restores_the_runs_settings_but_never_the_key(tmp_path, monkeypatch):
    """s83: a cron restart starts in a fresh environment and lost SA_LLM_BASE_URL (the run went on without the LLM)."""
    monkeypatch.setenv("SA_LLM_BASE_URL", "https://example.invalid/api")
    monkeypatch.setenv("SA_LLM_PROXY", "socks5://127.0.0.1:1080")
    monkeypatch.setenv("SA_LLM_API_KEY", "secret-should-not-be-stored")
    monkeypatch.delenv(W.RESTART_ENV, raising=False)
    run = tmp_path / "r"
    run.mkdir()
    W.write_watch(run, ["python", "-m", "superagent", "run"], str(tmp_path), schedule=False)
    w = json.loads((run / "watch.json").read_text(encoding="utf-8"))
    assert w["env"]["SA_LLM_BASE_URL"] == "https://example.invalid/api" and "SA_LLM_API_KEY" not in w["env"]
    assert "secret-should-not-be-stored" not in (run / "watch.json").read_text(encoding="utf-8")
    (run / "heartbeat.json").write_text(json.dumps({"pid": _dead_pid(), "ts": time.time(), "status": "running"}),
                                        encoding="utf-8")
    monkeypatch.delenv("SA_LLM_BASE_URL")          # the scheduler's fresh environment
    monkeypatch.delenv("SA_LLM_PROXY")
    seen = {}

    def fake_spawn(cmd, cwd, log):
        seen.update({k: os.environ.get(k) for k in ("SA_LLM_BASE_URL", "SA_LLM_PROXY")})
        return _dead_pid()

    assert W.check(run, spawn=fake_spawn)["action"] == "restarted"
    assert seen == {"SA_LLM_BASE_URL": "https://example.invalid/api", "SA_LLM_PROXY": "socks5://127.0.0.1:1080"}
    # a watchdog restart rewriting watch.json keeps the recorded settings
    monkeypatch.setenv(W.RESTART_ENV, "1")
    monkeypatch.delenv("SA_LLM_BASE_URL")
    W.write_watch(run, ["python"], str(tmp_path), schedule=False)
    assert json.loads((run / "watch.json").read_text(encoding="utf-8"))["env"]["SA_LLM_BASE_URL"].startswith("https")
