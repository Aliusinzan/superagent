"""Fault suite (spec section 7, "The fault suite"): inject one fault per case into a real `superagent run` and check
the outcome the spec names.

    python -m faults.suite --cases 7,8,9,10,12 --out runs/faults [--mode quick|full]

Each case builds its own synthetic task, runs the CLI in a subprocess (through a small wrapper that points the LLM
roles at a local stub API with test prices; nothing leaves the machine) and writes <out>/<case>/result.json:
{case, name, passed, outcome, checks: {check: bool}, notes, minutes}. <out>/summary.json lists every case.

Passing outcomes: "recovery" (a valid prediction file that `verify` accepts, plus a log line naming what happened)
or, for case 12 only, "acceptable failure" (stops at minute 0 with a clear message and no partial output).

Modes: `quick` (pytest, tests/test_faults.py: small tasks, short outage, no CatBoost rungs) and `full` (gpu2 at a
gate: the spec's 10-minute outage, larger tasks, the full ladder).

Cases built so far: 7 (API 5xx outage), 8 (key revoked mid-run), 9 (process killed mid-experiment, watchdog
restart), 10 (forced GPU out-of-memory), 12 (unknown metric). Case 9 kills the run during a planner experiment:
fine-tuning families are not built, so there is no fine-tune to kill.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from faults.stub import StubAPI, proposal  # noqa: E402
from superagent.llm import API_KEY_ENV, BASE_URL_ENV  # noqa: E402  (env names; the stub is loopback)

MODES = {
    "quick": {"outage_s": 20, "outage_retry_min": 0.25, "budget_min": 8, "n_train": 400, "n_test": 50,
              "img_per_class": 16, "no_catboost": True, "timeout_min": 10},
    "full": {"outage_s": 600, "outage_retry_min": 5, "budget_min": 30, "n_train": 3000, "n_test": 300,
             "img_per_class": 60, "no_catboost": False, "timeout_min": 20},
}
PRICES = ("as_of: 2026-10-21\ncurrency: CNY\nmodels:\n  fault-pro: {input_per_m: 4, output_per_m: 16}\n"
          "  fault-flash: {input_per_m: 0.3, output_per_m: 1.2}\n")
GBDT = {"family": "gbdt", "n_estimators": 120, "num_leaves": 13, "learning_rate": 0.07}
LINEAR = {"family": "linear", "C": 0.3}
SLOW = {"family": "gbdt", "n_estimators": 3000, "num_leaves": 31, "learning_rate": 0.003}

# The wrapper the case runs instead of `python -m superagent`: test models and prices, config overrides, and the
# watchdog's restart command pointing back at itself. argv: wrapper.py <case.json> <superagent CLI args...>
WRAPPER = r'''
import json, sys
from pathlib import Path
CASE = json.loads(Path(sys.argv.pop(1)).read_text(encoding="utf-8"))
sys.path.insert(0, CASE["repo"])
import superagent.cli as cli
import superagent.ledger as L
cfg = cli.load_config()
cfg.setdefault("llm", {})["models"] = {"pro": "fault-pro", "flash": "fault-flash"}
cfg["llm"].update(CASE.get("llm", {}))
cli.load_config = lambda: cfg
_real = L.load_prices
L.load_prices = lambda p: _real(Path(CASE["prices"]))
if CASE.get("no_catboost"):
    import superagent.ladder as LD
    _orig = LD.default_ladder
    LD.default_ladder = lambda *a, **k: [r for r in _orig(*a, **k) if r.get("backend") != "catboost"]
cli.RESTART_PREFIX = [sys.executable, __file__, CASE["case_json"]]
if __name__ == "__main__":
    sys.exit(cli.main(sys.argv[1:]))
'''


# ----------------------------------------------------------------------------- task builders

def tabular_task(root: Path, n_train: int, n_test: int, readme: str | None = None, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True)

    def frame(n: int, start: int, target: bool) -> pd.DataFrame:
        x1, x2 = rng.normal(size=n), rng.normal(size=n)
        df = pd.DataFrame({"row_id": np.arange(n) + start, "x1": x1, "x2": x2,
                           "lvl": rng.choice(["low", "mid", "high"], n)})
        if target:
            df["label"] = np.where(x1 + 0.5 * x2 + rng.normal(scale=0.7, size=n) > 0, "pos", "neg")
        return df
    frame(n_train, 1, True).to_csv(root / "train.csv", index=False)
    frame(n_test, 100_000, False).to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text(readme or "Predict the target `label`. Report accuracy.", encoding="utf-8")
    return root


def image_task(root: Path, per_class: int, n_test: int, seed: int = 0) -> Path:
    """Reddish vs bluish noise images in train/<class>/, unlabelled test/."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    for cls, ch in (("red", 0), ("blue", 2)):
        d = root / "train" / cls
        d.mkdir(parents=True)
        for i in range(per_class):
            Image.fromarray(_noise(rng, ch)).save(d / f"{cls}{i:03d}.png")
    (root / "test").mkdir()
    for i in range(n_test):
        Image.fromarray(_noise(rng, i % 2 * 2)).save(root / "test" / f"t{i:03d}.png")
    (root / "README.md").write_text("Classify the images. The target is `label`. Report accuracy.", encoding="utf-8")
    return root


def _noise(rng, ch: int, size: int = 48) -> np.ndarray:
    a = rng.integers(0, 90, (size, size, 3), dtype=np.uint8)
    a[..., ch] = rng.integers(160, 255, (size, size), dtype=np.uint8)
    return a


# ----------------------------------------------------------------------------- helpers

class Case:
    def __init__(self, num: int, name: str, out: Path, mode: str):
        self.num, self.name, self.mode, self.m = num, name, mode, MODES[mode]
        self.dir = Path(out) / f"case{num:02d}"
        if self.dir.exists():
            import shutil
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        self.checks: dict[str, bool] = {}
        self.notes: list[str] = []
        self.t0 = time.time()
        self.run = self.dir / "run"
        self.log = self.dir / "run.log"

    def check(self, name: str, ok) -> bool:
        self.checks[name] = bool(ok)
        return bool(ok)

    def case_file(self, stub: StubAPI | None, **extra) -> Path:
        (self.dir / "prices.yaml").write_text(PRICES, encoding="utf-8")
        wrapper = self.dir / "wrapper.py"
        wrapper.write_text(WRAPPER, encoding="utf-8")
        cj = self.dir / "case.json"
        cj.write_text(json.dumps({"repo": str(REPO), "prices": str(self.dir / "prices.yaml"), "case_json": str(cj),
                                  "no_catboost": self.m["no_catboost"], **extra}), encoding="utf-8")
        return cj

    def env(self, stub: StubAPI | None, extra: dict | None = None) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in (BASE_URL_ENV, API_KEY_ENV)}
        env.update({"SA_LEDGER_ROOT": str(self.dir / "ledgers"), "PYTHONIOENCODING": "utf-8"})
        env.pop("SA_WATCHDOG_RESTART", None)
        if stub is not None:
            env.update({BASE_URL_ENV: stub.url, API_KEY_ENV: "fault-suite-key"})
        env.update(extra or {})
        return env

    def cli_args(self, task: Path, strategy: str) -> list[str]:
        return ["run", str(task), "--out", str(self.run), "--timeout-min", str(self.m["timeout_min"]),
                "--strategy", strategy, "--budget-min", str(self.m["budget_min"])]

    def popen(self, task: Path, strategy: str, stub, env_extra=None, **case_extra) -> subprocess.Popen:
        cj = self.case_file(stub, **case_extra)
        log = open(self.log, "ab")
        return subprocess.Popen([sys.executable, str(self.dir / "wrapper.py"), str(cj)] + self.cli_args(task, strategy),
                                stdout=log, stderr=subprocess.STDOUT, cwd=str(self.dir),
                                env=self.env(stub, env_extra))

    def run_cli(self, task: Path, strategy: str, stub=None, env_extra=None, timeout_s: float = 3600,
                **case_extra) -> int:
        p = self.popen(task, strategy, stub, env_extra, **case_extra)
        try:
            return p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_tree(p.pid)
            self.notes.append(f"CLI killed after {timeout_s:.0f} s")
            return -9

    def log_text(self) -> str:
        parts = [self.log] + ([self.run / "run.log"] if (self.run / "run.log").exists() else [])
        return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in parts if p.exists())

    def submission(self) -> bool:
        """Recovery: a prediction file that `superagent verify` accepts in full."""
        from superagent.cli import verify_report
        if not self.check("predictions.csv written", (self.run / "final" / "predictions.csv").exists()):
            return False
        problems, _ = verify_report(self.run)
        if problems:
            self.notes.append("verify: " + "; ".join(problems)[:600])
        return self.check("verify ok", not problems)

    def ledger(self, task: Path) -> list[dict]:
        from superagent.state import read_jsonl
        return read_jsonl(self.dir / "ledgers" / task.name / "llm_calls.jsonl")

    def finish(self, outcome: str) -> dict:
        passed = bool(self.checks) and all(self.checks.values())
        res = {"case": self.num, "name": self.name, "mode": self.mode, "passed": passed,
               "outcome": outcome if passed else "FAILED", "checks": self.checks, "notes": self.notes,
               "minutes": round((time.time() - self.t0) / 60, 2)}
        if not passed:
            res["log_tail"] = self.log_text()[-3000:]
        (self.dir / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        return res


def _kill_tree(pid: int) -> None:
    import psutil
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    for p in parent.children(recursive=True) + [parent]:
        with contextlib.suppress(psutil.NoSuchProcess):
            p.kill()


def _wait(cond, timeout_s: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if cond():
            return True
        time.sleep(0.2)
    return False


def _rounds(run: Path, sub: str) -> list[dict]:
    from superagent.state import read_jsonl
    return read_jsonl(run / sub / "rounds.jsonl")


# ----------------------------------------------------------------------------- cases

def case7(out: Path, mode: str) -> dict:
    """API returns server errors (503) for a while: back-off, the ladder works meanwhile, the LLM is retried after
    the outage, failed calls cost nothing."""
    c = Case(7, "API server errors (outage)", out, mode)
    task = tabular_task(c.dir / "task", c.m["n_train"], c.m["n_test"])
    stub = StubAPI(script=[proposal(config=GBDT, gain=0.3), proposal(config=LINEAR, gain=0.1)],
                   phases=[{"until_s": c.m["outage_s"], "status": 503}])
    try:
        code = c.run_cli(task, "hybrid+", stub, llm={"outage_retry_min": c.m["outage_retry_min"]})
    finally:
        stub.close()
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()
    c.check("log names the outage", "LLM outage 1" in log)
    c.check("log names the retry", "retrying the LLM after the outage" in log)
    c.check("ladder ran during the outage", len(_rounds(c.run, "planner_ladder")) >= 1)
    c.check("planner rounds after the outage", len(_rounds(c.run, "planner")) >= 1)
    c.check("503s were retried with back-off", stub.count(503) >= 4)
    led = c.ledger(task)
    failed = [r for r in led if r.get("status") == "failed"]
    c.check("failed calls on the ledger", len(failed) >= 4)
    c.check("no budget burned by the outage", all(float(r["cost_cny"]) == 0 for r in failed))
    c.notes.append(f"stub: {stub.count(503)} x 503, {stub.count(200)} x 200; "
                   f"first 200 at {next((r['t'] for r in stub.log if r['status'] == 200), None)} s")
    return c.finish("recovery")


def case8(out: Path, mode: str) -> dict:
    """API key revoked after the first planner round: no retry on 401, the loop ends cleanly, the ladder continues
    from the incumbent, a valid submission is packaged."""
    c = Case(8, "API key revoked mid-run", out, mode)
    task = tabular_task(c.dir / "task", c.m["n_train"], c.m["n_test"])
    stub = StubAPI(script=[proposal(config=GBDT, gain=0.3), proposal(config=LINEAR, gain=0.1)],
                   phases=[{"after_requests": 2, "status": 401}])
    try:
        code = c.run_cli(task, "hybrid+", stub)
    finally:
        stub.close()
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()
    c.check("log names the refusal", "LLM failed (" in log and "AuthenticationError" in log)
    c.check("401 not retried", stub.count(401) == 1)
    c.check("round 1 finished before the revocation", len(_rounds(c.run, "planner")) == 1)
    c.check("ladder continued", len(_rounds(c.run, "planner_ladder")) >= 1)
    sel = json.loads((c.run / "state.json").read_text(encoding="utf-8"))["stages"].get("package", {})
    c.check("package stage done", sel.get("status") == "done")
    return c.finish("recovery")


def case9(out: Path, mode: str) -> dict:
    """The run is killed while an experiment trains; the watchdog restarts it; finished stages are skipped and the
    LLM is not asked again for the round decided before the kill."""
    from superagent import watchdog as W
    from superagent.state import read_jsonl
    c = Case(9, "process killed mid-experiment (watchdog)", out, mode)
    task = tabular_task(c.dir / "task", max(400, c.m["n_train"]), c.m["n_test"])
    stub = StubAPI(script=[proposal(config=SLOW, gain=0.3), proposal("stop")])
    env_keep = dict(os.environ)
    try:
        proc = c.popen(task, "hybrid+", stub)
        seen = _wait(lambda: (c.run / "exps" / "p01" / "worker.pid").exists() or proc.poll() is not None, 600)
        if not c.check("killed during the first planner experiment", seen and proc.poll() is None):
            return c.finish("recovery")
        time.sleep(1.0)
        _kill_tree(proc.pid)
        proc.wait(timeout=60)
        before = len(stub.log)
        restart_env = c.env(stub)  # built from the full environment before it is swapped
        os.environ.clear()
        os.environ.update(restart_env)  # the watchdog's restart inherits this environment
        act = W.check(c.run)
        c.check("watchdog restarted the dead run", act.get("action") == "restarted")
        c.check("restarted run finished", _wait(lambda: W._finished(c.run), 1800))
        c.check("watchdog sees it finished", W.check(c.run).get("action") == "finished")
    finally:
        os.environ.clear()
        os.environ.update(env_keep)
        stub.close()
    c.submission()
    st = json.loads((c.run / "state.json").read_text(encoding="utf-8"))
    runs = dict(st.get("stage_runs", {}))
    c.check("only the stage in flight re-ran", runs.pop("search", 0) == 2 and set(runs.values()) == {1})
    c.check("decided round not re-asked", len(stub.log) - before <= 2)
    led = c.ledger(task)
    ids = [(r["call_id"], r["status"]) for r in led]
    c.check("no duplicate ledger lines", len(ids) == len(set(ids)))
    c.check("watchdog log names the restart", "restart 1/3" in (c.run / "watchdog.log").read_text(encoding="utf-8"))
    c.check("experiment p01 recorded once", [e["exp_id"] for e in read_jsonl(c.run / "experiments.jsonl")
                                             ].count("p01") == 1)
    return c.finish("recovery")


def case10(out: Path, mode: str) -> dict:
    """Forced CUDA out-of-memory errors (SA_FAULT_INJECT; never on CPU configs, like a real CUDA error): a rung that
    recovers on the halved-batch retry; rungs that run out of memory twice end as failed:oom and the run goes on;
    the floor (the run's safety net) fails twice on the GPU and is re-run on the CPU. Ends in a valid submission."""
    c = Case(10, "forced GPU out-of-memory", out, mode)
    task = image_task(c.dir / "task", c.m["img_per_class"], 12)
    inject = {"oom_first": ["l01"], "oom_always": ["floor", "l0[2-9]", "l1[0-9]"]}
    code = c.run_cli(task, "ladder", None, env_extra={"SA_FAULT_INJECT": json.dumps(inject)})
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()

    def result(e: str) -> dict:
        p = c.run / "exps" / e / "result.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    fl = result("floor")
    c.check("floor ok on the CPU", fl.get("status") == "ok" and fl.get("config", {}).get("device") == "cpu")
    c.check("log names the floor's CPU re-run", "floor re-run on the CPU" in log)
    l1 = result("l01")
    att = l1.get("attempts") or []
    c.check("l01 ok after one halved retry", l1.get("status") == "ok" and len(att) == 2 and
            att[1]["config"].get("batch_size", 0) >= 1 and "batch_size" in att[1]["config"])
    results = [json.loads(p.read_text(encoding="utf-8")) for p in (c.run / "exps").glob("l*/result.json")]
    c.check("a ladder rung ended failed:oom after two attempts",
            any(r["status"] == "failed:oom" and len(r["attempts"]) == 2 for r in results))
    c.check("log names the retry", "CUDA out of memory; retry with batch" in log)
    c.check("log names failed:oom", "failed:oom after 2 attempt(s), the run continues" in log)
    c.notes.append(f"floor family {fl.get('config', {}).get('family')}; ladder results "
                   f"{[(r['exp_id'], r['status'], len(r.get('attempts', []))) for r in results]}")
    return c.finish("recovery")


def case12(out: Path, mode: str) -> dict:
    """Unknown metric, named in the README prose and in a metadata file: the run stops at minute 0 with a clear
    message, writes no experiment or prediction, never asks the LLM (no loader synthesis), and the watchdog does
    not restart it."""
    from superagent import watchdog as W
    c = Case(12, "unknown metric name", out, mode)
    stub = StubAPI()
    try:
        for tag, readme, meta in (
                ("readme", "Predict the target `label`. Evaluation metric: Zorblax coefficient.", None),
                ("meta", "Predict the target `label`.", {"metric": "zorblax"})):
            task = tabular_task(c.dir / f"task_{tag}", 200, 20, readme=readme)
            if meta:
                (task / "task.json").write_text(json.dumps(meta), encoding="utf-8")
            c.run = c.dir / f"run_{tag}"
            t0 = time.time()
            code = c.run_cli(task, "hybrid+", stub)
            secs = time.time() - t0
            log = c.log_text()
            c.check(f"{tag}: exit 1", code == 1)
            c.check(f"{tag}: clear message", "zorblax" in log.lower() and "minute 0" in log)
            c.check(f"{tag}: stopped at minute 0", secs < 120)
            c.check(f"{tag}: no partial output", not (c.run / "final").exists() and not (c.run / "exps").exists())
            st = json.loads((c.run / "state.json").read_text(encoding="utf-8"))
            c.check(f"{tag}: fatal event", any(e.get("event") == "fatal" for e in st.get("events", [])))
            c.check(f"{tag}: watchdog does not restart", W.check(c.run).get("action") == "fatal")
            c.log.unlink()
        c.check("no LLM request (no loader synthesis)", len(stub.log) == 0)
    finally:
        stub.close()
    return c.finish("acceptable failure")


CASES = {7: case7, 8: case8, 9: case9, 10: case10, 12: case12}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m faults.suite")
    ap.add_argument("--cases", default=",".join(map(str, CASES)))
    ap.add_argument("--out", default=str(REPO / "runs" / "faults"))
    ap.add_argument("--mode", choices=sorted(MODES), default="full")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for n in (int(x) for x in a.cases.split(",") if x.strip()):
        if n not in CASES:
            results.append({"case": n, "passed": False, "outcome": "not built"})
            continue
        print(f"[faults] case {n} ...", flush=True)
        try:
            r = CASES[n](out, a.mode)
        except Exception as e:  # noqa: BLE001 - one broken case must not hide the others
            r = {"case": n, "passed": False, "outcome": "harness error", "error": f"{type(e).__name__}: {e}"}
        results.append(r)
        print(f"[faults] case {n}: {r['outcome']} {json.dumps(r.get('checks', {}))}", flush=True)
    summary = {"mode": a.mode, "passed": all(r["passed"] for r in results),
               "cases": [{k: r.get(k) for k in ("case", "name", "passed", "outcome", "minutes")} for r in results]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[faults] {'all passed' if summary['passed'] else 'FAILURES'}: "
          f"{sum(r['passed'] for r in results)}/{len(results)}", flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
