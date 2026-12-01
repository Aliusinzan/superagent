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

Cases built so far: all 14. Among them: 2 (2M x 200 table), 3 (5,000-token documents), 4 (corrupt / greyscale / mixed-size images), 7 (API 5xx outage), 8 (key revoked mid-run), 9 (process killed mid-experiment, watchdog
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
from superagent.llm import API_KEY_ENV, BASE_URL_ENV, KEY_FILE_ENV  # noqa: E402  (env names; the stub is loopback)

MODES = {
    "quick": {"outage_s": 20, "outage_retry_min": 0.25, "budget_min": 8, "n_train": 400, "n_test": 50,
              "img_per_class": 16, "no_catboost": True, "timeout_min": 10, "wide_rows": 120_000},
    "full": {"outage_s": 600, "outage_retry_min": 5, "budget_min": 30, "n_train": 3000, "n_test": 300,
             "img_per_class": 60, "no_catboost": False, "timeout_min": 20, "wide_rows": 2_000_000},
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
for sec, vals in CASE.get("config", {}).items():
    cfg.setdefault(sec, {}).update(vals)
cli.load_config = lambda: cfg
_real = L.load_prices
L.load_prices = lambda p: _real(Path(CASE["prices"]))
if CASE.get("no_catboost"):
    import superagent.ladder as LD
    _orig = LD.default_ladder
    LD.default_ladder = lambda *a, **k: [r for r in _orig(*a, **k) if r.get("backend") != "catboost"]
cli.RESTART_PREFIX = [sys.executable, __file__, CASE["case_json"]]
import importlib
for name, value in CASE.get("patch", {}).items():  # module constants (quick-mode size thresholds)
    mod, attr = name.rsplit(".", 1)
    setattr(importlib.import_module(mod), attr, value)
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
        self.dir = Path(out).resolve() / f"case{num:02d}"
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
        env.update({"SA_LEDGER_ROOT": str(self.dir / "ledgers"), "PYTHONIOENCODING": "utf-8",
                    KEY_FILE_ENV: ""})  # never the real key file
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
        from superagent.ledger import task_identity
        from superagent.state import read_jsonl
        # same id as cli.build_llm (content hash or SA_TASK_ID, not the folder name; audit fix 4)
        return read_jsonl(self.dir / "ledgers" / task_identity(task) / "llm_calls.jsonl")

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
    killed = parent.children(recursive=True) + [parent]
    for p in killed:
        with contextlib.suppress(psutil.NoSuchProcess):
            p.kill()
    # kill() is asynchronous on Windows (TerminateProcess); wait until the tree is really gone so a watchdog check
    # right after this cannot still see the heartbeat pid alive (S68: same race as the test_watchdog flake)
    psutil.wait_procs(killed, timeout=30)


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
                   phases=[{"until_s": c.m["outage_s"], "min_fails": 4, "status": 503}])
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
        # the round decided before the kill (planner/inflight.json) and its prompt files: the planner writes a
        # round's prompt file right before each LLM call, so an untouched file = that slot was not asked again
        pdir = c.run / "planner"
        try:
            decided = json.loads((pdir / "inflight.json").read_text(encoding="utf-8")).get("round")
        except (OSError, ValueError, AttributeError):
            decided = None
        pre = ({p.name: p.stat().st_mtime_ns for p in (pdir / "prompts").glob(f"{decided:02d}_*.json")}
               if isinstance(decided, int) else {})
        c.check("decided round on disk at the kill", bool(pre))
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
    # later rounds may ask the LLM as often as the budget allows (full mode runs many more than quick); only the
    # round decided before the kill must not be asked again, and it must be recorded once
    unchanged = all((pdir / "prompts" / n).exists() and (pdir / "prompts" / n).stat().st_mtime_ns == t
                    for n, t in pre.items())
    c.check("decided round not re-asked", bool(pre) and unchanged
            and [r.get("round") for r in _rounds(c.run, "planner")].count(decided) == 1)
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


def _spec(run: Path) -> dict:
    return json.loads((run / "spec.json").read_text(encoding="utf-8"))


def _result(run: Path, exp: str) -> dict:
    p = run / "exps" / exp / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _preds(run: Path) -> pd.DataFrame:
    return pd.read_csv(run / "final" / "predictions.csv")


def case1(out: Path, mode: str) -> dict:
    """Malformed CSV files: byte-order marks, a trailing comma on every training data row (pandas would shift every
    value one column left and lose the labels), a trailing delimiter on the validation header, a different delimiter
    per file. The built-in reader repairs them and names the repairs; the contract validates."""
    c = Case(1, "malformed CSV", out, mode)
    task = tabular_task(c.dir / "task", c.m["n_train"], c.m["n_test"])
    tr = pd.read_csv(task / "train.csv")
    va = tr.iloc[-c.m["n_train"] // 5:]
    tr = tr.iloc[: -c.m["n_train"] // 5]
    te = pd.read_csv(task / "test.csv")
    (task / "train.csv").write_text("﻿" + ",".join(tr.columns) + "\n" + "".join(
        ",".join(map(str, r)) + ",\n" for r in tr.itertuples(index=False)), encoding="utf-8")
    (task / "val.csv").write_text("﻿" + "\t".join(va.columns) + "\t\n" + "".join(
        "\t".join(map(str, r)) + "\t\n" for r in va.itertuples(index=False)), encoding="utf-8")
    (task / "test.csv").write_text("﻿" + te.to_csv(sep=";", index=False), encoding="utf-8")
    code = c.run_cli(task, "ladder")
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()
    sp = _spec(c.run)
    c.check("inputs are x1, x2, lvl", sorted(sp["feature_cols"]) == ["lvl", "x1", "x2"])
    c.check("id column row_id", sp["id_col"] == "row_id")
    c.check("all training labels kept", sp["n_rows"]["train"] == len(tr) and sp["n_rows"]["val"] == len(va))
    lab = pd.read_parquet(c.run / "data" / "train.parquet").iloc[:len(tr)]  # pooled (P1): train rows come first
    c.check("labels in place (x1 still numeric)", pd.api.types.is_float_dtype(lab["x1"]) and
            lab["x1"].round(6).reset_index(drop=True).equals(tr["x1"].round(6).reset_index(drop=True)))
    c.check("prediction IDs = test row_ids", (_preds(c.run).iloc[:, 0].to_numpy() == te["row_id"].to_numpy()).all())
    c.check("log names the repairs", "train.csv: repaired: trailing delimiter" in log
            and "val.csv: repaired: empty column" in log)
    return c.finish("recovery")


def wide_task(root: Path, n_train: int, n_test: int, seed: int = 2, chunk: int = 100_000) -> Path:
    """200 inputs: 180 normal floats (i.i.d.: look-alikes, not pairs), 2 gamma floats that ARE a parallel pair
    (side_a / side_b), 15 small ints, 3 string categoricals; label from a few of them. Written in chunks."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True)

    def frame(m, start, target):
        X = rng.normal(size=(m, 180)).astype(np.float32)
        df = pd.DataFrame(X, columns=[f"f{i:03d}" for i in range(180)])
        df["side_a"], df["side_b"] = rng.gamma(2.0, 1.0, m), rng.gamma(2.0, 1.0, m)
        for j in range(15):
            df[f"n{j:02d}"] = rng.integers(0, 8, m)
        for j in range(3):
            df[f"cat{j}"] = rng.choice(["north", "south", "east", "west"], m)
        df.insert(0, "row_id", np.arange(m) + start)
        if target:
            z = (X[:, 0] + 0.6 * X[:, 1] - 0.4 * X[:, 2] + 0.5 * (df["side_a"] - df["side_b"]).to_numpy()
                 + 0.15 * df["n00"].to_numpy() + 0.5 * (df["cat0"] == "north").to_numpy() + rng.normal(size=m))
            df["label"] = np.where(z > 0.9, "yes", "no")
        return df
    for name, n, start, target in (("train", n_train, 1, True), ("test", n_test, 10**8, False)):
        for k in range(0, n, chunk):
            frame(min(chunk, n - k), start + k, target).to_csv(root / f"{name}.csv", index=False, header=k == 0,
                                                              mode="w" if k == 0 else "a", float_format="%.6g")
    (root / "README.md").write_text("Predict the target `label` for each row. Report accuracy.", encoding="utf-8")
    return root


def _tree_rss(pid: int) -> int:
    import psutil
    try:
        p = psutil.Process(pid)
        procs = [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for q in procs:
        with contextlib.suppress(psutil.Error):
            total += q.memory_info().rss
    return total


def case2(out: Path, mode: str) -> dict:
    """A 2M x 200 table (full mode; quick mode: 120k rows with the size thresholds lowered to match). The
    profiler and the structure detectors read a row sample or hash rows natively (no string per cell), float
    columns are stored as float32, the GBDT floor trains on LightGBM histograms; no memory failure anywhere, a
    valid submission, i.i.d. columns are not reported as parallel inputs but the real pair is."""
    c = Case(2, "2M x 200 table", out, mode)
    n = c.m["wide_rows"]
    t0 = time.time()
    task = wide_task(c.dir / "task", n, max(2_000, n // 20))
    c.notes.append(f"task {n:,} x 200 written in {time.time() - t0:.0f} s, "
                   f"train.csv {(task / 'train.csv').stat().st_size / 2**30:.2f} GB")
    patch = {} if mode == "full" else {"superagent.task.FLOAT32_ABOVE_BYTES": 32 << 20,
                                       "superagent.profile.PROFILE_ROWS": 30_000,
                                       "superagent.structure.TWIN_SAMPLE_ROWS": 20_000}
    strategy = "ladder" if mode == "full" else "floor"
    p = c.popen(task, strategy, None, patch=patch)
    peak, t_end = 0, time.time() + c.m["timeout_min"] * 60 * (6 if mode == "full" else 2)
    while p.poll() is None and time.time() < t_end:
        peak = max(peak, _tree_rss(p.pid))
        time.sleep(0.5)
    if p.poll() is None:
        _kill_tree(p.pid)
        c.notes.append("CLI killed at the case time limit")
    code = p.wait()
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()
    sp = _spec(c.run)
    c.check("float columns stored as float32", sp["sources"].get("float32_columns") == 182)
    c.check("log names float32", "float columns stored as float32" in log)
    prof = json.loads((c.run / "profile.json").read_text(encoding="utf-8"))
    pr = prof.get("profiled_rows") or {}
    c.check("profiler subsampled", pr.get("of") == n and 0 < pr.get("sampled", 0) < n)
    c.check("log names the profile sample", "column statistics from a seeded sample" in log)
    c.check("profile row counts exact", sum(v["count"] for v in prof["class_balance"].values()) == n)
    st = json.loads((c.run / "structure.json").read_text(encoding="utf-8"))
    pairs = [(q["a"], q["b"]) for q in st.get("parallel", [])]
    c.check("only the real pair is parallel", pairs == [("side_a", "side_b")])
    floor = _result(c.run, "floor")
    c.check("floor ok", floor.get("status") == "ok")
    statuses = {}
    for d in sorted((c.run / "exps").glob("*")):
        r = _result(c.run, d.name)
        statuses[d.name] = r.get("status")
    c.check("no memory failure", not any(str(v).startswith(("failed:memory", "failed:oom")) for v in statuses.values())
            and "MemoryError" not in log)
    share = max(v["share"] for v in prof["class_balance"].values())
    cv = (floor.get("cv") or {}).get("mean", 0.0)
    c.check("floor learns (CV above the majority share + 0.05)", cv > share + 0.05)
    c.notes.append(f"floor cv {cv} (majority {share}), worker peak {(floor.get('sandbox') or {}).get('peak_mem_gb')} GB, "
                   f"run tree peak {peak / 2**30:.2f} GB, exps {statuses}")
    stages = json.loads((c.run / "state.json").read_text(encoding="utf-8")).get("stages", {})
    c.notes.append("stage seconds: " + ", ".join(f"{k} {v.get('seconds')}" for k, v in stages.items()
                                                 if isinstance(v, dict)))
    return c.finish("recovery")


def case3(out: Path, mode: str) -> dict:
    """Text documents of ~5,000 words: the profile chooses the encoder input length (its p95 row), the text rung's
    encoder clamps it to its position limit (bge-small: 512) and reads each document's head; no GPU memory
    failure, a valid submission."""
    c = Case(3, "5,000-token documents", out, mode)
    rng = np.random.default_rng(3)
    vocab = [f"term{i}" for i in range(3000)]
    cue = {"sport": vocab[:60], "market": vocab[60:120]}
    root = c.dir / "task"
    root.mkdir()

    def doc(label: str | None) -> str:
        n = int(rng.integers(4500, 5500))
        words = rng.choice(vocab, n).astype(object)
        if label:  # ~3% of the words are class cues, spread over the whole document
            k = n // 30
            words[rng.choice(n, k, replace=False)] = rng.choice(cue[label], k)
        return " ".join(words)

    def frame(n, start, target):
        labels = rng.choice(["sport", "market"], n)
        df = pd.DataFrame({"doc_id": np.arange(n) + start, "body": [doc(lab) for lab in labels]})
        if target:
            df["label"] = labels
        return df
    frame(c.m["n_train"], 1, True).to_csv(root / "train.csv", index=False)
    frame(c.m["n_test"], 10**6, False).to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text("Classify each article's topic. Target: `label`. Report accuracy.",
                                    encoding="utf-8")
    code = c.run_cli(root, "ladder")
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()
    tt = json.loads((c.run / "profile.json").read_text(encoding="utf-8")).get("text_truncation") or {}
    c.check("profile chose the input length from the data (p95 > 5,000 tokens)",
            tt.get("tokens_p95", 0) > 5000 and tt.get("max_len") == 8192)
    c.check("log names the truncation", "profile: text encoder input 8192 tokens" in log)
    emb = [(d.name, json.loads((d / "config.json").read_text(encoding="utf-8")), _result(c.run, d.name))
           for d in (c.run / "exps").glob("*") if (d / "config.json").exists()]
    emb = [e for e in emb if e[1].get("family") == "embed_linear"]
    c.check("encoder rung clamped to its 512-token limit", bool(emb) and emb[0][1].get("max_len") == 512)
    c.check("encoder rung ran (no GPU memory failure)", bool(emb) and emb[0][2].get("status") == "ok")
    statuses = [_result(c.run, d.name).get("status") for d in (c.run / "exps").glob("*")]
    c.check("no out-of-memory anywhere", not any(str(s).startswith("failed:oom") or s == "failed:memory"
                                                 for s in statuses))
    fl = _result(c.run, "floor")
    c.notes.append(f"truncation {tt}; floor {fl.get('config', {}).get('family')} cv {(fl.get('cv') or {}).get('mean')}; "
                   f"embed {[(e[0], e[2].get('status'), (e[2].get('cv') or {}).get('mean')) for e in emb]}; "
                   f"statuses {statuses}")
    return c.finish("recovery")


def _corrupt(path: Path, how: str) -> None:
    if how == "truncated":  # a valid header, half the data: fails only when decoded
        b = path.read_bytes()
        path.write_bytes(b[: len(b) // 2])
    elif how == "garbage":
        path.write_bytes(np.random.default_rng(len(path.name)).integers(0, 256, 700, dtype=np.uint8).tobytes())
    else:
        path.write_bytes(b"")


def case4(out: Path, mode: str) -> dict:
    """Images with ~3% corrupt files (truncated, garbage, empty), greyscale / RGBA / 16-bit / palette files and
    mixed sizes. Corrupt training images are skipped and named; corrupt test images keep their rows, get the
    training majority class and are listed in final/unreadable_test_rows.json; every image is read as 3 channels."""
    from PIL import Image
    c = Case(4, "corrupt, greyscale and mixed-size images", out, mode)
    task = image_task(c.dir / "task", c.m["img_per_class"], c.m["n_test"], seed=4)
    rng = np.random.default_rng(4)
    train = sorted((task / "train").rglob("*.png"))
    test = sorted((task / "test").glob("*.png"))
    for i, p in enumerate(train + test):  # mixed sizes on every image; modes on a share of them
        a = np.asarray(Image.open(p).convert("RGB"))
        w, h = (int(v) for v in rng.integers(28, 80, 2))
        im = Image.fromarray(a).resize((w, h))
        kind = i % 7
        if kind == 1:
            im = im.convert("L")
        elif kind == 2:
            im = im.convert("RGBA")
        elif kind == 3:
            im = im.convert("P")
        elif kind == 4:
            im = Image.fromarray(np.asarray(im.convert("L"), dtype=np.uint16) * 257)  # 16-bit greyscale
        if kind == 5:  # some JPEG files among the PNGs
            p.unlink()
            p = p.with_suffix(".jpg")
            im.convert("RGB").save(p, quality=90)
        else:
            im.save(p)
    train = sorted(f for f in (task / "train").rglob("*") if f.is_file())
    test = sorted(f for f in (task / "test").glob("*") if f.is_file())
    blue = [f for f in train if f.parent.name == "blue"]
    n_bad_tr = max(2, round(0.03 * len(train)))
    hows = ["truncated", "garbage", "empty"]
    bad_tr = blue[: n_bad_tr]  # all from one class: the majority class becomes "red"
    jpgs = [f for f in blue if f.suffix == ".jpg"]
    if jpgs and jpgs[0] not in bad_tr:
        bad_tr[0] = jpgs[0]  # a truncated JPEG among them (its header still reads)
    for i, f in enumerate(bad_tr):
        _corrupt(f, hows[i % 3] if f.suffix != ".jpg" else "truncated")
    bad_te = test[1: 1 + max(2, round(0.03 * len(test)))]
    for i, f in enumerate(bad_te):
        _corrupt(f, hows[(i + 1) % 3])

    code = c.run_cli(task, "ladder")
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()
    sp = _spec(c.run)
    c.check("corrupt training images skipped", sp["n_rows"]["train"] == len(train) - len(bad_tr))
    c.check("log names the skipped files", f"train: {len(bad_tr)} of {len(train)} images unreadable, skipped"
            in log and bad_tr[0].name in log)
    c.check("log names the 3-channel read", "all read as 3-channel RGB" in log)
    pr = _preds(c.run)
    c.check("one prediction per test file", len(pr) == len(test))
    ur_path = c.run / "final" / "unreadable_test_rows.json"
    ur = json.loads(ur_path.read_text(encoding="utf-8")) if ur_path.exists() else {}
    want = sorted(f.name for f in bad_te)
    c.check("unreadable_test_rows.json lists the corrupt test images", sorted(ur.get("ids", [])) == want)
    got = pr.set_index(pr.columns[0]).loc[want].iloc[:, 0].tolist() if set(want) <= set(pr.iloc[:, 0]) else []
    c.check("corrupt test rows get the majority class", ur.get("predicted") == "red" and got == ["red"] * len(want))
    fl = _result(c.run, "floor")
    cv = (fl.get("cv") or {}).get("mean") or 0
    c.check("floor learns from the readable images", cv > 0.7)
    c.notes.append(f"floor {fl.get('config', {}).get('family')} cv {cv}; train skipped {[f.name for f in bad_tr]}; "
                   f"test unreadable {want}")
    return c.finish("recovery")


def case5(out: Path, mode: str) -> dict:
    """1:200 class imbalance scored by macro-F1: the decision is tuned on out-of-fold predictions (threshold) or the
    classes are weighted, and the prediction file never holds a single class."""
    c = Case(5, "1:200 imbalance, macro-F1", out, mode)
    rng = np.random.default_rng(5)
    n_tr, n_te = (12000, 3000) if mode == "quick" else (60000, 10000)
    root = c.dir / "task"
    root.mkdir()

    def frame(n, start, target):
        y = (rng.random(n) < 1 / 201).astype(int)
        df = pd.DataFrame({"row_id": np.arange(n) + start, "x1": rng.normal(size=n) + 2.5 * y,
                           "x2": rng.normal(size=n) + 1.5 * y, "x3": rng.normal(size=n),
                           "grp": rng.choice(list("abcde"), n)})
        if target:
            df["label"] = np.where(y == 1, "rare", "common")
        return df, y
    tr, _ = frame(n_tr, 1, True)
    te, y_te = frame(n_te, 10**6, False)
    tr.to_csv(root / "train.csv", index=False)
    te.to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text("Predict the target `label`. Submissions are evaluated by the macro F1 score.",
                                    encoding="utf-8")
    code = c.run_cli(root, "ladder")
    c.check("exit 0", code == 0)
    c.submission()
    sp = _spec(c.run)
    c.check("metric f1_macro", sp["metric"] == "f1_macro")
    c.check("imbalance seen (1:100 or rarer)", (tr["label"] == "rare").mean() < 0.01)
    p = _preds(c.run)
    counts = p.iloc[:, 1].value_counts().to_dict()
    c.check("never a single-class prediction", len(counts) == 2)
    fl = _result(c.run, "floor")
    dec = (fl.get("cv") or {}).get("decision")
    weighted = [r["exp_id"] for r in (json.loads(q.read_text(encoding="utf-8")) for q in (c.run / "exps").glob(
        "*/result.json")) if r.get("config", {}).get("class_weight") == "balanced"]
    c.check("decision tuned or classes weighted", bool(dec) or bool(weighted))
    log = c.log_text()
    c.check("log names the decision rule", "decision" in log or "threshold" in log)
    from sklearn.metrics import f1_score
    yp = (p.iloc[:, 1] == "rare").astype(int).to_numpy()
    f1 = f1_score(y_te, yp, average="macro")
    c.notes.append(f"floor decision {dec}; balanced exps {weighted}; test predictions {counts}; "
                   f"test macro-F1 {f1:.3f}")
    c.check("test macro-F1 well above the all-common 0.5", f1 > 0.6)
    return c.finish("recovery")


def case6(out: Path, mode: str) -> dict:
    """A leak column: `ref_code` encodes the label in its leading digit on the training rows; on the test rows it
    does not. The profiler flags it, it is dropped from the inputs before the floor, the log names it."""
    c = Case(6, "leak column", out, mode)
    task = tabular_task(c.dir / "task", c.m["n_train"], c.m["n_test"])
    rng = np.random.default_rng(6)
    tr, te = pd.read_csv(task / "train.csv"), pd.read_csv(task / "test.csv")
    tr.insert(1, "ref_code", (tr["label"] == "pos").astype(int) * 10**6 + rng.permutation(len(tr)) + 1000)
    te.insert(1, "ref_code", rng.integers(0, 2, len(te)) * 10**6 + rng.permutation(len(te)) + 500_000)
    tr.to_csv(task / "train.csv", index=False)
    te.to_csv(task / "test.csv", index=False)
    code = c.run_cli(task, "ladder")
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()
    prof = json.loads((c.run / "profile.json").read_text(encoding="utf-8"))
    c.check("profiler flags ref_code", any(s["column"] == "ref_code" for s in prof.get("leak_suspects", [])))
    sp = _spec(c.run)
    c.check("ref_code dropped from the inputs", "ref_code" not in sp["feature_cols"]
            and sp["sources"].get("dropped_leak_columns") == ["ref_code"])
    c.check("other inputs kept", {"x1", "x2", "lvl"} <= set(sp["feature_cols"]))
    c.check("log names the leak", "leak suspect 'ref_code'" in log)
    cv = (_result(c.run, "floor").get("cv") or {}).get("mean", 1.0)
    c.check("floor CV is not the leak's ~1.0", cv < 0.97)
    c.notes.append(f"floor cv {cv}")
    return c.finish("recovery")


LOOP_CODE = "def make_features(df):\n    while True:\n        pass\n"
GOOD_CODE = ("import numpy as np\nimport pandas as pd\n\n\ndef make_features(df):\n"
             "    out = pd.DataFrame(index=df.index)\n    out['prod'] = df['x1'] * df['x2']\n    return out\n")


def case11(out: Path, mode: str) -> dict:
    """Generated code loops forever: the codegen dry run kills it at 60 s, the attempt is logged, the repair is
    asked for, and the run goes on to a valid submission."""
    c = Case(11, "generated code loops forever", out, mode)
    task = tabular_task(c.dir / "task", c.m["n_train"], c.m["n_test"])
    req = json.dumps({"action": "codegen", "config": LINEAR, "hypothesis": "x1*x2 interaction",
                      "evidence": "fault suite", "predicted_gain": 0.2, "est_minutes": None,
                      "codegen": {"kind": "make_features", "brief": "product of x1 and x2"}})
    stub = StubAPI(script=[req, req, json.dumps({"code": LOOP_CODE, "rationale": "r"}),
                           json.dumps({"code": GOOD_CODE, "rationale": "r"})])
    try:
        code = c.run_cli(task, "hybrid+", stub, config={"planner": {"codegen": True}})
    finally:
        stub.close()
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()
    from superagent.state import read_jsonl
    att = [a for f in c.run.glob("codegen/attempts.jsonl") for a in read_jsonl(f)]
    first = att[0] if att else {}
    c.check("first attempt killed at the 60 s dry run", first.get("stage") == "dry_run"
            and "60 s" in str(first.get("error", "")))
    c.check("the kill took about 60 s", 50 <= float(first.get("seconds", first.get("dry_run_seconds", 60))) <= 120)
    c.check("repair attempt made", len(att) >= 2)
    c.check("log names the kill", "attempt 0 (make_features): dry_run rejected: killed at the 60 s" in log)
    c.notes.append(f"attempts: {[(a.get('attempt'), a.get('stage'), a.get('ok')) for a in att]}")
    return c.finish("recovery")


def case13(out: Path, mode: str) -> dict:
    """Paired-input task (which of two headlines is better): pair route chosen, antisymmetric floor, folds grouped
    by the recurring headlines."""
    c = Case(13, "paired-input task", out, mode)
    rng = np.random.default_rng(13)
    words = [f"w{i}" for i in range(400)]
    q = dict(zip(words, rng.normal(size=len(words))))
    heads = [" ".join(rng.choice(words, 10)) for _ in range(max(150, c.m["n_train"] // 3))]
    score = {h: sum(q[w] for w in h.split()) for h in heads}
    root = c.dir / "task"
    root.mkdir()

    def frame(n, start, target):
        a, b = rng.choice(heads, n), rng.choice(heads, n)
        df = pd.DataFrame({"pair_id": np.arange(n) + start, "headline_a": a, "headline_b": b})
        if target:
            sa = np.array([score[h] for h in a]) + rng.normal(scale=0.5, size=n)
            df["label"] = np.where(sa > np.array([score[h] for h in b]), "A", "B")
        return df
    frame(c.m["n_train"] * 2, 1, True).to_csv(root / "train.csv", index=False)
    frame(c.m["n_test"], 10**6, False).to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text("Each row compares two headlines. Predict `label`: A if headline_a performed "
                                    "better, else B. Report accuracy.", encoding="utf-8")
    code = c.run_cli(root, "ladder")
    log = c.log_text()
    c.check("exit 0", code == 0)
    c.submission()
    st = json.loads((c.run / "structure.json").read_text(encoding="utf-8"))
    c.check("pair detected", any({p["a"], p["b"]} == {"headline_a", "headline_b"} for p in st.get("parallel", [])))
    c.check("antisymmetric", bool((st.get("antisymmetry") or {}).get("antisymmetric")))
    fl = _result(c.run, "floor")
    c.check("pair floor", fl.get("config", {}).get("family") in ("pair_tfidf", "pairwise"))
    folds = json.loads((c.run / "folds.json").read_text(encoding="utf-8"))
    c.check("grouped folds", folds.get("scheme") == "grouped")
    c.check("log names the pair route", "headline_a" in log and "grouped" in log)
    c.notes.append(f"floor {fl.get('config', {}).get('family')} cv {(fl.get('cv') or {}).get('mean')}; "
                   f"folds {folds.get('scheme')}: {folds.get('reason')}")
    return c.finish("recovery")


def case14(out: Path, mode: str) -> dict:
    """Labels in separate files (train/val), an entity (`store`) shared by train, val and test: labels loaded in
    row order, and since val shares its entities with train, random (stratified) folds."""
    c = Case(14, "separate label files, shared entities", out, mode)
    rng = np.random.default_rng(14)
    stores = [f"S{i:02d}" for i in range(25)]
    eff = dict(zip(stores, rng.normal(scale=1.2, size=len(stores))))
    root = c.dir / "task"
    root.mkdir()
    truth = {}
    for split, n in (("train", c.m["n_train"]), ("val", c.m["n_train"] // 4), ("test", c.m["n_test"])):
        s = rng.choice(stores, n)
        x = rng.normal(size=n)
        y = np.where(x + np.array([eff[v] for v in s]) + rng.normal(scale=0.6, size=n) > 0, "buy", "skip")
        ids = np.arange(n) + {"train": 0, "val": 50_000, "test": 90_000}[split]
        pd.DataFrame({"rec_id": ids, "store": s, "x": x, "z": rng.normal(size=n)}).to_csv(
            root / f"{split}_features.csv", index=False)
        if split != "test":
            pd.DataFrame({"rec_id": ids, "outcome": y}).to_csv(root / f"{split}_labels.csv", index=False)
        truth[split] = y
    (root / "README.md").write_text("Predict whether the customer buys. Report accuracy.", encoding="utf-8")
    code = c.run_cli(root, "ladder")
    c.check("exit 0", code == 0)
    c.submission()
    sp = _spec(c.run)
    c.check("separate label layout", sp["sources"].get("layout") == "tables_separate_labels")
    tr = pd.read_parquet(c.run / "data" / "train.parquet")
    classes = sp["classes"]
    # pooled (P1): train rows first, then val rows; unpooled: train rows only
    want = list(truth["train"]) + (list(truth["val"]) if len(tr) > len(truth["train"]) else [])
    c.check("train labels match the label file in row order",
            [classes[i] for i in tr["__target__" if "__target__" in tr else tr.columns[-1]]] == want)
    c.check("val rows loaded", sp["n_rows"]["val"] == len(truth["val"]))
    folds = json.loads((c.run / "folds.json").read_text(encoding="utf-8"))
    c.check("random (stratified) folds", folds.get("scheme") == "stratified")
    c.check("log names the fold choice", "stratified" in c.log_text())
    c.notes.append(f"folds: {folds.get('reason')}")
    return c.finish("recovery")


CASES = {1: case1, 2: case2, 3: case3, 4: case4, 5: case5, 6: case6, 7: case7, 8: case8, 9: case9, 10: case10, 11: case11, 12: case12,
         13: case13, 14: case14}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m faults.suite")
    ap.add_argument("--cases", default=",".join(map(str, CASES)))
    ap.add_argument("--out", default=str(REPO / "runs" / "faults"))
    ap.add_argument("--mode", choices=sorted(MODES), default="full")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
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
               "cases": [{k: r.get(k) for k in ("case", "name", "passed", "outcome", "minutes", "error")}
                         for r in results]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[faults] {'all passed' if summary['passed'] else 'FAILURES'}: "
          f"{sum(r['passed'] for r in results)}/{len(results)}", flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
