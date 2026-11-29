"""Watchdog: restarts a dead run (module 3.5).

A running `superagent run` keeps `<run>/heartbeat.json` fresh from a background thread ({pid, ts, status}; every
HEARTBEAT_S seconds) and records how to start itself again in `<run>/watch.json` ({cmd, cwd, restarts, ...}).

`superagent watchdog <run>` performs one check:
  finished  the last state.json event is `finished` -> nothing to do; the schedule entry is removed
  alive     heartbeat status `running`, its process exists and the heartbeat is younger than `stale_s`
  restarted otherwise the run is dead (killed, crashed, machine slept, stage failed): the same command is
            re-issued as a detached process (output appended to <run>/run.log); state.json resume makes it
            continue after the last finished stage
  gave_up   `max_restarts` (3) automatic restarts already used; the schedule entry is removed
A manual start of the same command resets the restart count; a restart issued by the watchdog does not
(env SA_WATCHDOG_RESTART=1 marks it).

Scheduling (`--watchdog` on `superagent run`, or `superagent watchdog <run> --install`): Windows Task Scheduler
entry every 10 minutes running `<run>/watchdog.cmd`; elsewhere a crontab line. The run removes the entry when it
finishes. The scheduler starts a fresh environment, so the run records its non-secret settings (KEEP_ENV: LLM
endpoint, proxy, profile, ledger and model-cache paths) in watch.json and a restart restores them (s83: a cron
restart lost SA_LLM_BASE_URL and continued without the LLM). The API key is never written there: it comes from the
key file, or must be set for the user account.

`run_lock()` refuses to start a second process on a run folder whose heartbeat is alive.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .state import atomic_write_json

HEARTBEAT_S = 30.0
STALE_S = 300.0          # a heartbeat older than 5 minutes means the runner is dead
EVERY_MIN = 10
MAX_RESTARTS = 3
RESTART_ENV = "SA_WATCHDOG_RESTART"
# non-secret settings a restart needs (never the API key: that stays in the key file / the user's environment)
KEEP_ENV = ("SA_LLM_BASE_URL", "SA_LLM_PROXY", "SA_LLM_PROFILE", "SA_LEDGER_ROOT", "SA_TASK_ID", "SA_DATA_TASKS",
            "HF_ENDPOINT", "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES")


class AlreadyRunning(RuntimeError):
    pass


def _read(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    import psutil
    try:
        return psutil.Process(int(pid)).status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


# ----------------------------------------------------------------------------- heartbeat

class Heartbeat:
    """Background thread that rewrites <run>/heartbeat.json every `interval` seconds until stopped."""

    def __init__(self, run_dir: Path, interval: float = HEARTBEAT_S):
        self.path = Path(run_dir) / "heartbeat.json"
        self.interval = float(interval)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.started = time.time()

    def beat(self, status: str = "running") -> None:
        atomic_write_json(self.path, {"pid": os.getpid(), "ts": time.time(), "status": status,
                                      "iso": time.strftime("%Y-%m-%dT%H:%M:%S"), "started": self.started})

    def start(self) -> "Heartbeat":
        self.beat()

        def loop():
            while not self._stop.wait(self.interval):
                try:
                    self.beat()
                except OSError:
                    pass  # a full disk or a locked file must not kill the run; the next beat retries

        self._thread = threading.Thread(target=loop, name="sa-heartbeat", daemon=True)
        self._thread.start()
        return self

    def stop(self, status: str) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        try:
            self.beat(status)
        except OSError:
            pass


def heartbeat_alive(run_dir: Path, stale_s: float = STALE_S, now: float | None = None) -> tuple[bool, dict | None]:
    hb = _read(Path(run_dir) / "heartbeat.json")
    if not hb:
        return False, None
    now = time.time() if now is None else now
    alive = (hb.get("status") == "running" and pid_alive(hb.get("pid"))
             and now - float(hb.get("ts", 0)) < stale_s)
    return alive, hb


def run_lock(run_dir: Path, stale_s: float = STALE_S) -> None:
    """Raise AlreadyRunning if another live process holds this run folder."""
    alive, hb = heartbeat_alive(run_dir, stale_s)
    if alive and int(hb.get("pid", 0)) != os.getpid():
        raise AlreadyRunning(f"{run_dir} is already being run by process {hb['pid']} (heartbeat {hb.get('iso')})")


# ----------------------------------------------------------------------------- watch.json

def write_watch(run_dir: Path, cmd: list[str], cwd: str, *, schedule: bool, every_min: int = EVERY_MIN,
                max_restarts: int = MAX_RESTARTS) -> dict:
    """Record how to restart this run. A manual start resets the restart count; a watchdog restart keeps it."""
    run_dir = Path(run_dir)
    prev = _read(run_dir / "watch.json") or {}
    restarted = os.environ.get(RESTART_ENV) == "1"
    w = {"cmd": [str(c) for c in cmd], "cwd": str(cwd), "max_restarts": int(max_restarts),
         "restarts": prev.get("restarts", []) if restarted else [],
         "schedule": (prev.get("schedule") if restarted else None) or (schedule_name(run_dir) if schedule else None),
         "every_min": int(every_min), "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "created": prev.get("created") or time.time(), "gave_up": False,
         "env": {**(prev.get("env") or {} if restarted else {}),
                 **{k: os.environ[k] for k in KEEP_ENV if os.environ.get(k)}}}
    atomic_write_json(run_dir / "watch.json", w)
    return w


def _event(run_dir: Path, msg: str) -> None:
    with open(Path(run_dir) / "watchdog.log", "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}\n")


def _finished(run_dir: Path) -> bool:
    st = _read(Path(run_dir) / "state.json") or {}
    ev = st.get("events") or []
    return bool(ev) and ev[-1].get("event") == "finished"


# ----------------------------------------------------------------------------- restart

def spawn_detached(cmd: list[str], cwd: str, log_path: Path) -> int:
    """Start cmd so that it outlives this process (and the scheduler task that ran it). Returns its pid."""
    env = dict(os.environ, **{RESTART_ENV: "1"})
    kw: dict = {"cwd": cwd, "env": env, "stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT,
                "close_fds": True}
    with open(log_path, "ab") as log:
        kw["stdout"] = log
        if os.name == "nt":
            # hidden console (children inherit it, so workers open no windows), own process group,
            # out of the scheduler's job object when allowed
            base = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            try:
                return subprocess.Popen(cmd, creationflags=base | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kw).pid
            except OSError:
                return subprocess.Popen(cmd, creationflags=base, **kw).pid
        return subprocess.Popen(cmd, start_new_session=True, **kw).pid


def check(run_dir: Path, *, stale_s: float = STALE_S, now: float | None = None, spawn=spawn_detached) -> dict:
    """One watchdog check (see module docstring). Returns {"action": ..., ...}."""
    run_dir = Path(run_dir).resolve()
    now = time.time() if now is None else now
    w = _read(run_dir / "watch.json")
    if not w:
        return {"action": "no_run", "reason": "no watch.json (run not started by `superagent run`)"}
    if _finished(run_dir):
        if w.get("schedule"):
            uninstall(run_dir, w["schedule"])
        return {"action": "finished"}
    alive, hb = heartbeat_alive(run_dir, stale_s, now)
    if hb is not None and hb.get("status") == "fatal":  # e.g. unknown metric: a restart would fail the same way
        if w.get("schedule"):
            uninstall(run_dir, w["schedule"])
        return {"action": "fatal", "reason": "the run stopped on an input error; not restarted"}
    if alive:
        return {"action": "alive", "pid": hb["pid"], "age_s": round(now - float(hb["ts"]), 1)}
    # a process we started a moment ago may not have written its first heartbeat yet
    last = (w.get("restarts") or [None])[-1]
    if last and pid_alive(last.get("pid")) and now - float(last["ts"]) < stale_s and \
            (hb is None or float(hb.get("ts", 0)) < float(last["ts"])):
        return {"action": "alive", "pid": last["pid"], "starting": True}
    if hb is None and now - float(w.get("created", now)) < stale_s:
        return {"action": "alive", "starting": True}

    why = "no heartbeat" if hb is None else (
        f"heartbeat status {hb.get('status')}" if hb.get("status") != "running" else
        f"process {hb.get('pid')} gone" if not pid_alive(hb.get("pid")) else
        f"heartbeat {now - float(hb.get('ts', 0)):.0f}s old")
    used = len(w.get("restarts") or [])
    if used >= int(w.get("max_restarts", MAX_RESTARTS)):
        if not w.get("gave_up"):
            _event(run_dir, f"dead ({why}); {used} restarts used, giving up")
            w["gave_up"] = True
            atomic_write_json(run_dir / "watch.json", w)
        if w.get("schedule"):
            uninstall(run_dir, w["schedule"])
        return {"action": "gave_up", "reason": why, "restarts": used}
    for k, v in (w.get("env") or {}).items():   # the scheduler's fresh environment lacks the run's settings
        if k in KEEP_ENV and not os.environ.get(k):
            os.environ[k] = str(v)
    pid = spawn(w["cmd"], w["cwd"], run_dir / "run.log")
    w.setdefault("restarts", []).append({"ts": now, "pid": pid, "reason": why,
                                         "iso": time.strftime("%Y-%m-%dT%H:%M:%S")})
    atomic_write_json(run_dir / "watch.json", w)
    _event(run_dir, f"dead ({why}); restart {used + 1}/{w.get('max_restarts', MAX_RESTARTS)} as pid {pid}")
    return {"action": "restarted", "pid": pid, "reason": why, "restart": used + 1}


# ----------------------------------------------------------------------------- schedule

def schedule_name(run_dir: Path) -> str:
    return "sa_watch_" + hashlib.sha1(str(Path(run_dir).resolve()).lower().encode("utf-8")).hexdigest()[:10]


def watchdog_cmd(run_dir: Path, stale_s: float = STALE_S) -> list[str]:
    return [sys.executable, "-m", "superagent", "watchdog", str(Path(run_dir).resolve()),
            "--stale-min", f"{stale_s / 60:g}"]


def install(run_dir: Path, cwd: str, every_min: int = EVERY_MIN, stale_s: float = STALE_S) -> str:
    """Create (or replace) the scheduler entry that runs one check every `every_min` minutes."""
    run_dir = Path(run_dir).resolve()
    name = schedule_name(run_dir)
    cmd = watchdog_cmd(run_dir, stale_s)
    log = run_dir / "watchdog.log"
    if os.name == "nt":
        script = run_dir / "watchdog.cmd"   # schtasks /tr is limited to 261 characters
        script.write_text("@echo off\r\n" + f'cd /d "{cwd}"\r\n'
                          + " ".join(f'"{c}"' for c in cmd) + f' >> "{log}" 2>&1\r\n', encoding="utf-8")
        proc = subprocess.run(["schtasks", "/create", "/f", "/sc", "minute", "/mo", str(int(every_min)),
                               "/tn", name, "/tr", f'"{script}"'], capture_output=True, text=True)
    else:
        line = (f"*/{int(every_min)} * * * * cd '{cwd}' && " + " ".join(f"'{c}'" for c in cmd)
                + f" >> '{log}' 2>&1 # {name}")
        cur = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
        keep = [ln for ln in (cur.stdout.splitlines() if cur.returncode == 0 else []) if not ln.endswith(f"# {name}")]
        proc = subprocess.run(["crontab", "-"], input="\n".join(keep + [line]) + "\n", capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"could not install the watchdog schedule {name}: {(proc.stderr or proc.stdout)[-300:]}")
    _event(run_dir, f"schedule {name} installed (every {every_min} min)")
    return name


def uninstall(run_dir: Path, name: str | None = None) -> bool:
    run_dir = Path(run_dir).resolve()
    name = name or schedule_name(run_dir)
    if os.name == "nt":
        ok = subprocess.run(["schtasks", "/delete", "/f", "/tn", name], capture_output=True, text=True).returncode == 0
    else:
        cur = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
        if cur.returncode != 0:
            return False
        lines = cur.stdout.splitlines()
        keep = [ln for ln in lines if not ln.endswith(f"# {name}")]
        ok = len(keep) < len(lines) and subprocess.run(["crontab", "-"], input="\n".join(keep) + "\n",
                                                       capture_output=True, text=True).returncode == 0
    if ok:
        _event(run_dir, f"schedule {name} removed")
    return ok
