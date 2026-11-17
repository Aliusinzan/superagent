"""Run state and resume (module 1.11).

`run/state.json` records each named stage as done with its (JSON-serialisable) result.
Writes are atomic: write `state.json.tmp`, fsync, then `os.replace`. On restart, finished
stages are skipped and their stored results returned; the stage that was in flight is re-run.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


REPLACE_TRIES = 8


def _replace(tmp: Path, path: Path) -> None:
    """os.replace with a short retry: on Windows another process (antivirus, indexer, a reader) holding the target
    open makes the rename fail with PermissionError for a moment (seen on a coupon run, S19). ~2.5 s in total."""
    import time
    for i in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == REPLACE_TRIES - 1:
                raise
            time.sleep(0.02 * 2 ** i)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def append_jsonl(path: Path, obj: Any) -> None:
    """Append one line and fsync before returning (ledgers must survive a crash)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a torn final line from a crash is ignored
    return out


class State:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "state.json"
        self.data: dict[str, Any] = {"stages": {}, "events": [], "attempts": 0}

    @classmethod
    def load_or_new(cls, run_dir: Path) -> "State":
        st = cls(run_dir)
        st.run_dir.mkdir(parents=True, exist_ok=True)
        if st.path.exists():
            st.data = json.loads(st.path.read_text(encoding="utf-8"))
        st.data["attempts"] = int(st.data.get("attempts", 0)) + 1
        st.event("start", attempt=st.data["attempts"])
        return st

    def save(self) -> None:
        self.data["heartbeat"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        atomic_write_json(self.path, self.data)

    def event(self, kind: str, **kw) -> None:
        self.data.setdefault("events", []).append({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": kind, **kw})
        self.save()

    def done(self, name: str) -> bool:
        return self.data["stages"].get(name, {}).get("status") == "done"

    def result(self, name: str) -> Any:
        return self.data["stages"].get(name, {}).get("result")

    def stage(self, name: str, fn: Callable[[], Any]) -> Any:
        if self.done(name):
            return self.result(name)
        self.data["stages"][name] = {"status": "running", "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        runs = self.data.setdefault("stage_runs", {})  # how often each stage started (resume audit, 3.5)
        runs[name] = int(runs.get(name, 0)) + 1
        self.save()
        t0 = time.time()
        res = fn()
        self.data["stages"][name] = {"status": "done", "result": res, "seconds": round(time.time() - t0, 2),
                                     "ended": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.save()
        return res

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.save()

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)
