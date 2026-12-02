"""Loader synthesis (module 3.3): the LLM writes `load(task_dir)` for a task folder the built-in reader cannot load.

When: only on a run that may call the LLM (strategy hybrid+, `config.yaml` `loader.synthesis`), and only when the
built-in contract (task.load_task) raises or has to guess the target. A task the built-in reader loads cleanly
never reaches this module.

What the LLM sees (prompt): the README, a file listing (names, sizes; big folders summarised) and the first few
lines of each file (each cut to 200 characters), never full data. Files that look like TEST LABEL files (split
token "test" + label token, as in task.py) are left out of the listing and cannot be opened by the loader.

Contract of the generated function:
    def load(task_dir: str) -> dict
        {"train": DataFrame (features + the label column), "test": DataFrame (features only),
         "val": DataFrame (optional, features + label), "target": label column name,
         "id_col": test ID column (optional), "feature_cols": input columns (optional)}

Gates, in order (every attempt saved under `<run>/loader/a<n>/`, one line per attempt in
`<run>/loader/attempts.jsonl`):
    1. ast        codegen.static_check with the loader policy: read access is allowed (open, pandas read_*,
                  json, csv, pathlib, zipfile, gzip ...); writing, deleting, processes, pickle, dunders are not
    2. imports    loader allow-list
    3. dry run    the function runs once on the whole task in the sandbox (3.1: memory cap, no network) with a
                  runtime audit hook: every file open / directory listing must lie inside the task folder (or the
                  Python installation), read-only; test label files are refused; processes, deletes, renames,
                  ctypes and pickle are refused. Killed at LOAD_TIMEOUT_S.
    4. contract   types and columns; label column in train (and val), absent from test; no missing labels;
                  test row count matches a test file in the folder; then task._finish -> validate_contract
                  (at least two classes, features present in test, unique test IDs, ...)
Gates 1-4 failing ask `flash` for a repair (error + traceback cut to 40 lines), at most three repairs. The first
call goes to `pro`. Accepted -> `<run>/loader/accepted.json`; a resumed run reloads the accepted attempt's frames
without any LLM call (and a failed synthesis is not retried on resume).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import codegen as CG
from .metrics import UnknownMetricError
from .task import (IMAGE_EXT, TARGET_COL, TABLE_EXT, LoadedTask, TaskContractError, _extract_zips, _finish,
                   _inputs_from_readme, _is_label_file, _read_meta_json, _read_readme, _read_table, _split_of,
                   load_task)

KIND = "load"
SIGNATURE = "def load(task_dir: str) -> dict"
LOAD_IMPORTS = CG.ALLOWED_IMPORTS | frozenset({"json", "csv", "io", "gzip", "bz2", "lzma", "zipfile", "tarfile",
                                               "pathlib", "codecs", "struct", "fnmatch", "html", "xml"})
LOAD_NAMES = CG.FORBIDDEN_NAMES - {"open"}
# writing / serialisation stays closed; reading is the point of a loader
LOAD_ATTRS = (CG.FORBIDDEN_ATTRS - {"load", "loadtxt", "genfromtxt", "fromfile", "fromregex", "io"}) | frozenset({
    "write_text", "write_bytes", "unlink", "rmdir", "mkdir", "touch", "chmod", "lchmod", "symlink_to",
    "hardlink_to", "link_to", "rename", "extract", "extractall", "read_pickle", "read_clipboard", "read_html",
    "read_xml", "read_sql", "read_sql_query", "read_sql_table", "read_gbq", "read_spss", "read_sas", "read_stata",
    "system", "popen", "makedirs", "removedirs", "chdir"})
LOAD_PREFIXES = tuple(p for p in CG.FORBIDDEN_ATTR_PREFIXES if p != "read_")
POLICY = {"signature": SIGNATURE, "n_args": 1, "imports": LOAD_IMPORTS, "names": LOAD_NAMES,
          "attrs": LOAD_ATTRS, "prefixes": LOAD_PREFIXES}
MAX_REPAIRS = CG.MAX_REPAIRS
LOAD_TIMEOUT_S = 900.0
HEAD_LINES = 5
HEAD_CHARS = 200
MAX_LISTED = 150
README_CHARS = 6000


# ----------------------------------------------------------------------------- task folder view

def is_test_label_file(path: Path, root: Path) -> bool:
    try:
        return _split_of(path, root) == "test" and _is_label_file(path)
    except ValueError:
        return False


def _is_binary(head: bytes) -> bool:
    return b"\x00" in head[:1024]


def _head(path: Path) -> str:
    """First lines of a file (text) or its first bytes (binary) / parquet schema: never the data body."""
    ext = path.suffix.lower()
    if ext in IMAGE_EXT:
        return "(image)"
    if ext in {".parquet", ".pq"}:
        try:
            import pyarrow.parquet as pq
            md = pq.read_metadata(path)
            return f"(parquet: {md.num_rows} rows; columns {list(pq.read_schema(path).names)[:60]})"
        except Exception as e:  # noqa: BLE001
            return f"(parquet, unreadable: {type(e).__name__})"
    if ext in {".zip", ".gz", ".bz2", ".xz", ".npy", ".npz", ".pkl", ".pickle"}:
        with open(path, "rb") as f:
            return f"(binary {ext}; first bytes {f.read(16).hex()})"
    with open(path, "rb") as f:
        raw = f.read(64 * 1024)
    if _is_binary(raw):
        return f"(binary; first bytes {raw[:16].hex()})"
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()[:HEAD_LINES]
    return "\n".join(ln[:HEAD_CHARS] + (" ..." if len(ln) > HEAD_CHARS else "") for ln in lines)


def folder_view(root: Path) -> tuple[list[dict], list[str]]:
    """(listing with headers, hidden test-label files). Folders holding many files of one type are summarised."""
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    hidden = [p.relative_to(root).as_posix() for p in files if is_test_label_file(p, root)]
    files = [p for p in files if p.relative_to(root).as_posix() not in hidden]
    by_dir: dict[Path, list[Path]] = {}
    for p in files:
        by_dir.setdefault(p.parent, []).append(p)
    out: list[dict] = []
    for d, fs in sorted(by_dir.items()):
        if len(fs) > 20:  # e.g. image class folders
            exts = sorted({p.suffix.lower() for p in fs})
            out.append({"folder": d.relative_to(root).as_posix() or ".", "files": len(fs), "extensions": exts,
                        "examples": [p.name for p in fs[:3]], "bytes": sum(p.stat().st_size for p in fs)})
            continue
        for p in fs:
            out.append({"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size})
    shown = 0
    for e in out:
        if "path" in e and shown < 40:
            try:
                e["head"] = _head(root / e["path"])
            except OSError as err:
                e["head"] = f"(unreadable: {err})"
            shown += 1
    if len(out) > MAX_LISTED:
        out = out[:MAX_LISTED] + [{"note": f"{len(out) - MAX_LISTED} more entries not shown"}]
    return out, hidden


def expected_test_rows(root: Path) -> list[int]:
    """Row counts the loaded test frame may have: rows of each test-split table (header or not), else the
    number of images under test-split folders. Empty = nothing to compare with."""
    root = Path(root)
    counts: set[int] = set()
    images = 0
    for p in root.rglob("*"):
        if not p.is_file() or is_test_label_file(p, root) or _split_of(p, root) != "test":
            continue
        ext = p.suffix.lower()
        if ext in IMAGE_EXT:
            images += 1
            continue
        if ext in TABLE_EXT:
            try:
                counts.add(len(_read_table(p)))
            except Exception:  # noqa: BLE001 - fall back to line counts
                pass
        try:
            with open(p, "rb") as f:
                head = f.read(1024)
                if _is_binary(head):
                    continue
                f.seek(0)
                n = sum(1 for line in f if line.strip())
            counts.update({n, n - 1})
        except OSError:
            pass
    if images:
        counts.add(images)
    return sorted(c for c in counts if c > 0)


# ----------------------------------------------------------------------------- runtime guard (worker side)

_GUARD: dict = {"active": False}
_DENY_EVENTS = ("os.remove", "os.unlink", "os.rename", "os.replace", "os.rmdir", "os.mkdir", "os.chmod",
                "os.chown", "os.link", "os.symlink", "os.truncate", "os.utime", "os.chflags", "os.lchmod",
                "os.putenv", "os.unsetenv", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
                "os.forkpty", "os.startfile", "os.kill", "os.killpg", "os.chdir", "subprocess.", "shutil.",
                "ctypes.", "socket.", "winreg.", "_winapi.", "sqlite3.", "webbrowser.", "urllib.Request",
                "http.client.", "ftplib.", "smtplib.", "pickle.", "sys.addaudithook", "cpython.run_", "msvcrt.")
# not denied: marshal.* (every .pyc import), sys._getframe (pandas warnings); generated code reaches neither
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _norm(p) -> str:
    if isinstance(p, bytes):
        p = os.fsdecode(p)
    return os.path.normcase(os.path.abspath(os.fspath(p)))


def _inside(path: str, roots: list[str]) -> bool:
    return any(path == r or path.startswith(r.rstrip("\\/") + os.sep) for r in roots)


def _check_read(path, cfg: dict) -> None:
    if isinstance(path, int) or path is None:
        return
    p = _norm(path)
    if _inside(p, cfg["task"]):
        if p in cfg["deny"]:
            raise PermissionError(f"loader: {os.fspath(path)} looks like a test label file; it is never read")
        return
    if _inside(p, cfg["lib"]):
        return
    raise PermissionError(f"loader: access outside the task folder is not allowed: {os.fspath(path)}")


def install_guard(task_root: Path, deny: list[str]) -> None:
    """Audit hook + wrapped pyarrow/numpy readers. Enforced while _GUARD['active'] (the generated function runs);
    audit hooks cannot be removed, and generated code cannot reach this module's globals."""
    libs = {sys.prefix, sys.base_prefix, sys.exec_prefix, str(Path(__file__).resolve().parent)}
    cfg = {"task": [_norm(task_root)], "deny": {_norm(Path(task_root) / d) for d in deny},
           "lib": sorted(_norm(p) for p in libs)}

    def hook(event: str, args: tuple) -> None:
        if not _GUARD["active"]:
            return
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                (mode is None and isinstance(flags, int) and flags & _WRITE_FLAGS)
            if writing:
                raise PermissionError(f"loader: writing files is not allowed ({path})")
            _check_read(path, cfg)
        elif event in ("os.listdir", "os.scandir", "glob.glob", "os.walk"):
            if args and args[0] is not None:
                _check_read(args[0] if event != "glob.glob" else os.path.dirname(str(args[0])) or ".", cfg)
        elif event.startswith(_DENY_EVENTS):
            raise PermissionError(f"loader: {event} is not allowed")

    sys.addaudithook(hook)

    def checked(fn, pickle_off: bool = False):
        def wrapper(path, *a, **k):
            if _GUARD["active"]:
                if isinstance(path, (str, bytes, os.PathLike)):
                    _check_read(path, cfg)
                if pickle_off:
                    k["allow_pickle"] = False
            return fn(path, *a, **k)
        return wrapper

    for name in ("read_parquet", "read_feather", "read_orc"):  # pyarrow opens files in C++, outside the hook
        setattr(pd, name, checked(getattr(pd, name)))
    np.load = checked(np.load, pickle_off=True)


def _to_parquet(df: pd.DataFrame, path: Path) -> None:
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    try:
        df.to_parquet(path)
    except Exception:  # noqa: BLE001 - mixed object columns: strings (None kept)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and v != v) else str(v))
        df.to_parquet(path)


def load_worker(attempt_dir: Path) -> int:
    """Sandboxed: compile, guard, run load(), check the basic shape, write frames + loadrun.json."""
    attempt_dir = Path(attempt_dir)
    out: dict = {"ok": False}
    try:
        req = json.loads((attempt_dir / "request.json").read_text(encoding="utf-8"))
        source = (attempt_dir / "code.py").read_text(encoding="utf-8")
        CG.static_check(source, KIND, POLICY)
        import pyarrow.parquet  # noqa: F401 - readers loaded before the guard closes the file system
        install_guard(Path(req["root"]), req["deny"])
        t0 = time.time()
        _GUARD["active"] = True  # also while the module's top level runs (a constant could call open)
        try:
            fn = CG.compile_function(source, KIND, POLICY)
            res = fn(str(req["root"]))
        finally:
            _GUARD["active"] = False
        secs = round(time.time() - t0, 2)
        if not isinstance(res, dict):
            raise CG.CodegenRejected("contract", f"load must return a dict, got {type(res).__name__}")
        for k in ("train", "test"):
            if not isinstance(res.get(k), pd.DataFrame):
                raise CG.CodegenRejected("contract", f"load()[{k!r}] must be a DataFrame")
        if res.get("val") is not None and not isinstance(res["val"], pd.DataFrame):
            raise CG.CodegenRejected("contract", "load()['val'] must be a DataFrame or missing")
        for k, v in (("train", res["train"]), ("test", res["test"]), ("val", res.get("val"))):
            if v is None:
                continue
            names = [str(c) for c in v.columns]
            if len(set(names)) != len(names):
                raise CG.CodegenRejected("contract", f"{k} has duplicate column names")
            _to_parquet(v.reset_index(drop=True), attempt_dir / f"out_{k}.parquet")
        meta = {k: res.get(k) for k in ("target", "id_col", "feature_cols")}
        meta = {k: (None if v is None else ([str(x) for x in v] if isinstance(v, (list, tuple)) else str(v)))
                for k, v in meta.items()}
        out.update(ok=True, seconds=secs, has_val=res.get("val") is not None, **meta,
                   rows={k: len(res[k]) for k in ("train", "val", "test") if res.get(k) is not None})
    except CG.CodegenRejected as e:
        out.update(stage=e.stage, error=e.message, traceback=traceback.format_exc())
    except BaseException as e:  # noqa: BLE001 - every failure is a gate result
        out.update(stage="dry_run", error=f"{type(e).__name__}: {str(e)[:1500]}", traceback=traceback.format_exc())
    from .state import atomic_write_json
    atomic_write_json(attempt_dir / "loadrun.json", out)
    return 0 if out["ok"] else 1


def run_loader(attempt_dir: Path, timeout_s: float = LOAD_TIMEOUT_S, mem_cap_gb: float | None = None) -> dict:
    """Parent side: load_worker in the sandbox; the whole process tree is killed at the timeout."""
    from .sandbox import Sandbox
    attempt_dir = Path(attempt_dir)
    (attempt_dir / "loadrun.json").unlink(missing_ok=True)
    box = Sandbox(mem_cap_gb=mem_cap_gb)
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(attempt_dir / "loadrun_log.txt", "w", encoding="utf-8") as log:
        proc = box.popen(["-m", "superagent.loadgen", str(attempt_dir.resolve())], cwd=attempt_dir, stdout=log,
                         env=env)
        try:
            proc.wait(timeout=timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            box.kill_tree()
            timed_out = True
        finally:
            box.close()
    secs = round(time.time() - t0, 2)
    if timed_out:
        return {"ok": False, "stage": "dry_run", "error": f"killed at the {timeout_s:.0f} s loader limit",
                "seconds": secs}
    p = attempt_dir / "loadrun.json"
    if not p.exists():
        tail = "\n".join((attempt_dir / "loadrun_log.txt").read_text(encoding="utf-8", errors="replace")
                         .splitlines()[-CG.TRACE_LINES:])
        return {"ok": False, "stage": "dry_run", "error": "loader crashed without a result", "traceback": tail,
                "seconds": secs}
    return json.loads(p.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- contract (parent side)

def finish_frames(task_dir: Path, root: Path, attempt_dir: Path, run: dict) -> LoadedTask:
    """Gate 4: turn the worker's frames into a LoadedTask through the same _finish/validate_contract as the
    built-in reader. Raises CodegenRejected('contract', ...)."""
    attempt_dir = Path(attempt_dir)
    target = run.get("target")
    train = pd.read_parquet(attempt_dir / "out_train.parquet")
    test = pd.read_parquet(attempt_dir / "out_test.parquet")
    val = pd.read_parquet(attempt_dir / "out_val.parquet") if run.get("has_val") else None
    if not target:
        raise CG.CodegenRejected("contract", "load()['target'] (the label column name) is missing")
    if target not in train.columns:
        raise CG.CodegenRejected("contract", f"label column {target!r} is not in train (columns: "
                                             f"{list(train.columns)[:20]})")
    if target in test.columns or TARGET_COL in test.columns:
        raise CG.CodegenRejected("contract", f"test must not contain the label column {target!r}")
    if val is not None and target not in val.columns:
        raise CG.CodegenRejected("contract", f"label column {target!r} is not in val")
    for k, f in (("train", train), ("val", val)):
        if f is not None and f[target].isna().any():
            raise CG.CodegenRejected("contract", f"{int(f[target].isna().sum())} {k} rows have no label; "
                                                 "labels must line up with the feature rows, one per row")
    if len(train) == 0 or len(test) == 0:
        raise CG.CodegenRejected("contract", f"empty frame: train {len(train)} rows, test {len(test)} rows")
    expected = expected_test_rows(root)
    if expected and len(test) not in expected:
        raise CG.CodegenRejected("contract", f"test has {len(test)} rows; the test files in the folder have "
                                             f"{expected[:6]} rows")
    id_col = run.get("id_col")
    if id_col and id_col not in test.columns:
        raise CG.CodegenRejected("contract", f"id_col {id_col!r} is not a test column")
    # image paths relative to the task folder -> absolute (the runners open them later)
    for f in (train, val, test):
        if f is None:
            continue
        for c in f.columns:
            s = f[c]
            if s.dtype == object and len(s.dropna()) and \
                    s.dropna().astype(str).str.lower().str.endswith(tuple(IMAGE_EXT)).mean() > 0.9:
                f[c] = s.map(lambda v: v if v is None or Path(str(v)).is_absolute() else str((root / str(v)).resolve()))
    frames = {"train": train.rename(columns={target: TARGET_COL}), "test": test}
    if val is not None:
        frames["val"] = val.rename(columns={target: TARGET_COL})
    readme = _read_readme(root)
    feature_cols = run.get("feature_cols")
    if feature_cols:
        bad = [c for c in feature_cols if c not in frames["train"].columns or c == target]
        if bad:
            raise CG.CodegenRejected("contract", f"feature_cols not in train (or the label): {bad[:10]}")
    else:
        cols = [c for c in frames["train"].columns if c != TARGET_COL and c != id_col]
        feature_cols = _inputs_from_readme(readme, cols) or cols
    sources = {"layout": "generated_loader", "loader": {"attempt": attempt_dir.name}}
    warnings: list[str] = ["loaded by a generated loader (3.3)"]
    try:
        lt = _finish(task_dir, frames, readme, _read_meta_json(root), warnings, sources, target_name=str(target),
                     feature_cols=list(feature_cols))
    except TaskContractError as e:
        raise CG.CodegenRejected("contract", str(e)) from None
    if id_col and lt.spec.id_col != id_col:
        if test[id_col].duplicated().any():
            raise CG.CodegenRejected("contract", f"id_col {id_col!r} has duplicate values in test")
        lt.spec.id_col = id_col
        lt.spec.feature_cols = [c for c in lt.spec.feature_cols if c != id_col]
    return lt


# ----------------------------------------------------------------------------- the attempt loop (parent)

SYSTEM_PROMPT = """You write ONE Python function that loads a classification task folder for an AutoML agent.
The agent's own reader could not load this folder. The function is checked in this order: it must parse; only
the allowed imports; it runs once on the whole folder in a sandbox (read-only access to the task folder only, no
network, no processes) and is killed after {timeout} seconds; its result is checked against the contract.

Contract:
def load(task_dir: str) -> dict
  Return {{"train": DataFrame, "test": DataFrame, "val": DataFrame or None, "target": "<label column>",
          "id_col": "<test ID column>" or None, "feature_cols": [...] or None}}
  - train (and val, if the folder has a labelled validation split) hold the feature columns AND the label column
    named by "target"; one row per example, labels lined up with their feature rows (no missing labels).
  - test holds the same feature columns and NO label column. Keep every test row, in file order.
  - Test labels are not in the folder; never look for them.
  - Image tasks: one column with image file paths (absolute, or relative to task_dir).
  - feature_cols: only if the README restricts the inputs; otherwise None (all columns except label and id).

Rules: top level holds only imports, constants and function definitions. Allowed imports: {imports}.
Only read files (open in read mode, pandas read_csv/read_json/read_parquet/..., json, csv, zipfile without
extracting). Build paths from task_dir. No writing, no eval/exec/getattr, no dunder or private attributes.
Reply with only a JSON object: {{"code": "<python source>", "rationale": "..."}}
"""


class LoaderSynth:
    """One loader synthesis for a task folder, with up to MAX_REPAIRS repairs."""

    def __init__(self, task_dir: Path, run_dir: Path, llm, *, timeout_s: float = LOAD_TIMEOUT_S,
                 max_repairs: int = MAX_REPAIRS, max_tokens: int = 4000, mem_cap_gb: float | None = None):
        self.task_dir = Path(task_dir).resolve()
        self.run_dir = Path(run_dir)
        self.dir = self.run_dir / "loader"
        self.llm = llm
        self.timeout_s, self.max_repairs, self.max_tokens = float(timeout_s), int(max_repairs), int(max_tokens)
        self.mem_cap_gb = mem_cap_gb
        self.root = _extract_zips(self.task_dir, self.run_dir / "work")

    def messages(self, reason: str) -> tuple[list[dict], list[str]]:
        listing, hidden = folder_view(self.root)
        system = SYSTEM_PROMPT.format(timeout=int(self.timeout_s), imports=", ".join(sorted(LOAD_IMPORTS)))
        readme = _read_readme(self.root)
        user = {"why": reason[:1500], "readme": readme[:README_CHARS] + (" ..." if len(readme) > README_CHARS else ""),
                "files": listing}
        return ([{"role": "system", "content": system},
                 {"role": "user", "content": json.dumps(user, indent=1, default=str)}], hidden)

    def _ask(self, role: str, messages: list[dict], purpose: str) -> tuple[str | None, str | None]:
        res = self.llm.chat(role, messages, max_tokens=self.max_tokens, temperature=0.2, purpose=purpose,
                            schema=CG.CodeAnswer)
        if res.parsed is None:
            return None, res.error or "no valid answer"
        return res.parsed.code, None

    def attempt(self, reason: str, source: str | None = None) -> tuple[LoadedTask | None, dict]:
        """(LoadedTask or None, summary). Writes loader/outcome.json (and accepted.json on success)."""
        from .state import append_jsonl, atomic_write_json
        self.dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        msgs, hidden = self.messages(reason)
        atomic_write_json(self.dir / "prompt.json", msgs)
        error: str | None = None
        if source is None:
            source, error = self._ask("pro", msgs, "loader")
        attempts: list[dict] = []
        lt: LoadedTask | None = None
        for n in range(self.max_repairs + 1):
            adir = self.dir / f"a{n}"
            adir.mkdir(parents=True, exist_ok=True)
            rec: dict[str, Any] = {"attempt": n, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if source is None:
                rec.update(stage="llm", outcome="no_code", error=(error or "")[:500])
                attempts.append(rec)
                append_jsonl(self.dir / "attempts.jsonl", rec)
                break
            (adir / "code.py").write_text(source, encoding="utf-8")
            rec["code_sha"] = CG._code_sha(source)
            fail: dict | None = None
            try:
                CG.static_check(source, KIND, POLICY)
            except CG.CodegenRejected as e:
                fail = {"stage": e.stage, "error": e.message, "traceback": ""}
            if fail is None:
                atomic_write_json(adir / "request.json", {"root": str(self.root), "deny": hidden})
                run = run_loader(adir, self.timeout_s, self.mem_cap_gb)
                rec["seconds"] = run.get("seconds")
                if not run.get("ok"):
                    fail = {"stage": run.get("stage", "dry_run"), "error": run.get("error", ""),
                            "traceback": run.get("traceback", "")}
                else:
                    try:
                        lt = finish_frames(self.task_dir, self.root, adir, run)
                    except CG.CodegenRejected as e:
                        fail = {"stage": e.stage, "error": e.message, "traceback": ""}
            if fail is None:
                rec.update(stage="contract", outcome="accepted", rows=lt.spec.n_rows, modality=lt.spec.modality,
                           n_classes=lt.spec.n_classes)
                attempts.append(rec)
                append_jsonl(self.dir / "attempts.jsonl", rec)
                atomic_write_json(adir / "outcome.json", rec)
                break
            rec.update(stage=fail["stage"], outcome="rejected", error=fail["error"][:1500],
                       traceback=CG._trace(fail["traceback"]))
            attempts.append(rec)
            append_jsonl(self.dir / "attempts.jsonl", rec)
            atomic_write_json(adir / "outcome.json", rec)
            if n == self.max_repairs:
                break
            repair = msgs + [{"role": "assistant", "content": CG.echo_code(source)},  # raw, see CG.echo_code
                             {"role": "user", "content": f"Your loader failed the `{fail['stage']}` check:\n"
                                                         f"{fail['error']}\n\nTraceback (last {CG.TRACE_LINES} "
                                                         f"lines):\n{CG._trace(fail['traceback'])}\n\nReturn a "
                                                         "corrected function as the same JSON object."}]
            source, error = self._ask("flash", repair, "loader_repair")
        last = attempts[-1] if attempts else {}
        summary = {"accepted": lt is not None, "attempts": len(attempts), "repairs": max(0, len(attempts) - 1),
                   "final_stage": last.get("stage"), "final_error": last.get("error"),
                   "code_sha": last.get("code_sha"), "minutes": round((time.time() - t0) / 60, 3),
                   "reason": reason[:500], "hidden_files": hidden}
        if lt is not None:
            lt.spec.sources["loader"].update(attempts=len(attempts), code_sha=last.get("code_sha"))
            atomic_write_json(self.dir / "accepted.json", {"attempt": f"a{len(attempts) - 1}",
                                                           "code_sha": last.get("code_sha")})
        atomic_write_json(self.dir / "outcome.json", summary)
        return lt, summary


def reload_accepted(task_dir: Path, run_dir: Path) -> LoadedTask | None:
    """A resumed run: rebuild the LoadedTask from the accepted attempt's frames (no LLM, no re-run)."""
    acc = Path(run_dir) / "loader" / "accepted.json"
    if not acc.exists():
        return None
    a = json.loads(acc.read_text(encoding="utf-8"))
    adir = Path(run_dir) / "loader" / a["attempt"]
    run = json.loads((adir / "loadrun.json").read_text(encoding="utf-8"))
    root = _extract_zips(Path(task_dir).resolve(), Path(run_dir) / "work")
    lt = finish_frames(Path(task_dir).resolve(), root, adir, run)
    lt.spec.sources["loader"].update(code_sha=a.get("code_sha"), reloaded=True)
    return lt


def load_or_synthesize(task_dir: Path, run_dir: Path, llm_factory=None, log=None) -> LoadedTask:
    """The load stage's entry point. Built-in reader first; loader synthesis when it raises or guesses the target
    and `llm_factory` (-> (client, None) or (None, reason)) is given. Without an LLM the built-in result (or its
    error) stands."""
    task_dir, run_dir = Path(task_dir).resolve(), Path(run_dir)
    log = log or (lambda m: None)
    lt = reload_accepted(task_dir, run_dir)
    if lt is not None:
        log("load: generated loader reused (loader/accepted.json)")
        return lt
    builtin: LoadedTask | None = None
    try:
        builtin = load_task(task_dir, work_dir=run_dir / "work")
        doubtful = [w for w in builtin.spec.warnings if w.startswith("target not stated")]
        if not doubtful:
            return builtin
        reason = "the built-in reader loaded the folder but had to guess the label column: " + doubtful[0]
        err: Exception | None = None
    except UnknownMetricError:
        raise  # the task names a metric we cannot compute: a loader cannot fix that (fault case 12)
    except Exception as e:  # noqa: BLE001 - any other reader failure is a reason to try synthesis
        err = e
        reason = f"the built-in reader failed: {type(e).__name__}: {str(e)[:800]}"
    if llm_factory is None:
        if builtin is not None:
            return builtin
        raise err
    if (run_dir / "loader" / "outcome.json").exists():  # synthesis failed earlier: do not pay for it again
        log("load: loader synthesis failed earlier (loader/outcome.json); not retried")
        if builtin is not None:
            return builtin
        raise TaskContractError(f"{reason}; loader synthesis failed earlier") from err
    try:
        client, why = llm_factory()
    except Exception as e:  # noqa: BLE001
        client, why = None, f"{type(e).__name__}: {str(e)[:300]}"
    if client is None:
        log(f"load: loader synthesis unavailable ({why})")
        if builtin is not None:
            return builtin
        raise TaskContractError(f"{reason}; loader synthesis unavailable: {why}") from err
    log(f"load: {reason[:200]}; loader synthesis")
    lt, summary = LoaderSynth(task_dir, run_dir, client).attempt(reason)
    if lt is not None:
        log(f"load: generated loader accepted after {summary['attempts']} attempt(s)")
        return lt
    log(f"load: loader synthesis failed ({summary['final_stage']}: {str(summary['final_error'])[:150]})")
    if builtin is not None:
        return builtin
    raise TaskContractError(f"{reason}; loader synthesis failed after {summary['attempts']} attempt(s): "
                            f"{summary['final_stage']}: {str(summary['final_error'])[:300]}") from err


if __name__ == "__main__":
    sys.exit(load_worker(Path(sys.argv[1])))
