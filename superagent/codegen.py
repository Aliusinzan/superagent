"""Codegen escape hatch (module 3.2): the LLM writes ONE function of an allowed signature.

Kinds (the `load` kind is loader synthesis, module 3.3, in loadgen.py; it reuses these gates with its own policy):
    make_features(df: pd.DataFrame) -> pd.DataFrame
        New columns only, one output row per input row, same order. Each row is computed from that row alone
        (checked: the function on the whole sample must equal the function on its two halves), so it needs no
        fitting and cannot see other rows, labels or test data. Columns are added as `gen_<name>` to a tabular
        pipeline (gbdt, mixed_gbdt, linear) and fitted inside every fold like any other column.
    augment(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]
        Extra training rows, applied to the training rows of each fold only (never to validation or test rows).
        Must keep every column, keep or grow the row count (at most 5x) and return valid class indices.

Gates, in order (every attempt saved under `<run>/codegen/<exp_id>/a<n>/` with its outcome, and one line per
attempt in `<run>/codegen/attempts.jsonl`):
    1. ast        the source parses; top level holds only imports, constants and function definitions; the
                  required function exists with the right number of arguments; no forbidden builtins
                  (eval, exec, open, getattr, ...), no dunder attributes, no file I/O attributes
                  (read_csv, to_parquet, np.load, ...)
    2. imports    every import is on the allow-list (numpy, pandas, math, re, ...)
    3. dry run    the function runs in the sandbox (3.1: job memory cap, no network, own folder) on 2% of the
                  training rows; killed at 60 seconds (an endless loop ends here)
    4. shape      output checks in the same dry run: type, rows, columns, no inf, no all-missing column,
                  row independence (make_features) / valid labels (augment)
    5. cv         full cross-validation of the base config with the function (the normal executor, sandboxed)
    6. gate       paired-fold win over the incumbent (evaluate.paired_gate). A loss is an outcome, not repaired.
Gates 1-5 failing ask the LLM (role `flash`) for a repair with the error and the traceback cut to 40 lines; at
most three repairs. The gate result decides `accepted`; the experiment and its codegen record go to
`experiments.jsonl` (one line per exp_id).

The fitted model pickles the function's SOURCE, not the function, and recompiles it on load through the same
gate 1-2 checks and a restricted import hook, so a packaged solution needs no extra module file.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

KINDS = ("make_features", "augment")
ARGS = {"make_features": 1, "augment": 2}
SIGNATURES = {
    "make_features": "def make_features(df: pd.DataFrame) -> pd.DataFrame",
    "augment": "def augment(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]",
}
ALLOWED_IMPORTS = frozenset({"numpy", "pandas", "math", "re", "string", "itertools", "collections", "functools",
                             "statistics", "datetime", "unicodedata", "typing", "operator", "heapq", "bisect"})
FORBIDDEN_NAMES = frozenset({"eval", "exec", "compile", "open", "__import__", "input", "globals", "locals", "vars",
                             "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "memoryview",
                             "help", "object", "super", "classmethod", "staticmethod", "property"})
# file and process I/O reachable from numpy / pandas objects
FORBIDDEN_ATTRS = frozenset({"load", "save", "savez", "savez_compressed", "fromfile", "tofile", "loadtxt",
                             "savetxt", "genfromtxt", "memmap", "fromregex", "DataSource", "ctypeslib", "testing",
                             "lib", "f2py", "distutils", "eval", "query", "pipe", "style", "plot", "io",
                             "format", "format_map"})  # str.format can read dunder attributes
FORBIDDEN_ATTR_PREFIXES = ("read_", "to_csv", "to_parquet", "to_pickle", "to_json", "to_excel", "to_sql",
                           "to_hdf", "to_feather", "to_html", "to_xml", "to_clipboard", "to_stata", "to_latex",
                           "to_markdown", "to_orc", "to_string", "_")
MAX_REPAIRS = 3
DRY_RUN_S = 60.0
DRY_FRAC = 0.02
DRY_MIN_ROWS = 100
DRY_MAX_ROWS = 5000
TRACE_LINES = 40
MAX_NEW_COLS = 50
MAX_AUGMENT_FACTOR = 5
PREFIX = "gen_"
TABULAR_FAMILIES = ("gbdt", "mixed_gbdt", "linear")


class CodegenRejected(Exception):
    def __init__(self, stage: str, message: str, tb: str = ""):
        super().__init__(f"{stage}: {message}")
        self.stage, self.message, self.tb = stage, message, tb


# ----------------------------------------------------------------------------- gates 1-2: static checks

def static_check(source: str, kind: str, policy: dict | None = None) -> None:
    """Gates 1 (ast) and 2 (imports). Raises CodegenRejected; the code never runs here.

    `policy` (loader synthesis, loadgen.py) replaces the kind's signature and the allow/deny lists:
    {"signature", "n_args", "imports", "names", "attrs", "prefixes"}."""
    if policy is None:
        if kind not in KINDS:
            raise CodegenRejected("ast", f"unknown kind {kind!r}; allowed: {list(KINDS)}")
        policy = {"signature": SIGNATURES[kind], "n_args": ARGS[kind], "imports": ALLOWED_IMPORTS,
                  "names": FORBIDDEN_NAMES, "attrs": FORBIDDEN_ATTRS, "prefixes": FORBIDDEN_ATTR_PREFIXES}
    signature, imports = policy["signature"], policy["imports"]
    names, attrs, prefixes = policy["names"], policy["attrs"], tuple(policy["prefixes"])
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise CodegenRejected("ast", f"syntax error line {e.lineno}: {e.msg}") from None
    found = None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            if isinstance(node, ast.FunctionDef) and node.name == kind:
                found = node
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        raise CodegenRejected("ast", f"line {node.lineno}: only imports, constants and function definitions "
                                     f"are allowed at top level, not {type(node).__name__}")
    if found is None:
        raise CodegenRejected("ast", f"no top-level function `{kind}`; required: {signature}")
    n_args = len(found.args.posonlyargs) + len(found.args.args)
    if n_args != policy["n_args"] or found.args.vararg or found.args.kwarg:
        raise CodegenRejected("ast", f"`{kind}` must take exactly {policy['n_args']} positional argument(s): "
                                     f"{signature}")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                raise CodegenRejected("imports", f"line {node.lineno}: relative imports are not allowed")
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] not in imports:
                    raise CodegenRejected("imports", f"line {node.lineno}: import of {m!r} is not allowed; "
                                                     f"allowed: {sorted(imports)}")
        elif isinstance(node, ast.Name) and node.id in names:
            raise CodegenRejected("ast", f"line {node.lineno}: name {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute):
            a = node.attr
            if a in attrs or a.startswith(prefixes):
                raise CodegenRejected("ast", f"line {node.lineno}: attribute {a!r} is not allowed "
                                             "(file I/O, private or dunder access)")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.ClassDef)):
            raise CodegenRejected("ast", f"line {node.lineno}: {type(node).__name__} is not allowed")


def _import_guard(allowed: frozenset):
    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        if level or name.split(".")[0] not in allowed:
            raise ImportError(f"import of {name!r} is not allowed in generated code")
        return __import__(name, globals, locals, fromlist, level)
    return _guarded_import


_guarded_import = _import_guard(ALLOWED_IMPORTS)


def _safe_builtins(names: frozenset = FORBIDDEN_NAMES, imports: frozenset = ALLOWED_IMPORTS) -> dict:
    b = {k: v for k, v in vars(builtins).items() if k not in names}
    b["__import__"] = _guarded_import if imports is ALLOWED_IMPORTS else _import_guard(imports)
    return b


def compile_function(source: str, kind: str, policy: dict | None = None):
    """Static checks, then exec in a namespace with restricted builtins; return the function."""
    static_check(source, kind, policy)
    b = _safe_builtins() if policy is None else _safe_builtins(policy["names"], policy["imports"])
    ns: dict = {"__builtins__": b, "__name__": "sa_generated"}
    exec(compile(source, "<generated>", "exec"), ns)  # noqa: S102 - gated source (static_check) only
    fn = ns.get(kind)
    if not callable(fn):
        raise CodegenRejected("ast", f"`{kind}` is not a function after loading")
    return fn


# ----------------------------------------------------------------------------- gate 4: output checks

def _frame_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = x.astype(float), y.astype(float)
            if not np.allclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True):
                return False
        elif not (pd.Series(x).astype(str).to_numpy() == pd.Series(y).astype(str).to_numpy()).all():
            return False
    return True


def check_features(out, X: pd.DataFrame) -> pd.DataFrame:
    """Validate a make_features output; return it with `gen_` names and the input's index."""
    if not isinstance(out, pd.DataFrame):
        raise CodegenRejected("shape", f"make_features must return a DataFrame, got {type(out).__name__}")
    if len(out) != len(X):
        raise CodegenRejected("shape", f"make_features returned {len(out)} rows for {len(X)} input rows")
    if not 1 <= out.shape[1] <= MAX_NEW_COLS:
        raise CodegenRejected("shape", f"make_features must return 1 to {MAX_NEW_COLS} new columns, "
                                       f"got {out.shape[1]}")
    names = [PREFIX + re.sub(r"[^0-9A-Za-z_]", "_", str(c))[:60] for c in out.columns]  # GBDT-safe names
    if len(set(names)) != len(names):
        raise CodegenRejected("shape", "make_features returned duplicate column names (after keeping only "
                                       "letters, digits and _)")
    out = out.copy()
    out.columns = names
    out.index = X.index
    for c in out.columns:
        s = out[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = out[c] = s.astype(object)
        if pd.api.types.is_bool_dtype(s):
            s = out[c] = s.astype("float32")
        if pd.api.types.is_numeric_dtype(s):
            v = s.to_numpy(dtype=float)
            if np.isinf(v).any():
                raise CodegenRejected("shape", f"column {c!r} has infinite values")
        elif not pd.api.types.is_object_dtype(s) and not pd.api.types.is_string_dtype(s):
            raise CodegenRejected("shape", f"column {c!r} has dtype {s.dtype}; use numbers, booleans or strings")
        else:
            out[c] = s.astype(object).where(s.notna(), None).map(lambda v: v if v is None else str(v))
        if len(out) and out[c].isna().all():
            raise CodegenRejected("shape", f"column {c!r} is missing on every row")
    return out


def check_augment(out, X: pd.DataFrame, y: np.ndarray, n_classes: int) -> tuple[pd.DataFrame, np.ndarray]:
    if not (isinstance(out, tuple) and len(out) == 2):
        raise CodegenRejected("shape", "augment must return a tuple (X, y)")
    X2, y2 = out
    if not isinstance(X2, pd.DataFrame):
        raise CodegenRejected("shape", f"augment must return a DataFrame as X, got {type(X2).__name__}")
    y2 = np.asarray(y2)
    if y2.ndim != 1 or len(y2) != len(X2):
        raise CodegenRejected("shape", f"augment returned y of shape {y2.shape} for {len(X2)} rows")
    if not len(X) <= len(X2) <= MAX_AUGMENT_FACTOR * max(1, len(X)):
        raise CodegenRejected("shape", f"augment must keep or grow the rows (at most {MAX_AUGMENT_FACTOR}x): "
                                       f"{len(X)} -> {len(X2)}")
    missing = [c for c in X.columns if c not in X2.columns]
    if missing:
        raise CodegenRejected("shape", f"augment dropped columns {missing[:5]}")
    try:
        yi = y2.astype(float)
    except (TypeError, ValueError):
        raise CodegenRejected("shape", "augment returned non-numeric labels") from None
    if np.isnan(yi).any() or (yi != np.round(yi)).any() or yi.min() < 0 or yi.max() >= n_classes:
        raise CodegenRejected("shape", f"augment labels must be class indices 0..{n_classes - 1}")
    for c in X2.columns:
        if pd.api.types.is_numeric_dtype(X2[c]) and np.isinf(X2[c].to_numpy(dtype=float)).any():
            raise CodegenRejected("shape", f"augmented column {c!r} has infinite values")
    return X2[list(X.columns)].reset_index(drop=True), yi.astype(int)


def apply_features(fn, X: pd.DataFrame) -> pd.DataFrame:
    return check_features(fn(X.copy()), X)


# ----------------------------------------------------------------------------- the fitted model

class GeneratedModel:
    """A tabular pipeline with one generated function: make_features adds `gen_` columns (train and predict),
    augment adds training rows (fit only). Pickles the source and recompiles it on load."""

    def __init__(self, spec, generated: dict, inner: dict):
        from .pipelines import build
        if inner.get("family") not in TABULAR_FAMILIES:
            raise ValueError(f"generated code needs a tabular family {TABULAR_FAMILIES}, got {inner.get('family')!r}")
        kind = generated.get("kind")
        if kind not in KINDS:
            raise ValueError(f"generated kind must be one of {KINDS}, got {kind!r}")
        self.spec, self.inner = spec, dict(inner)
        self.kind, self.source = kind, str(generated["source"])
        self.gen_id = generated.get("id")
        self.fn = compile_function(self.source, kind)
        self.columns: list[str] = []
        build(self.inner, spec)  # validate the inner config now

    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop("fn", None)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self.fn = compile_function(self.source, self.kind)

    def fit(self, X, y):
        from .features import _OpsSpecView
        from .pipelines import build
        y = np.asarray(y)
        if self.kind == "make_features":
            T = apply_features(self.fn, X)
            self.columns = list(T.columns)
            self.model = build(self.inner, _OpsSpecView(self.spec, self.columns))
            self.model.fit(pd.concat([X, T], axis=1), y)
        else:
            X2, y2 = check_augment(self.fn(X.copy(), y.copy()), X, y, self.spec.n_classes)
            self.model = build(self.inner, self.spec).fit(X2, y2)
        return self

    def predict_proba(self, X):
        if self.kind == "make_features":
            T = apply_features(self.fn, X)
            for c in self.columns:  # a column the training rows had but these rows did not produce
                if c not in T.columns:
                    T[c] = np.nan
            return self.model.predict_proba(pd.concat([X, T[self.columns]], axis=1))
        return self.model.predict_proba(X)


# ----------------------------------------------------------------------------- gate 3: dry run (worker)

def dry_run_worker(attempt_dir: Path) -> int:
    """Sandboxed: run the function on the sample, check its output, write dryrun.json."""
    attempt_dir = Path(attempt_dir)
    out: dict = {"ok": False}
    try:
        req = json.loads((attempt_dir / "request.json").read_text(encoding="utf-8"))
        kind = req["kind"]
        source = (attempt_dir / "code.py").read_text(encoding="utf-8")
        sample = pd.read_parquet(attempt_dir / "sample.parquet")
        X = sample[req["feature_cols"]]
        t0 = time.time()
        fn = compile_function(source, kind)
        if kind == "make_features":
            T = apply_features(fn, X)
            half = len(X) // 2
            if half >= 1:  # row independence: f(all) == f(first half) ++ f(second half)
                parts = pd.concat([apply_features(fn, X.iloc[:half]), apply_features(fn, X.iloc[half:])])
                if list(parts.columns) != list(T.columns) or not _frame_equal(T, parts):
                    raise CodegenRejected("shape", "make_features must compute each row from that row alone: "
                                                   "its output on the sample differs from its output on the two "
                                                   "halves of the sample (it uses other rows, e.g. frame-wide "
                                                   "statistics or ranks)")
            out.update(columns=list(T.columns), dtypes={c: str(T[c].dtype) for c in T.columns},
                       nan_frac={c: round(float(T[c].isna().mean()), 4) for c in T.columns})
        else:
            y = sample[req["target_col"]].to_numpy()
            X2, y2 = check_augment(fn(X.copy(), y.copy()), X, y, int(req["n_classes"]))
            out.update(rows_in=len(X), rows_out=len(X2))
        out.update(ok=True, rows=len(X), seconds=round(time.time() - t0, 2))
    except CodegenRejected as e:
        out.update(stage=e.stage, error=e.message, traceback=traceback.format_exc())
    except BaseException as e:  # noqa: BLE001 - every failure is a gate result
        out.update(stage="dry_run", error=f"{type(e).__name__}: {str(e)[:1500]}", traceback=traceback.format_exc())
    from .state import atomic_write_json
    atomic_write_json(attempt_dir / "dryrun.json", out)
    return 0 if out["ok"] else 1


def dry_run(attempt_dir: Path, timeout_s: float = DRY_RUN_S, mem_cap_gb: float | None = None) -> dict:
    """Parent side: run dry_run_worker in the sandbox with a hard timeout (whole process tree killed)."""
    from .sandbox import Sandbox
    attempt_dir = Path(attempt_dir)
    (attempt_dir / "dryrun.json").unlink(missing_ok=True)
    box = Sandbox(mem_cap_gb=mem_cap_gb)
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(attempt_dir / "dryrun_log.txt", "w", encoding="utf-8") as log:
        proc = box.popen(["-m", "superagent.codegen", str(attempt_dir.resolve())], cwd=attempt_dir, stdout=log,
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
        return {"ok": False, "stage": "dry_run", "error": f"killed at the {timeout_s:.0f} s dry-run limit "
                                                          "(endless loop or far too slow)", "seconds": secs}
    p = attempt_dir / "dryrun.json"
    if not p.exists():
        tail = "\n".join((attempt_dir / "dryrun_log.txt").read_text(encoding="utf-8", errors="replace")
                         .splitlines()[-TRACE_LINES:])
        return {"ok": False, "stage": "dry_run", "error": "dry run crashed without a result", "traceback": tail,
                "seconds": secs}
    res = json.loads(p.read_text(encoding="utf-8"))
    res["seconds_total"] = secs
    return res


# ----------------------------------------------------------------------------- the attempt loop (parent)

def _record(run_dir: Path, rec: dict) -> None:
    """One line per attempt in codegen/attempts.jsonl and in the run log (stdout)."""
    from .state import append_jsonl
    append_jsonl(run_dir / "codegen" / "attempts.jsonl", rec)
    err = f": {str(rec.get('error'))[:160]}" if rec.get("error") else ""
    print(f"[{time.strftime('%H:%M:%S')}] codegen {rec.get('exp_id')} attempt {rec.get('attempt')} "
          f"({rec.get('kind')}): {rec.get('stage')} {rec.get('outcome')}{err}", flush=True)


class CodeAnswer(BaseModel):
    code: str = Field(..., min_length=10, max_length=20000)
    rationale: str = Field("", max_length=2000)


SYSTEM_PROMPT = """You write ONE Python function for an AutoML agent's classification task.
The function is checked in this order: it must parse; only the allowed imports; it runs on 2% of the training
rows in a sandbox (no files, no network) and is killed after 60 seconds; its output is checked; then the
agent cross-validates a model with it and keeps it only if it beats the incumbent fold by fold.

Contract for `{kind}`:
{contract}

Rules: top level holds only imports, constants and function definitions. Allowed imports: {imports}.
No file or network access, no eval/exec/open/getattr, no dunder or private attributes. Vectorise with
pandas/numpy; handle missing values. Reply with only a JSON object: {{"code": "<python source>", "rationale": "..."}}
"""

CONTRACTS = {
    "make_features": ("def make_features(df: pd.DataFrame) -> pd.DataFrame\n"
                      "  df holds the task's feature columns. Return ONLY new columns (1-50; numbers, booleans or "
                      "strings), one row per input row in the same order. Each output row must depend on that "
                      "input row alone: no frame-wide statistics, ranks, counts or groupby across rows (the "
                      "agent checks this). Do not use the label."),
    "augment": ("def augment(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]\n"
                "  Called on the training rows of each fold only. Return (X2, y2): every column of X kept, at "
                "least as many rows as X and at most 5x, y2 integer class indices 0..K-1."),
}


def _trace(tb: str | None) -> str:
    """Last TRACE_LINES lines, absolute paths cut to their file name (2.14: no task folder in repair prompts)."""
    from .hygiene import redact_paths
    lines = (tb or "").splitlines()
    return redact_paths("\n".join(lines[-TRACE_LINES:]))


def _code_sha(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


class Codegen:
    """Run one codegen request through the gates, with up to MAX_REPAIRS repairs."""

    def __init__(self, run_dir: Path, llm, *, timeout_s: float = 3600.0, dry_run_s: float = DRY_RUN_S,
                 max_repairs: int = MAX_REPAIRS, max_tokens: int = 3000, mem_cap_gb: float | None = None,
                 seed: int = 42, draft_role: str = "pro"):
        from .task import TaskSpec
        self.run_dir = Path(run_dir)
        self.llm = llm
        self.timeout_s, self.dry_run_s = float(timeout_s), float(dry_run_s)
        self.max_repairs, self.max_tokens = int(max_repairs), int(max_tokens)
        self.mem_cap_gb, self.seed = mem_cap_gb, int(seed)
        self.draft_role = str(draft_role)  # role of the first draft (repairs are always `flash`); K2 uses flash
        self.spec = TaskSpec.from_json((self.run_dir / "spec.json").read_text(encoding="utf-8"))
        p = self.run_dir / "profile.json"
        self.profile = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    # ---- prompts -----------------------------------------------------------------------
    def _columns_digest(self) -> list[dict]:
        """Column names, kinds and dtypes: never data rows (only the sandboxed dry run sees data)."""
        train = pd.read_parquet(self.run_dir / "data" / "train.parquet", columns=self.spec.feature_cols)
        out = []
        for c in self.spec.feature_cols[:200]:
            s = train[c]
            d = {"name": c, "dtype": str(s.dtype), "missing": round(float(s.isna().mean()), 3),
                 "distinct": int(s.nunique())}
            if c in self.spec.text_cols:
                d["kind"] = "text"
            elif pd.api.types.is_numeric_dtype(s):
                d["kind"] = "numeric"
            else:
                d["kind"] = "categorical"
            out.append(d)
        return out

    def messages(self, kind: str, brief: str, base_config: dict) -> list[dict]:
        system = SYSTEM_PROMPT.format(kind=kind, contract=CONTRACTS[kind], imports=", ".join(sorted(ALLOWED_IMPORTS)))
        user = {"request": brief, "kind": kind, "base_config": base_config,
                "task": {"metric": self.spec.metric, "n_classes": self.spec.n_classes,
                         "modality": self.spec.modality, "rows": self.spec.n_rows},
                "columns": self._columns_digest()}
        return [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user, indent=1, default=str)}]

    def _ask(self, role: str, messages: list[dict], purpose: str) -> tuple[str | None, str | None]:
        res = self.llm.chat(role, messages, max_tokens=self.max_tokens, temperature=0.2, purpose=purpose,
                            schema=CodeAnswer)
        if res.parsed is None:
            return None, res.error or "no valid answer"
        return res.parsed.code, None

    # ---- data ---------------------------------------------------------------------------
    def _write_sample(self, attempt_dir: Path, kind: str) -> int:
        from .task import TARGET_COL
        train = pd.read_parquet(self.run_dir / "data" / "train.parquet")
        n = int(min(len(train), max(DRY_MIN_ROWS, min(DRY_MAX_ROWS, round(DRY_FRAC * len(train))))))
        sample = train.sample(n=n, random_state=self.seed) if n < len(train) else train
        sample.to_parquet(attempt_dir / "sample.parquet")
        from .state import atomic_write_json
        atomic_write_json(attempt_dir / "request.json", {"kind": kind, "feature_cols": self.spec.feature_cols,
                                                         "target_col": TARGET_COL, "n_classes": self.spec.n_classes})
        return n

    # ---- the loop -----------------------------------------------------------------------
    def attempt(self, kind: str, brief: str, base_config: dict, *, exp_id: str, incumbent: str | None,
                source: str | None = None, extra_record: dict | None = None) -> dict:
        """Gates 1-6 with repairs. `source` skips the first LLM call (tests, replays). Returns
        {"result": executor result dict, "codegen": summary}; result.json is written for failures too."""
        from .evaluate import paired_gate
        from .executor import run_experiment
        from .metrics import get_metric
        from .state import append_jsonl, atomic_write_json, read_jsonl

        root = self.run_dir / "codegen" / exp_id
        done = root / "outcome.json"
        if done.exists():  # resumed after a crash: the attempt finished
            out = json.loads(done.read_text(encoding="utf-8"))
            res = json.loads((self.run_dir / "exps" / exp_id / "result.json").read_text(encoding="utf-8"))
            return {"result": res, "codegen": out}
        if kind not in KINDS:
            raise ValueError(f"unknown codegen kind {kind!r}")
        if base_config.get("family") not in TABULAR_FAMILIES:
            raise ValueError(f"codegen needs a tabular base config {TABULAR_FAMILIES}")
        root.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        msgs = self.messages(kind, brief, base_config)
        atomic_write_json(root / "prompt.json", msgs)
        error: str | None = None
        if source is None:
            source, error = self._ask(self.draft_role, msgs, "codegen")
        attempts: list[dict] = []
        res: dict | None = None
        accepted = False
        gate: dict | None = None
        for n in range(self.max_repairs + 1):
            adir = root / f"a{n}"
            adir.mkdir(parents=True, exist_ok=True)
            rec = {"exp_id": exp_id, "attempt": n, "kind": kind, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if source is None:
                rec.update(stage="llm", outcome="no_code", error=(error or "")[:500])
                attempts.append(rec)
                _record(self.run_dir, rec)
                break
            (adir / "code.py").write_text(source, encoding="utf-8")
            rec["code_sha"] = _code_sha(source)
            fail: dict | None = None
            try:
                static_check(source, kind)
            except CodegenRejected as e:
                fail = {"stage": e.stage, "error": e.message, "traceback": ""}
            if fail is None:
                rows = self._write_sample(adir, kind)
                dr = dry_run(adir, self.dry_run_s, self.mem_cap_gb)
                rec.update(dry_run_rows=rows, dry_run_seconds=dr.get("seconds", dr.get("seconds_total")))
                if not dr.get("ok"):
                    fail = {"stage": dr.get("stage", "dry_run"), "error": dr.get("error", ""),
                            "traceback": dr.get("traceback", "")}
                else:
                    rec["dry_run"] = {k: dr[k] for k in ("columns", "nan_frac", "rows_in", "rows_out") if k in dr}
            if fail is None:
                cfg = {**base_config, "generated": {"kind": kind, "source": source, "id": f"{exp_id}.a{n}"}}
                res = run_experiment(self.run_dir, exp_id, cfg, timeout_s=self.timeout_s, mem_cap_gb=self.mem_cap_gb)
                if res["status"] != "ok":
                    err = res.get("error") or {}
                    fail = {"stage": "cv", "error": f"{res['status']}: {err.get('message', '')}"[:1500],
                            "traceback": err.get("traceback", "")}
            if fail is None:
                metric = get_metric(self.spec.metric)
                inc = None
                if incumbent:
                    p = self.run_dir / "exps" / incumbent / "cv.json"
                    inc = json.loads(p.read_text(encoding="utf-8"))["fold_scores"] if p.exists() else None
                gate = paired_gate(res["cv"]["fold_scores"], inc, metric) if inc is not None else None
                accepted = bool(gate and gate["accept"])
                rec.update(stage="gate", outcome="accepted" if accepted else "not_better",
                           cv=res["cv"]["mean"], gate=gate)
                attempts.append(rec)
                _record(self.run_dir, rec)
                atomic_write_json(adir / "outcome.json", rec)
                break
            rec.update(stage=fail["stage"], outcome="rejected", error=fail["error"][:1500],
                       traceback=_trace(fail["traceback"]))
            attempts.append(rec)
            _record(self.run_dir, rec)
            atomic_write_json(adir / "outcome.json", rec)
            if n == self.max_repairs:
                break
            repair = msgs + [{"role": "assistant", "content": json.dumps({"code": source})},
                             {"role": "user", "content": f"Your function failed the `{fail['stage']}` gate:\n"
                                                         f"{fail['error']}\n\nTraceback (last {TRACE_LINES} lines):\n"
                                                         f"{_trace(fail['traceback'])}\n\nReturn a corrected "
                                                         "function as the same JSON object."}]
            source, error = self._ask("flash", repair, "codegen_repair")

        last = attempts[-1] if attempts else {}
        if res is None or res.get("status") != "ok" or last.get("stage") != "gate":
            exp_dir = self.run_dir / "exps" / exp_id
            exp_dir.mkdir(parents=True, exist_ok=True)
            cfg = {**base_config, "generated": {"kind": kind, "source": source or "", "id": f"{exp_id}.a{len(attempts) - 1}"}}
            res = {"exp_id": exp_id, "status": "failed:codegen", "minutes": round((time.time() - t0) / 60, 3),
                   "attempts": [], "config": cfg, "sandbox": None,
                   "error": {"kind": "codegen", "message": f"{last.get('stage')}: {last.get('error', '')}"[:2000],
                             "traceback": last.get("traceback", "")}}
            atomic_write_json(exp_dir / "result.json", res)
        summary = {"exp_id": exp_id, "kind": kind, "brief": brief[:500], "attempts": len(attempts),
                   "repairs": max(0, len(attempts) - 1), "accepted": accepted,
                   "final_stage": last.get("stage"), "final_outcome": last.get("outcome"),
                   "code_sha": last.get("code_sha"), "minutes": round((time.time() - t0) / 60, 3),
                   "gate": gate}
        atomic_write_json(done, summary)
        if not any(r.get("exp_id") == exp_id for r in read_jsonl(self.run_dir / "experiments.jsonl")):
            line = {"exp_id": exp_id, "status": res["status"], "outcome": "confirmed" if accepted else
                    ("refuted" if gate and gate["mean_diff"] <= 0 else "inconclusive"),
                    "minutes": res.get("minutes"), "cv": (res.get("cv") or {}).get("mean"),
                    "codegen": {k: summary[k] for k in ("kind", "attempts", "accepted", "final_stage", "code_sha")},
                    **(extra_record or {})}
            led = getattr(self.llm, "ledger", None)
            if led is not None and getattr(led, "run_dir", None) is not None and \
                    Path(led.run_dir).resolve() == self.run_dir.resolve():
                led.experiment(line)
            else:
                append_jsonl(self.run_dir / "experiments.jsonl", {"ts": time.time(), **line})
        return {"result": res, "codegen": summary}


if __name__ == "__main__":
    sys.exit(dry_run_worker(Path(sys.argv[1])))
