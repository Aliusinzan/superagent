"""Test-set seal, simple version (module 1.4).

* Test FEATURES only are written to `run/sealed/test_X.parquet` (the target column never exists there).
* SHA-256 of every input file in the task folder goes to `run/manifest.json` at start;
  `check_manifest` re-hashes at the end, proving no input was modified.
* Only `predict` code reads `sealed/`, and only in the final stage.
The OS-level (access-controlled) version is Tier 3 module 3.4.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .state import atomic_write_json
from .task import TARGET_COL, LoadedTask


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def hash_tree(root: Path) -> dict[str, str]:
    root = Path(root)
    return {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def seal(lt: LoadedTask, run_dir: Path, pool_val: bool = False) -> dict:
    """Seal the test features and write the labelled data. pool_val (P1, TA 2026-11-19): the given val rows are
    appended to train (train rows first, then val) and no val file is written, so val joins the folds, the
    holdout carving and the final refit; the test set stays untouched."""
    run_dir = Path(run_dir)
    sealed = run_dir / "sealed"
    sealed.mkdir(parents=True, exist_ok=True)
    test = lt.test.drop(columns=[c for c in (TARGET_COL, lt.spec.target) if c in lt.test.columns])
    test.to_parquet(sealed / "test_X.parquet")
    data = run_dir / "data"
    data.mkdir(exist_ok=True)
    pooled = pool_val and lt.val is not None
    if pooled:
        cols = list(lt.train.columns)
        if set(lt.val.columns) != set(cols):
            raise ValueError("cannot pool val into train: column sets differ")
        pd.concat([lt.train, lt.val[cols]], ignore_index=True).to_parquet(data / "train.parquet")
    else:
        lt.train.to_parquet(data / "train.parquet")
        if lt.val is not None:
            lt.val.to_parquet(data / "val.parquet")
    manifest = {
        "task_dir": lt.spec.task_dir,
        "inputs": hash_tree(Path(lt.spec.task_dir)),
        "sealed_test_X": sha256_file(sealed / "test_X.parquet"),
        "test_rows": len(test),
        "pooled_val_rows": len(lt.val) if pooled else 0,
    }
    atomic_write_json(run_dir / "manifest.json", manifest)
    return {"test_rows": len(test), "n_inputs": len(manifest["inputs"]),
            "pooled_val_rows": manifest["pooled_val_rows"]}


def check_manifest(run_dir: Path) -> list[str]:
    """Return a list of problems (empty = intact)."""
    import json
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    now = hash_tree(Path(m["task_dir"]))
    problems = [f"changed: {k}" for k, v in m["inputs"].items() if now.get(k) != v]
    problems += [f"added: {k}" for k in now if k not in m["inputs"]]
    if sha256_file(run_dir / "sealed" / "test_X.parquet") != m["sealed_test_X"]:
        problems.append("sealed test features changed")
    return problems


def load_sealed_test(run_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(run_dir) / "sealed" / "test_X.parquet")
