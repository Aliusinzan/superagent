"""Task contract (module 1.2): turn an arbitrary task folder into one normalized TaskSpec.

This is the only module that touches raw file formats. Rules:
  * Split files are found by generic tokens in file names (train / val / test), never by task names.
  * Test LABEL files are never opened. If a test feature table contains the target column, that
    column is never read (pandas `usecols` / column drop before anything else sees it).
  * `.npy` / `.npz` object arrays (allow_pickle=True) are loaded only inside a subprocess.
  * Metric, target and column names come from the README by rules; ambiguity is logged as a warning.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import UnknownMetricError, find_metric_in_text, get_metric, known_metrics

TABLE_EXT = {".csv", ".tsv", ".txt", ".parquet", ".pq", ".jsonl", ".json", ".npy", ".npz"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
DOC_NAMES = re.compile(r"^(readme|info|metadata|meta|task|description|license)", re.I)
SPLIT_TOKENS = {
    "train": "train", "training": "train", "trn": "train",
    "val": "val", "valid": "val", "validation": "val", "dev": "val",
    "test": "test", "testing": "test", "tst": "test",
}
LABEL_TOKENS = {"y", "label", "labels", "target", "targets"}
TARGET_NAME_HINTS = ["label", "target", "y", "class", "outcome", "labels", "category"]
TARGET_COL = "__target__"


class TaskContractError(RuntimeError):
    pass


@dataclass
class TaskSpec:
    task_dir: str
    modality: str                      # tabular | text | image | mixed
    target: str                        # original target name (TARGET_COL in normalized frames)
    classes: list[Any]                 # original label values; class index i <-> classes[i]
    metric: str
    feature_cols: list[str]
    text_cols: list[str]
    image_col: str | None
    id_col: str | None
    has_val: bool
    n_rows: dict[str, int]
    positive_label: Any = None
    readme: str = ""
    sources: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    multilabel: dict | None = None     # 4.6: several labels per row (see detect_multilabel); classes = label sets

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    @staticmethod
    def from_json(s: str) -> "TaskSpec":
        return TaskSpec(**json.loads(s))


@dataclass
class LoadedTask:
    spec: TaskSpec
    train: pd.DataFrame                # features + TARGET_COL (class index)
    val: pd.DataFrame | None           # features + TARGET_COL
    test: pd.DataFrame                 # features only


# ----------------------------------------------------------------------------- file discovery

def _tokens(stem: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", stem.lower()) if t]


def _split_of(path: Path, root: Path) -> str | None:
    """Split from the file name first, then from parent folder names."""
    for part in [path.stem] + [p.name for p in path.relative_to(root).parents if p.name]:
        for t in _tokens(part):
            if t in SPLIT_TOKENS:
                return SPLIT_TOKENS[t]
    return None


def _is_label_file(path: Path) -> bool:
    return any(t in LABEL_TOKENS for t in _tokens(path.stem))


def _extract_zips(task_dir: Path, work_dir: Path) -> Path:
    zips = list(task_dir.rglob("*.zip"))
    if not zips:
        return task_dir
    dest = work_dir / "extracted"
    if not dest.exists():
        dest.mkdir(parents=True)
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                for m in zf.namelist():  # guard against path traversal
                    if Path(m).is_absolute() or ".." in Path(m).parts:
                        raise TaskContractError(f"unsafe path in zip: {m}")
                zf.extractall(dest / z.stem)
        for f in task_dir.rglob("*"):  # README and loose files alongside the zip
            if f.is_file() and f.suffix.lower() != ".zip":
                tgt = dest / f.relative_to(task_dir)
                tgt.parent.mkdir(parents=True, exist_ok=True)
                if not tgt.exists():
                    tgt.write_bytes(f.read_bytes())
    return dest


def _read_readme(root: Path) -> str:
    parts = []
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix.lower() in {".md", ".txt", ".rst", ""} and DOC_NAMES.match(f.name):
            parts.append(f.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts)


def _read_meta_json(root: Path) -> dict:
    meta: dict = {}
    for f in sorted(root.rglob("*.json")):
        if DOC_NAMES.match(f.name) or f.name.lower() in {"task.json"}:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    meta.update(d)
            except Exception:
                pass
    for f in sorted(root.rglob("task.y*ml")):
        import yaml
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            meta.update(d)
    return meta


# ----------------------------------------------------------------------------- readers

_NPY_CODE = r"""
import sys, numpy as np, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
obj = np.load(src, allow_pickle=True)
if hasattr(obj, "files"):
    keys = list(obj.files); arr = obj[keys[0]]
else:
    arr = obj
arr = np.asarray(arr)
if arr.ndim == 1:
    arr = arr.reshape(-1, 1)
elif arr.ndim > 2:
    arr = arr.reshape(arr.shape[0], -1)
df = pd.DataFrame(arr, columns=[f"c{i}" for i in range(arr.shape[1])])
for c in df.columns:
    col = df[c]
    if col.dtype == object:
        num = pd.to_numeric(col, errors="coerce")
        if num.notna().sum() == col.notna().sum():
            df[c] = num
        else:
            df[c] = col.map(lambda v: None if v is None or (isinstance(v, float) and v != v) else str(v))
df.to_parquet(dst)
"""


def _read_npy(path: Path) -> pd.DataFrame:
    """Load .npy/.npz in a subprocess (allow_pickle can execute code); hand back a DataFrame."""
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "a.parquet"
        r = subprocess.run([sys.executable, "-I", "-c", _NPY_CODE, str(path), str(dst)],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise TaskContractError(f"could not load {path.name}: {r.stderr[-500:]}")
        return pd.read_parquet(dst)


def _sniff_sep(path: Path) -> str:
    """Comma unless the header line clearly uses another delimiter (text bodies may contain anything)."""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        header = f.readline()
    counts = {s: header.count(s) for s in [",", "\t", ";", "|"]}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


_UNNAMED = re.compile(r"Unnamed: \d+")


def _read_delimited(path: Path, sep: str, warnings: list[str] | None = None, **kw) -> pd.DataFrame:
    """Delimited text with the repairs of fault case 1. Byte-order mark: utf-8-sig. A trailing delimiter on the
    data rows would make pandas take the first column as the index and shift every value one column left;
    `index_col=False` keeps the columns in place and ignores the empty extra field. A trailing delimiter on the
    header gives an all-empty `Unnamed: k` column, which is dropped."""
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", index_col=False, **kw)
    bad = [c for c in df.columns if _UNNAMED.fullmatch(str(c)) and (kw.get("nrows") == 0 or df[c].isna().all())]
    if bad:
        df = df.drop(columns=bad)
    if warnings is not None:
        fixes = [f"empty column(s) from a trailing delimiter dropped {bad}"] if bad else []
        if _trailing_delimiter(path, sep):
            fixes.append("trailing delimiter on the data rows ignored")
        if fixes:
            warnings.append(f"{path.name}: repaired: " + "; ".join(fixes))
    return df


def _trailing_delimiter(path: Path, sep: str, n: int = 50) -> bool:
    import csv
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = [r for _, r in zip(range(n + 1), csv.reader(f, delimiter=sep))]
    data = [r for r in rows[1:] if r]
    if not data:
        return False
    w = len(rows[0])
    return sum(len(r) == w + 1 and r[-1].strip() == "" for r in data) >= 0.8 * len(data)


def _columns_of(path: Path) -> list[str]:
    """Column names only, without reading any rows (used on test files that may contain labels)."""
    ext = path.suffix.lower()
    if ext in {".csv", ".txt"}:
        return list(_read_delimited(path, _sniff_sep(path), nrows=0).columns)
    if ext == ".tsv":
        return list(_read_delimited(path, "\t", nrows=0).columns)
    if ext in {".parquet", ".pq"}:
        import pyarrow.parquet as pq
        return list(pq.read_schema(path).names)
    if ext == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return list(json.loads(f.readline()).keys())
    return []


def _read_table(path: Path, drop_cols: set[str] | None = None, warnings: list[str] | None = None) -> pd.DataFrame:
    """Read a feature table. Columns in drop_cols are never read (used to keep test labels out). Repairs made to a
    malformed delimited file are appended to `warnings`."""
    ext = path.suffix.lower()
    drop_cols = drop_cols or set()
    usecols = (lambda c: c not in drop_cols) if drop_cols else None
    if ext in {".csv", ".txt", ".tsv"}:
        return _read_delimited(path, "\t" if ext == ".tsv" else _sniff_sep(path), warnings, usecols=usecols)
    if ext in {".parquet", ".pq"}:
        import pyarrow.parquet as pq
        cols = [c for c in pq.read_schema(path).names if c not in drop_cols]
        return pd.read_parquet(path, columns=cols)
    if ext in {".jsonl", ".json"}:
        df = pd.read_json(path, lines=(ext == ".jsonl"))
        return df.drop(columns=[c for c in df.columns if c in drop_cols])
    if ext in {".npy", ".npz"}:
        return _read_npy(path)
    raise TaskContractError(f"no reader for {path.name}")


def _read_labels(path: Path, warnings: list[str] | None = None, sources: dict | None = None) -> pd.Series:
    df = _read_table(path, warnings=warnings)
    if df.shape[1] == 1:
        return df.iloc[:, 0]
    known = (sources or {}).get("multilabel")
    if known and known.get("format") == "indicator" and set(known["columns"]) <= set(df.columns.astype(str)):
        return indicator_combos(df.rename(columns=str), known)  # val labels in the train file's layout
    ind = indicator_labels(df)
    if ind is not None:  # 0/1 columns, several set in some row: multilabel (4.6)
        if sources is not None:
            sources["multilabel"] = ind[1]
        return ind[0]
    named = [c for c in df.columns if str(c).lower() in TARGET_NAME_HINTS]
    if named:
        return df[named[0]]
    return df.iloc[:, -1]  # e.g. (id, label)


# ----------------------------------------------------------------------------- multilabel guard (4.6)
# The assignment promises single-label tasks; this only keeps a multilabel task from crashing the run. Each row's
# label SET becomes one class (a canonical string: the sorted labels joined by `sep`), so folds, CV, the gate,
# stacking and packaging run unchanged; `pipelines.build` wraps every family one-vs-rest over the single labels.

ML_SEPS = [",", ";", "|"]
ML_MIN_SHARE = 0.05      # share of labelled rows that must hold several labels


def _pick_sep(labels) -> str:
    return next((c for c in ML_SEPS if not any(c in str(t) for t in labels)), "|")


def _is_binary_col(s: pd.Series) -> bool:
    if s.isna().any():
        return False
    try:
        return set(pd.unique(s.astype(float))) <= {0.0, 1.0}
    except (TypeError, ValueError):
        return False


def indicator_combos(df: pd.DataFrame, info: dict) -> pd.Series:
    sep, cols = info["sep"], info["columns"]
    Z = df[cols].astype(float).to_numpy() > 0.5
    return pd.Series([sep.join(sorted(str(c) for c, z in zip(cols, row) if z)) for row in Z], index=df.index,
                     dtype=object)


def indicator_labels(df: pd.DataFrame, allow_id: bool = True) -> tuple[pd.Series, dict] | None:
    """0/1 label columns (one optional non-binary id column), several set in at least one row -> label sets."""
    cols = [c for c in df.columns if _is_binary_col(df[c])]
    if len(cols) < 2 or len(cols) < df.shape[1] - (1 if allow_id else 0):
        return None
    if not (df[cols].astype(float).sum(axis=1) > 1).any():
        return None  # one-hot single label (or empty): not multilabel
    names = [str(c) for c in cols]
    info = {"format": "indicator", "columns": names, "sep": _pick_sep(names), "labels": sorted(names)}
    return indicator_combos(df[cols].set_axis(names, axis=1), info), info


def _cell_labels(v, sep: str | None) -> list[str] | None:
    if isinstance(v, (list, tuple, np.ndarray)):
        return [str(t).strip() for t in v]
    if not isinstance(v, str):
        return None
    t = v.strip()
    if sep is None:  # list-like text: ['a', 'b'] / ["a","b"]
        if not (t.startswith("[") and t.endswith("]")):
            return None
        import ast
        try:
            out = ast.literal_eval(t)
        except (ValueError, SyntaxError):
            return None
        return [str(x).strip() for x in out] if isinstance(out, (list, tuple)) else None
    return [x.strip() for x in t.split(sep)]


def detect_multilabel(labels: pd.Series) -> dict | None:
    """Several labels in one cell: a list (JSON rows), list-like text, or text joined by , ; or |.
    Rules (structure only): >= 5% of labelled rows hold several labels, no empty or repeated label in a cell,
    labels at most 50 characters, and fewer distinct labels than distinct cells (the sets recombine labels)."""
    s = labels.dropna()
    if len(s) == 0:
        return None
    n_cells = len(pd.unique(s.astype(str)))
    for fmt, sep in [("list", None)] + [("delimited", c) for c in ML_SEPS]:
        if fmt == "delimited" and not s.map(lambda v: isinstance(v, str)).all():
            continue
        cells = s.map(lambda v: _cell_labels(v, sep))
        if cells.isna().any():
            continue
        if not cells.map(lambda c: len(c) > 0 and all(c) and len(set(c)) == len(c)
                         and max(len(x) for x in c) <= 50).all():
            continue
        if (cells.map(len) > 1).mean() < ML_MIN_SHARE:
            continue
        toks = sorted({t for c in cells for t in c})
        if len(toks) < 2 or len(toks) >= n_cells:
            continue
        return {"format": fmt, "sep": sep or _pick_sep(toks), "labels": toks}
    return None


def multilabel_combos(labels: pd.Series, info: dict) -> pd.Series:
    """Canonical label-set strings for raw cells (NaN stays NaN). Indicator sets are built at read time."""
    if info["format"] == "indicator":
        return labels
    sep_in = info["sep"] if info["format"] == "delimited" else None

    def canon(v):
        if not isinstance(v, (list, tuple, np.ndarray)) and pd.isna(v):
            return np.nan
        c = _cell_labels(v, sep_in)
        if c is None:  # a plain single label
            c = [str(v).strip()]
        return info["sep"].join(sorted(set(c)))
    return labels.map(canon).astype(object)


def multilabel_matrix(classes: list, info: dict) -> tuple[list[str], np.ndarray]:
    """(single labels, C x L 0/1 matrix): row i marks the labels in label set classes[i]."""
    labels = list(info["labels"])
    pos = {t: j for j, t in enumerate(labels)}
    Z = np.zeros((len(classes), len(labels)), dtype=np.float64)
    for i, c in enumerate(classes):
        for t in (str(c).split(info["sep"]) if str(c) else []):
            if t in pos:
                Z[i, pos[t]] = 1.0
    return labels, Z


# ----------------------------------------------------------------------------- README rules

def _backticked(text: str) -> list[str]:
    return re.findall(r"`([^`\n]{1,80})`", text)


def _column_names_from_readme(text: str, width: int) -> list[str] | None:
    """Find a run of backticked names whose count equals the array width (e.g. 'columns ... are `a`, `b`, ...')."""
    best = None
    for para in re.split(r"\n\s*\n|(?<=\.)\s+(?=[A-Z])", text):
        # drop backticked file names / globs such as `C_*.npy` that sit in the same sentence
        names = [n for n in _backticked(para)
                 if "*" not in n and not re.search(r"\.[a-z0-9]{2,5}$", n, re.I) and "/" not in n]
        if len(names) == width and len(set(names)) == width:
            if best is None or "column" in para.lower():
                best = names
    return best


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]


def _target_from_readme(text: str, columns: list[str]) -> str | None:
    cols = set(map(str, columns))
    for s in _sentences(text):
        low = s.lower()
        if any(w in low for w in ("target", "label", "predict", "class")):
            hits = [b for b in _backticked(s) if b in cols]
            if len(hits) == 1:
                return hits[0]
    return None


def _inputs_from_readme(text: str, columns: list[str]) -> list[str] | None:
    cols = set(map(str, columns))
    for s in _sentences(text):
        low = s.lower()
        if re.search(r"\bas (the )?inputs?\b|\binput (columns|features)\b|\buse only\b", low):
            hits = [b for b in _backticked(s) if b in cols]
            if hits:
                return hits
    return None


# phrases that state a metric by name: "metric: X", "evaluation metric is X", "evaluated by the X score"
_NAMED_METRIC = (
    re.compile(r"\bmetric\s*(?:is|:|=)\s*(?:the\s+)?([^\n.;,()]{2,60})", re.I),
    re.compile(r"\b(?:evaluated|scored|measured|judged|ranked|assessed)\s+(?:by|using|with|on|via)\s+(?:the\s+)?"
               r"([^\n.;,()]{1,50}?\s(?:score|metric|coefficient|index|loss|error|statistic))\b", re.I),
)


def _named_metric(readme: str) -> str | None:
    """The metric phrase a README states explicitly, when it holds no known metric (None otherwise)."""
    text = re.sub(r"[*_`]", " ", readme)
    for pat in _NAMED_METRIC:
        for m in pat.finditer(text):
            phrase = m.group(1).strip(" \t'\"")
            if phrase and not find_metric_in_text(phrase):
                return phrase
    return None


def _metric_from_text(readme: str, meta: dict, warnings: list[str]) -> str:
    for k in ("metric", "eval_metric", "evaluation_metric", "scoring"):
        if k in meta and isinstance(meta[k], str):
            return get_metric(meta[k]).name
    found = find_metric_in_text(readme)
    if not found:
        named = _named_metric(readme)
        if named:  # the README names a metric we cannot compute: stop at minute 0 (fault case 12)
            raise UnknownMetricError(
                f"the task description names the metric {named!r}, which is not in the registry "
                f"(known: {known_metrics()}). The run stops here (minute 0) rather than optimising "
                "the wrong objective.")
        warnings.append("no metric named in task description; defaulting to accuracy")
        return "accuracy"
    if len(found) > 1:
        for s in _sentences(readme):
            if re.search(r"report|evaluat|metric|scored|measured", s.lower()):
                f2 = find_metric_in_text(s)
                if f2:
                    warnings.append(f"several metrics mentioned {found}; using {f2[0]} from: {s.strip()[:120]}")
                    return f2[0]
        warnings.append(f"several metrics mentioned {found}; using the first")
    return found[0]


# ----------------------------------------------------------------------------- column typing

# scripts written without spaces between words (CJK ideographs, kana, Thai): whitespace splitting sees a whole
# sentence as one token, so each character there counts as half a word (about two characters per word)
_UNSPACED = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _word_count(s: pd.Series) -> pd.Series:
    """Approximate words per value: whitespace tokens of the spaced part plus half the unspaced characters."""
    unspaced = s.str.count(_UNSPACED.pattern)
    spaced = s.str.replace(_UNSPACED.pattern, " ", regex=True).str.split().str.len()
    return spaced + unspaced / 2


def _is_text_col(s: pd.Series) -> bool:
    if s.dtype != object and not pd.api.types.is_string_dtype(s):
        return False
    v = s.dropna().astype(str)
    if len(v) == 0:
        return False
    sample = v.sample(min(len(v), 2000), random_state=0)
    avg_tokens = _word_count(sample).mean()
    uniq = v.nunique() / len(v)
    return bool(avg_tokens > 8 or (avg_tokens >= 3 and uniq > 0.5))


def _is_image_col(s: pd.Series) -> bool:
    if s.dtype != object:
        return False
    v = s.dropna().astype(str).head(200)
    return len(v) > 0 and v.str.lower().str.endswith(tuple(IMAGE_EXT)).mean() > 0.9


def _find_id_col(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        lc = str(c).lower()
        if lc in {"id", "idx", "index", "row_id", "sample_id", "uid"} or lc.endswith("_id"):
            if df[c].is_unique:
                return str(c)
    return None


# ----------------------------------------------------------------------------- main entry

def _image_folder_frames(root: Path) -> dict[str, pd.DataFrame] | None:
    """split/<class>/<img> layout (test may be split/<img> with no class folders)."""
    frames = {}
    for split_dir in [d for d in root.rglob("*") if d.is_dir() and d.name.lower() in SPLIT_TOKENS]:
        split = SPLIT_TOKENS[split_dir.name.lower()]
        rows = []
        for img in split_dir.rglob("*"):
            if img.is_file() and img.suffix.lower() in IMAGE_EXT:
                rel = img.relative_to(split_dir)
                label = rel.parts[0] if len(rel.parts) > 1 and split != "test" else None
                # `id` = file path relative to the split folder (the image's name), used as the prediction ID
                rows.append({"id": rel.as_posix() if label is None else Path(*rel.parts[1:]).as_posix(),
                             "__path__": str(img.resolve()), "__label__": label})
        if rows:
            frames[split] = pd.DataFrame(rows).sort_values("__path__", kind="stable").reset_index(drop=True)
    return frames or None


def load_task(task_dir: str | Path, work_dir: str | Path | None = None) -> LoadedTask:
    task_dir = Path(task_dir).resolve()
    if not task_dir.is_dir():
        raise TaskContractError(f"task folder not found: {task_dir}")
    work_dir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="sa_task_"))
    root = _extract_zips(task_dir, work_dir)
    readme = _read_readme(root)
    meta = _read_meta_json(root)
    warnings: list[str] = []
    sources: dict[str, Any] = {}

    # ---- image-folder layout
    img_frames = _image_folder_frames(root)
    if img_frames and "train" in img_frames and img_frames["train"]["__label__"].notna().all():
        frames = {k: v.rename(columns={"__label__": TARGET_COL}) for k, v in img_frames.items()}
        if "test" in frames:
            frames["test"] = frames["test"].drop(columns=[TARGET_COL])
        sources["layout"] = "image_folders"
        return _finish(task_dir, frames, readme, meta, warnings, sources, target_name="label",
                       feature_cols=["__path__"])

    # ---- table files
    files = [f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in TABLE_EXT and not DOC_NAMES.match(f.name)]
    by_split: dict[str, dict[str, list[Path]]] = {}
    for f in files:
        sp = _split_of(f, root)
        if sp is None:
            continue
        role = "y" if _is_label_file(f) else "X"
        by_split.setdefault(sp, {}).setdefault(role, []).append(f)
    if "train" not in by_split or "X" not in by_split.get("train", {}):
        raise TaskContractError(f"no training file found in {task_dir} (files: {[f.name for f in files][:20]})")
    if "test" not in by_split or "X" not in by_split.get("test", {}):
        raise TaskContractError("no test feature file found")
    for sp, d in by_split.items():
        for role, lst in d.items():
            if len(lst) > 1:
                lst.sort(key=lambda p: p.stat().st_size, reverse=True)
                warnings.append(f"several {sp}/{role} files; using {lst[0].name}")
    sources["files"] = {sp: {r: str(l[0].relative_to(root)) for r, l in d.items() if not (sp == "test" and r == "y")}
                        for sp, d in by_split.items()}
    sources["test_label_file_ignored"] = "y" in by_split.get("test", {})

    separate_labels = "y" in by_split["train"]
    train_X = _read_table(by_split["train"]["X"][0], warnings=warnings)
    raw_cols = list(train_X.columns)

    # column names for header-less arrays
    generic = all(re.fullmatch(r"c\d+", str(c)) for c in raw_cols)
    rename = {}
    if generic:
        names = _column_names_from_readme(readme, len(raw_cols))
        if names:
            rename = dict(zip(raw_cols, names))
            sources["column_names"] = "readme"
        else:
            warnings.append("feature arrays have no column names and none matched in the README")
            sources["column_names"] = "generic"
    if by_split["train"]["X"][0].suffix.lower() in {".npy", ".npz"}:
        # header-less arrays: the standalone predictor names a raw test array's columns positionally with these
        sources["array_columns"] = [str(rename.get(c, c)) for c in raw_cols]

    if separate_labels:
        target_name = "label"
        frames = {"train": train_X.rename(columns=rename)}
        frames["train"][TARGET_COL] = _read_labels(by_split["train"]["y"][0], warnings, sources).to_numpy()
        if "val" in by_split and "X" in by_split["val"]:
            v = _read_table(by_split["val"]["X"][0], warnings=warnings).rename(columns=rename)
            if "y" not in by_split["val"]:
                raise TaskContractError("validation features without validation labels")
            v[TARGET_COL] = _read_labels(by_split["val"]["y"][0], warnings, dict(sources)).to_numpy()
            frames["val"] = v
        frames["test"] = _read_table(by_split["test"]["X"][0], warnings=warnings).rename(columns=rename)
    else:
        target_name = _target_from_readme(readme, raw_cols)
        if target_name is None:
            target_name = meta.get("target") if meta.get("target") in raw_cols else None
        indicator = None
        if target_name is None:  # column present in train but absent from test
            test_cols = _columns_of(by_split["test"]["X"][0])
            missing = [c for c in raw_cols if c not in test_cols] if test_cols else []
            if len(missing) == 1:
                target_name = missing[0]
            elif len(missing) >= 2:  # several 0/1 columns only in train: multilabel indicators (4.6)
                indicator = indicator_labels(train_X[missing], allow_id=False)
        if indicator is not None:
            combos, info = indicator
            sources["multilabel"] = info
            target_name = "labels"
            ind_cols = set(info["columns"])
            frames = {"train": train_X.drop(columns=list(ind_cols)).assign(**{TARGET_COL: combos.to_numpy()})}
            if "val" in by_split and "X" in by_split["val"]:
                v = _read_table(by_split["val"]["X"][0], warnings=warnings)
                frames["val"] = v.drop(columns=list(ind_cols)).assign(
                    **{TARGET_COL: indicator_combos(v[info["columns"]], info).to_numpy()})
            frames["test"] = _read_table(by_split["test"]["X"][0], drop_cols=ind_cols | {TARGET_COL}, warnings=warnings)
        elif target_name is None:
            hint = [c for c in raw_cols if str(c).lower() in TARGET_NAME_HINTS]
            target_name = hint[0] if hint else raw_cols[-1]
            warnings.append(f"target not stated; guessed {target_name!r}")
        if indicator is None:
            frames = {"train": train_X.rename(columns={target_name: TARGET_COL})}
            if "val" in by_split and "X" in by_split["val"]:
                frames["val"] = _read_table(by_split["val"]["X"][0], warnings=warnings).rename(
                    columns={target_name: TARGET_COL})
            # the test target column is never read
            frames["test"] = _read_table(by_split["test"]["X"][0], drop_cols={target_name, TARGET_COL},
                                         warnings=warnings)

    sources["layout"] = "tables_separate_labels" if separate_labels else "tables"
    inputs = _inputs_from_readme(readme, [c for c in frames["train"].columns if c != TARGET_COL])
    return _finish(task_dir, frames, readme, meta, warnings, sources, target_name=str(target_name),
                   feature_cols=inputs)


def _screen_images(train, val, test, col, id_col, warnings, sources):
    """Decode every image once. Unreadable training / validation images are skipped (rows dropped, named);
    unreadable test images keep their rows (the packaged predictor gives them the training majority class and
    lists them in final/unreadable_test_rows.json). Mixed modes and sizes are reported: every reader forces
    three channels (imgread.to_rgb) and resizes per model."""
    from .imgread import scan
    report, modes, sizes = {}, {}, set()

    def screen(df, split):
        res = scan(df[col].astype(str))
        for r in res:
            if r is not None:
                modes[r["mode"]] = modes.get(r["mode"], 0) + 1
                sizes.add((r["w"], r["h"]))
        bad = np.array([r is None for r in res], dtype=bool)
        if bad.any():
            names = [Path(str(p)).name for p in df.loc[bad, col]]
            report[split] = {"n": int(bad.sum()), "first": (names if split != "test" else (
                df.loc[bad, id_col].tolist() if id_col else np.flatnonzero(bad).tolist()))[:200]}
            shown = ", ".join(names[:10]) + (" ..." if len(names) > 10 else "")
            if split == "test":
                warnings.append(f"test: {int(bad.sum())} of {len(df)} images unreadable; rows kept, predicted as "
                                f"the training majority class (unreadable_test_rows.json): {shown}")
            else:
                warnings.append(f"{split}: {int(bad.sum())} of {len(df)} images unreadable, skipped: {shown}")
        return bad

    bad = screen(train, "train")
    if bad.all():
        raise TaskContractError("no training image could be read")
    train = train[~bad].reset_index(drop=True)
    if val is not None:
        val = val[~screen(val, "val")].reset_index(drop=True)
    screen(test, "test")
    if set(modes) - {"RGB"}:
        warnings.append("images: modes " + ", ".join(f"{m} {n}" for m, n in sorted(modes.items()))
                        + "; all read as 3-channel RGB")
    if len(sizes) > 1:
        ws, hs = [s[0] for s in sizes], [s[1] for s in sizes]
        warnings.append(f"images: {len(sizes)} sizes, {min(ws)}-{max(ws)} x {min(hs)}-{max(hs)} px; "
                        "resized per model")
    sources["images"] = {"modes": modes, "n_sizes": len(sizes), "unreadable": report}
    return train, val


FLOAT32_ABOVE_BYTES = 1 << 30   # float64 feature columns of the training frame larger than this are stored as float32


def _float32_if_large(train, val, test, feature_cols, warnings, sources):
    """Large tables (fault case 2: 2M x 200): float64 feature columns become float32 in every split, halving the
    memory of the run's frames, parquet files and each worker's copy. The tabular encoders already train on
    float32, so GBDT and linear models see the same values. Smaller tables keep float64 (results unchanged)."""
    cols = [c for c in feature_cols if c in train.columns and train[c].dtype == np.float64]
    size = sum(train[c].memory_usage(index=False, deep=False) for c in cols)
    if not cols or size <= FLOAT32_ABOVE_BYTES:
        return train, val, test
    out = []
    for df in (train, val, test):
        if df is not None:
            here = [c for c in cols if c in df.columns and df[c].dtype == np.float64]
            df = df.astype(dict.fromkeys(here, np.float32))
        out.append(df)
    warnings.append(f"{len(cols)} float columns stored as float32 ({size / 2**30:.1f} GB as float64 in train)")
    sources["float32_columns"] = len(cols)
    return tuple(out)


def _finish(task_dir, frames, readme, meta, warnings, sources, target_name, feature_cols=None) -> LoadedTask:
    train = frames["train"]
    if train[TARGET_COL].isna().any():
        n = int(train[TARGET_COL].isna().sum())
        warnings.append(f"dropped {n} training rows with missing labels")
        train = train[train[TARGET_COL].notna()].reset_index(drop=True)
    val = frames.get("val")
    if val is not None and val[TARGET_COL].isna().any():
        val = val[val[TARGET_COL].notna()].reset_index(drop=True)
    test = frames["test"]

    all_cols = [c for c in train.columns if c != TARGET_COL]
    id_col = _find_id_col(test)
    if feature_cols is None:
        feature_cols = [c for c in all_cols if c != id_col]
        sources["inputs"] = "all columns"
    else:
        sources["inputs"] = "readme"
    missing_in_test = [c for c in feature_cols if c not in test.columns]
    if missing_in_test:
        raise TaskContractError(f"feature columns missing from test: {missing_in_test}")

    train, val, test = _float32_if_large(train, val, test, feature_cols, warnings, sources)

    img_col = "__path__" if "__path__" in feature_cols else next(
        (c for c in feature_cols if _is_image_col(train[c])), None)
    if img_col is not None:
        train, val = _screen_images(train, val, test, img_col, id_col, warnings, sources)

    labels = pd.concat([train[TARGET_COL], val[TARGET_COL]] if val is not None else [train[TARGET_COL]])
    ml = sources.get("multilabel") or detect_multilabel(labels)
    if ml is not None:  # 4.6: label sets become classes; every family is wrapped one-vs-rest
        sources["multilabel"] = ml
        train = train.assign(**{TARGET_COL: multilabel_combos(train[TARGET_COL], ml)})
        if val is not None:
            val = val.assign(**{TARGET_COL: multilabel_combos(val[TARGET_COL], ml)})
        labels = pd.concat([train[TARGET_COL], val[TARGET_COL]] if val is not None else [train[TARGET_COL]])
    classes = sorted(pd.unique(labels).tolist(), key=lambda v: (str(type(v)), v))
    if ml is not None:
        warnings.append(f"MULTILABEL target: several labels per row ({ml['format']}, {len(ml['labels'])} labels, "
                        f"{len(classes)} label sets). The assignment promises single-label tasks; every model is "
                        "wrapped one-vs-rest and predicts one seen label set per row; the metric is scored on "
                        "whole label sets")
    if len(classes) < 2:
        raise TaskContractError("fewer than two classes in the labelled data")
    if ml is None and len(classes) > max(50, len(train) // 5):
        raise TaskContractError(f"{len(classes)} distinct labels looks like regression, not classification")
    idx = {c: i for i, c in enumerate(classes)}
    train = train.copy()
    train[TARGET_COL] = train[TARGET_COL].map(idx).astype(int)
    if val is not None:
        val = val.copy()
        unseen = set(pd.unique(val[TARGET_COL])) - set(idx)
        if unseen:
            raise TaskContractError(f"validation labels not seen in training: {sorted(unseen)[:5]}")
        val[TARGET_COL] = val[TARGET_COL].map(idx).astype(int)

    image_col = img_col
    text_cols = [c for c in feature_cols if c != image_col and _is_text_col(train[c])]
    other = [c for c in feature_cols if c != image_col and c not in text_cols]
    if image_col:
        modality = "image" if not other and not text_cols else "mixed"
    elif text_cols and not other:
        modality = "text"
    elif text_cols:
        modality = "mixed"
    else:
        modality = "tabular"

    metric = _metric_from_text(readme, meta, warnings)
    positive = classes[1] if len(classes) == 2 and ml is None else None

    spec = TaskSpec(
        task_dir=str(task_dir), modality=modality, target=target_name, classes=classes, metric=metric,
        feature_cols=[str(c) for c in feature_cols], text_cols=[str(c) for c in text_cols], image_col=image_col,
        id_col=id_col, has_val=val is not None,
        n_rows={"train": len(train), "val": 0 if val is None else len(val), "test": len(test)},
        positive_label=positive, readme=readme[:4000], sources=sources, warnings=warnings, multilabel=ml,
    )
    validate_contract(spec, train, val, test)
    return LoadedTask(spec=spec, train=train, val=val, test=test)


def validate_contract(spec: TaskSpec, train: pd.DataFrame, val: pd.DataFrame | None, test: pd.DataFrame) -> None:
    """The acceptance check any loader (built-in or generated) must pass."""
    problems = []
    if len(train) == 0 or len(test) == 0:
        problems.append("empty train or test")
    if TARGET_COL in test.columns or spec.target in test.columns:
        problems.append("target column present in test features")
    if train[TARGET_COL].isna().any():
        problems.append("NaN labels in train")
    if train[TARGET_COL].nunique() < 2:
        problems.append("fewer than two classes in train")
    for c in spec.feature_cols:
        if c not in train.columns:
            problems.append(f"feature {c} missing from train")
    if val is not None and set(spec.feature_cols) - set(val.columns):
        problems.append("val lacks feature columns")
    if spec.id_col and test[spec.id_col].duplicated().any():
        problems.append("duplicate test ids")
    if problems:
        raise TaskContractError("contract validation failed: " + "; ".join(problems))
