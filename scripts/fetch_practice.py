"""Download public practice sets into the task-folder layout the agent reads.

Usage:
    python scripts/fetch_practice.py --data D:\\Superagent\\sa_data [--only NAME ...] [--specs FILE]

Names are neutral (`p01`..`p08` practice, `r1`..`r4` reserved): no folder name, README heading or description names
the source dataset (2.14). Reserved specs are not in the repo: pass them with `--specs` (a JSON file
{name: {Spec fields}} kept outside the repo; names must match r<digits>).

For each set, writes
    <data>/tasks/<name>/            README.md, train/val features + labels, test features WITHOUT labels
    <data>/practice_labels/<name>/  test_labels.csv and manifest.json (kept outside the task folder; read only
                                    by a scorer). The manifest records the pinned revision and a sha256 per file.
Image sets use split/<class>/<file> folders with files renamed to a running number (the original file names
carry the class). Tabular/text/mixed sets are CSV files with the label column dropped from test.csv.

Sources: Hugging Face dataset repos pinned to a commit (parquet shards, or pyarrow .arrow files read directly so
a repo's loading script never runs), or a single CSV/zip URL checked against a fixed sha256 (UCI sets).
Every source goes through one split normaliser: the split comes from the file name or its parent folder
(`valid`/`dev` count as val), shards are concatenated, only the configured config subfolder is read, declared
leak columns are dropped, duplicates are removed (also across splits, so no test row reappears in train/val),
a stratified seeded val/test is carved when absent, and a row cap is applied.
If huggingface.co is unreachable and HF_ENDPOINT is unset, the mirror https://hf-mirror.com is used.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

SEED = 0


@dataclass(frozen=True)
class Spec:
    kind: str                     # "image" | "table" | "text"
    target: str
    metric: str                   # metric phrase for the README
    desc: str
    repo: str = ""                # Hugging Face dataset repo ...
    revision: str = ""            # ... pinned to this commit sha (required with repo)
    config: str = ""              # read only files under this config subfolder ("" = no filter)
    url: str = ""                 # or one CSV / zip URL ...
    url_sha256: str = ""          # ... with this sha256 (required with url)
    member: str = ""              # CSV member inside a zip URL
    csv_sep: str = ","
    columns: tuple[str, ...] = () # column names for a headerless delimited file (e.g. UCI `.data`); () = header row
    skip_rows: int = 0            # with `columns`: leading lines to skip (a header line that does not fit the data)
    sha256: dict[str, str] = field(default_factory=dict)  # optional expected sha256 per repo file
    leak: tuple[str, ...] = ()    # columns dropped before anything is written (e.g. post-outcome fields)
    cap: int = 0                  # max total rows over all splits (0 = none); stratified, keeps split ratios
    val_frac: float = 0.15        # carved from train when the source has no val split
    test_frac: float = 0.20       # carved from the pool when the source has no test split


# headerless 55-column file: names from the source's attribute description (10 numeric, 4 + 40 one-hot, target)
COVER_COLUMNS: tuple[str, ...] = (
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways", "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
    *(f"Wilderness_Area{i}" for i in range(1, 5)), *(f"Soil_Type{i}" for i in range(1, 41)), "Cover_Type")

SETS: dict[str, Spec] = {
    "p01": Spec(
        "image", "labels", "accuracy", "Classify bean leaf photos as healthy or one of two diseases.",
        repo="AI-Lab-Makerere/beans", revision="27aa014ce09b193e1a6f58112d4a66e0eddb69c5"),
    "p02": Spec(
        "table", "fraudulent", "macro F1",
        "Predict whether a job posting is fraudulent from its title, salary range, description, "
        "required experience and required education.",
        repo="james-burton/fake_job_postings2", revision="932910661f1fb318a27580be9a652479ba7a094d"),
    # p03-p05 seeded s39 after checking each card at the pinned sha. Metric: from the card's train-eval-index
    # where it has one (p03), else the P5 selection (p04 MCC; p05 accuracy, classes ~balanced).
    "p03": Spec(
        "text", "label", "macro F1",
        "Classify short English social-media posts into one of six affect categories (labels 0-5).",
        repo="dair-ai/emotion", revision="cab853a1dbdf4c42c2b3ef2173804746df8825fe",
        config="split", cap=20_000),  # `unsplit` overlaps the test split: never read
    "p04": Spec(
        "table", "income", "Matthews correlation coefficient (MCC)",
        "Predict whether a person's yearly earnings exceed 50K from demographic and employment attributes. "
        "Missing values are written as `?`.",
        repo="scikit-learn/adult-census-income", revision="fbeef6ec0e6fd88a5028b94683144000a6b380d5",
        cap=50_000),
    "p05": Spec(
        "image", "label", "accuracy", "Classify photos of cats and dogs into one of 37 breeds (labels 0-36).",
        repo="timm/oxford-iiit-pet", revision="089695c834a7deb60505b7cc506672db1c31a6aa",
        # image_id is the source file stem (breed name + number); label_cat_dog is a function of label
        leak=("image_id", "label_cat_dog"), cap=8_000),
    # p06-p08 seeded s40 after checking each card at the pinned sha. Metric from the P5 selection (no card
    # lists one): p06 ROC AUC (binary, ~12% positive), p07 macro F1 (7 imbalanced classes), p08 accuracy
    # (2 balanced classes).
    "p06": Spec(
        "table", "successful_subscription", "ROC AUC",
        "Predict whether a customer subscribes to a term deposit offered in a phone campaign, from personal, "
        "account and contact-history attributes.",
        # the post-outcome call-length field is already absent at this revision, so no leak column to declare
        repo="mstz/bank", revision="85b317e60823df66b078bd0b8ffc97e3d9276feb", config="subscription",
        cap=50_000),
    "p07": Spec(
        "table", "Cover_Type", "macro F1",
        "Predict the forest cover class (labels 1-7) of a 30 m land cell from terrain, distance and "
        "one-hot area and soil indicators.",
        repo="mstz/covertype", revision="72ae206f21f416f3e7981183537e9ab071aff006",
        # line 1 is a 52-name header (one `wilderness_area` field) over 55-field rows that match the source's
        # attribute description, so it is skipped and the rows named here; ~581k rows, stratified subsample
        columns=COVER_COLUMNS, skip_rows=1, cap=50_000),
    "p08": Spec(
        "text", "label", "accuracy",
        "Classify Chinese-language customer reviews as negative (0) or positive (1).",
        repo="seamew/ChnSentiCorp", revision="5fad0d07523f9c5fc76b8babaca9ab6fdeb6af2d"),  # .arrow; script unread
    # p09-p10 seeded s79 (user: harder image sets; p01/p05 saturate near 96-98 % so methods cannot be told
    # apart). Cards checked at the pinned sha. p09: 47 balanced classes, train/test parquet (val carved) ->
    # accuracy. p10: 7 classes, ~2/3 one class -> macro F1; labels are one-element lists (unwrapped by the
    # normaliser); `path` is "<split>/<index>.webp" (no label, but not a feature either) -> dropped.
    "p09": Spec(
        "image", "label", "accuracy",
        "Classify close-up photos of surfaces and materials into one of 47 visual texture categories "
        "(labels 0-46).",
        repo="tanganke/dtd", revision="d2afa97d9f335b1a6b3b09c637aef667f98f966e", cap=8_000),
    "p10": Spec(
        "image", "label", "macro F1",
        "Classify dermatoscopic photos of pigmented skin lesions into one of 7 diagnostic categories "
        "(labels 0-6). The classes are strongly imbalanced.",
        repo="danjacobellis/dermamnist_224", revision="d03d6dceddc4102b26fa9eb20c23503847353f7f",
        leak=("path",), cap=8_000),
    # p11-p12 seeded s79 (user). p11: 48x48 grayscale, 7 classes (one ~1.5 %); only `train` parses as a split
    # (publicTest/privateTest are ignored), so val/test are carved from it before the cap -> accuracy.
    # p12: 100 variants, ~33 images/class/split; `label` (70 families) and `manufacturer` (30) are coarser
    # functions of the target -> dropped as leaks.
    "p11": Spec(
        "image", "label", "accuracy",
        "Classify small grayscale face photos by the facial expression shown into one of 7 categories "
        "(labels 0-6).",
        repo="Aaryan333/fer2013_train_publicTest_privateTest", revision="da8d1643649c86bfc2cffba5b744b51fdf329212",
        cap=8_000),
    "p12": Spec(
        "image", "variation", "accuracy",
        "Classify photos of airplanes into one of 100 model variants (labels 0-99).",
        repo="Donghyun99/FGVC-Aircraft", revision="5c83db2c0cba110202cf920cb44687b8a920a39f",
        leak=("label", "manufacturer"), cap=8_000),
}

SPLIT_ALIASES = {"train": "train", "training": "train", "validation": "val", "valid": "val", "val": "val",
                 "dev": "val", "test": "test", "testing": "test"}
DATA_EXT = (".parquet", ".arrow", ".csv", ".data")


# ---------------------------------------------------------------- network (monkeypatched in tests)
def _endpoint() -> None:
    if os.environ.get("HF_ENDPOINT"):
        return
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=8)
    except Exception:  # noqa: BLE001
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("huggingface.co unreachable; using hf-mirror.com")


def _list(repo: str, revision: str) -> list[str]:
    from huggingface_hub import list_repo_files
    return list_repo_files(repo, repo_type="dataset", revision=revision)


def _download(repo: str, path: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision))


def _http_get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (fixed https URLs from SETS)
        return r.read()


# ---------------------------------------------------------------- readers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def split_of(path: str) -> str | None:
    """Split named by the file name (any token of its stem) or else by its parent folder; None if neither."""
    p = Path(path)
    tokens = [t.lower() for t in re.split(r"[-_.]", p.name.split(".")[0]) if t]
    for t in tokens:
        if t in SPLIT_ALIASES:
            return SPLIT_ALIASES[t]
    return SPLIT_ALIASES.get(p.parent.name.lower())


def in_config(path: str, config: str) -> bool:
    return not config or config in Path(path).parts[:-1]


def read_arrow(path: Path):
    """Read a pyarrow IPC file (stream or file format) as written by `datasets`; no loading script involved."""
    import pyarrow as pa
    with pa.memory_map(str(path), "r") as src:
        try:
            table = pa.ipc.open_stream(src).read_all()
        except pa.ArrowInvalid:
            src.seek(0)
            table = pa.ipc.open_file(src).read_all()
    return table.to_pandas()


def _read_file(path: Path, sep: str = ",", columns: tuple[str, ...] = (), skip_rows: int = 0):
    import pandas as pd
    s = path.suffix.lower()
    if s == ".parquet":
        return pd.read_parquet(path)
    if s == ".arrow":
        return read_arrow(path)
    if columns:
        return read_headerless(path, sep, columns, skip_rows)
    return pd.read_csv(path, sep=sep)


def read_headerless(src, sep: str, columns: tuple[str, ...], skip_rows: int = 0):
    """A delimited file without a usable header row, named by `columns` after skipping `skip_rows` lines;
    the field count must match exactly."""
    import pandas as pd
    df = pd.read_csv(src, sep=sep, header=None, skiprows=skip_rows)
    if df.shape[1] != len(columns):
        raise RuntimeError(f"{len(columns)} column names for a file with {df.shape[1]} fields")
    df.columns = list(columns)
    return df


def read_hub(spec: Spec) -> tuple[dict, dict[str, str]]:
    """{split: frame} with shards concatenated, plus {repo file: sha256}. Files outside spec.config are ignored;
    if no file names a split, the unnamed files are returned as the single pool `all`."""
    import pandas as pd
    if not spec.revision:
        raise ValueError(f"{spec.repo}: revision must be pinned to a commit sha")
    parts: dict[str, list] = {}
    hashes: dict[str, str] = {}
    for f in sorted(_list(spec.repo, spec.revision)):
        if not f.lower().endswith(DATA_EXT) or not in_config(f, spec.config):
            continue
        split = split_of(f) or "all"  # unnamed files form one pool, used only if no file names a split
        local = _download(spec.repo, f, spec.revision)
        h = sha256_bytes(local.read_bytes())
        if f in spec.sha256 and spec.sha256[f] != h:
            raise RuntimeError(f"{spec.repo}:{f}: sha256 {h} != pinned {spec.sha256[f]}")
        hashes[f] = h
        parts.setdefault(split, []).append(_read_file(local, spec.csv_sep, spec.columns, spec.skip_rows))
    if not parts:
        raise RuntimeError(f"{spec.repo}@{spec.revision}: no data files found (config={spec.config!r})")
    if len(parts) > 1 and "all" in parts:
        print(f"{spec.repo}: ignoring {len(parts.pop('all'))} file(s) without a split name")
        hashes = {f: h for f, h in hashes.items() if split_of(f)}
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}, hashes


def read_url_csv(spec: Spec) -> tuple[dict, dict[str, str]]:
    """One CSV (or one CSV member of a zip) checked against spec.url_sha256; returned as the single pool `all`."""
    import pandas as pd
    if not spec.url_sha256:
        raise ValueError(f"{spec.url}: url_sha256 is required")
    raw = _http_get(spec.url)
    h = sha256_bytes(raw)
    if h != spec.url_sha256:
        raise RuntimeError(f"{spec.url}: sha256 {h} != pinned {spec.url_sha256}")
    if spec.member:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            raw = z.read(spec.member)
    if spec.columns:
        df = read_headerless(io.BytesIO(raw), spec.csv_sep, spec.columns, spec.skip_rows)
    else:
        df = pd.read_csv(io.BytesIO(raw), sep=spec.csv_sep)
    return {"all": df}, {spec.url: h}


# ---------------------------------------------------------------- split normaliser
def _cell_key(v) -> bytes:
    if isinstance(v, dict) and "bytes" in v:
        return v["bytes"] or b""
    return repr(v).encode("utf-8")


def row_keys(df, cols) -> list[str]:
    out = []
    for row in df[list(cols)].itertuples(index=False, name=None):
        h = hashlib.sha1()
        for v in row:
            h.update(_cell_key(v))
            h.update(b"\x1f")
        out.append(h.hexdigest())
    return out


def _stratify(y):
    counts = y.value_counts()
    return y if len(counts) > 1 and counts.min() >= 2 else None


def _carve(df, frac: float, target: str):
    """Stratified seeded split of df into (rest, carved)."""
    from sklearn.model_selection import train_test_split
    rest, carved = train_test_split(df, test_size=frac, random_state=SEED, stratify=_stratify(df[target]))
    return rest.reset_index(drop=True), carved.reset_index(drop=True)


def _subsample(df, n: int, target: str):
    from sklearn.model_selection import train_test_split
    if n >= len(df):
        return df
    keep, _ = train_test_split(df, train_size=n, random_state=SEED, stratify=_stratify(df[target]))
    return keep.reset_index(drop=True)


def unwrap_target(df, target: str, split: str):
    """A target stored as one-element sequences ([5]) becomes the scalar; longer sequences (multi-label) fail."""
    import numpy as np
    col = df[target]
    seq = col.map(lambda v: isinstance(v, (list, tuple, np.ndarray)))
    if not seq.any():
        return df
    lens = col[seq].map(len)
    if not seq.all() or (lens != 1).any():
        raise RuntimeError(f"{split} split: target {target!r} holds sequences that are not all length 1 "
                           f"(multi-label is not a supported practice target)")
    out = df.copy()
    out[target] = [v[0].item() if hasattr(v[0], "item") else v[0] for v in col]
    return out


def normalise(frames: dict, spec: Spec) -> tuple[dict, dict]:
    """Return ({train, val, test}: frame, stats). See the module docstring for the steps."""
    import pandas as pd
    frames = dict(frames)
    stats: dict = {"source_splits": {k: len(v) for k, v in frames.items()}}
    if "all" in frames:
        pool = pd.concat([frames.pop("all")] + [frames.pop(k) for k in list(frames)], ignore_index=True)
        frames = {"train": pool}
    for k, df in frames.items():
        if spec.target not in df.columns:
            raise RuntimeError(f"target {spec.target!r} missing from {k} split (columns: {list(df.columns)[:20]})")
        df = frames[k] = unwrap_target(df, spec.target, k)
        missing = [c for c in spec.leak if c not in df.columns]
        if missing:
            raise RuntimeError(f"declared leak columns {missing} missing from {k} split")
        frames[k] = df.drop(columns=list(spec.leak)).dropna(subset=[spec.target]).reset_index(drop=True)
    feats = [c for c in frames["train"].columns if c != spec.target]
    # exact duplicates inside each split, then feature duplicates across splits (test wins, then val)
    dropped = {}
    for k in list(frames):
        df = frames[k]
        keys = row_keys(df, feats + [spec.target])
        mask = ~pd.Series(keys).duplicated().to_numpy()
        dropped[k] = int((~mask).sum())
        frames[k] = df[mask].reset_index(drop=True)
    seen: set[str] = set()
    for k in ("test", "val", "train"):
        if k not in frames:
            continue
        keys = row_keys(frames[k], feats)
        mask = [x not in seen for x in keys]
        dropped[k] = dropped.get(k, 0) + mask.count(False)
        frames[k] = frames[k][mask].reset_index(drop=True)
        seen.update(keys)
    stats["duplicates_dropped"] = dropped
    if "test" not in frames:
        frames["train"], frames["test"] = _carve(frames["train"], spec.test_frac, spec.target)
    if "val" not in frames:
        frames["train"], frames["val"] = _carve(frames["train"], spec.val_frac, spec.target)
    total = sum(len(v) for v in frames.values())
    if spec.cap and total > spec.cap:
        frac = spec.cap / total
        frames = {k: _subsample(v, max(1, int(len(v) * frac)), spec.target) for k, v in frames.items()}
    # hub files are often sorted by class; shuffle so row order / file numbers carry no label signal
    out = {k: frames[k].sample(frac=1.0, random_state=SEED).reset_index(drop=True) for k in ("train", "val", "test")}
    stats["splits"] = {k: len(v) for k, v in out.items()}
    return out, stats


# ---------------------------------------------------------------- writer
NAME_RE = re.compile(r"(?:p\d{2}|r\d+)")


def load_specs(path: Path) -> dict[str, Spec]:
    """Reserved specs from a JSON file outside the repo: {name: {Spec fields}}; names r<digits> only."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for name, fields in raw.items():
        if not re.fullmatch(r"r\d+", name):
            raise ValueError(f"reserved set name {name!r} must match r<digits>")
        fields = dict(fields)
        for key in ("leak", "columns"):
            if key in fields:
                fields[key] = tuple(fields[key])
        out[name] = Spec(**fields)
    return out


def _readme(name: str, desc: str, target: str, metric: str, layout: str) -> str:
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"set name {name!r} is not neutral (p<NN> or r<N>)")
    return (f"# Task {name}\n\n{desc}\n\n{layout}\n\nThe target is `{target}`. "
            f"Submissions are evaluated with {metric} on the test set.\n")


def load(spec: Spec) -> tuple[dict, dict]:
    frames, hashes = read_url_csv(spec) if spec.url else read_hub(spec)
    out, stats = normalise(frames, spec)
    stats["files_sha256"] = hashes
    stats["source"] = {"repo": spec.repo, "revision": spec.revision, "config": spec.config, "url": spec.url}
    return out, stats


def fetch(name: str, data: Path, sets: dict[str, Spec] | None = None) -> None:
    spec = (sets or SETS)[name]
    task = data / "tasks" / name
    labels = data / "practice_labels" / name
    if task.exists():
        print(f"{name}: already present, skipped ({task})")
        return
    frames, stats = load(spec)
    target = spec.target
    tmp = task.with_name(task.name + ".partial")
    labels.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    if spec.kind == "image":
        n = 0
        rows = []
        for split, df in frames.items():
            feat = df.columns[df.columns != target]
            img_col = next(c for c in feat if isinstance(df[c].iloc[0], dict) and "bytes" in df[c].iloc[0])
            from PIL import Image
            for _, r in df.iterrows():
                im = Image.open(io.BytesIO(r[img_col]["bytes"]))
                ext = "." + (im.format or "png").lower().replace("jpeg", "jpg")
                fname = f"{n:06d}{ext}"
                n += 1
                lab = str(r[target])
                d = tmp / split / (lab if split != "test" else "")
                d.mkdir(parents=True, exist_ok=True)
                (d / fname).write_bytes(r[img_col]["bytes"])
                if split == "test":
                    rows.append((fname, lab))
        (labels / "test_labels.csv").write_text("file,label\n" + "".join(f"{a},{b}\n" for a, b in rows),
                                               encoding="utf-8")
        layout = "Images are in train/<class>/, val/<class>/ and test/ (unlabelled)."
    else:
        for split, df in frames.items():
            if split == "test":
                df[[target]].to_csv(labels / "test_labels.csv", index=False, encoding="utf-8")
                df = df.drop(columns=[target])
            df.to_csv(tmp / f"{split}.csv", index=False, encoding="utf-8")
        layout = "Files: train.csv, val.csv (with the target column) and test.csv (without it)."
    (tmp / "README.md").write_text(_readme(name, spec.desc, target, spec.metric, layout), encoding="utf-8")
    (labels / "manifest.json").write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")
    tmp.rename(task)
    print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in stats["splits"].items()) + f" -> {task}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--specs", type=Path, help="reserved-set specs JSON (kept outside the repo)")
    a = ap.parse_args()
    sets = dict(SETS)
    if a.specs:
        sets.update(load_specs(a.specs))
    _endpoint()
    for name in a.only or list(sets):
        fetch(name, a.data, sets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
