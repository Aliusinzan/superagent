"""Download public practice sets from the Hugging Face hub into the task-folder layout the agent reads.

Usage:
    python scripts/fetch_practice.py --data C:\\sa_data [--only NAME ...]

For each set, writes
    <data>/tasks/<name>/            README.md, train/val features + labels, test features WITHOUT labels
    <data>/practice_labels/<name>/  test_labels.csv (kept outside the task folder; read only by a scorer)
Image sets use split/<class>/<file> folders with files renamed to a running number (the original file names
carry the class). Tabular/mixed sets are CSV files with the label column dropped from test.csv.
If huggingface.co is unreachable and HF_ENDPOINT is unset, the mirror https://hf-mirror.com is used.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.request
from pathlib import Path

# name -> (repo, kind, target column, metric phrase for the README, short description)
SETS: dict[str, tuple[str, str, str, str, str]] = {
    "beans_leaf_disease": ("AI-Lab-Makerere/beans", "image", "labels", "accuracy",
                           "Classify bean leaf photos as healthy or one of two diseases."),
    "fake_job_postings": ("james-burton/fake_job_postings2", "table", "fraudulent", "macro F1",
                          "Predict whether a job posting is fraudulent from its title, salary range, description, "
                          "required experience and required education."),
}
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def _endpoint() -> None:
    if os.environ.get("HF_ENDPOINT"):
        return
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=8)
    except Exception:  # noqa: BLE001
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("huggingface.co unreachable; using hf-mirror.com")


def _split_frames(repo: str):
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files
    out = {}
    for f in list_repo_files(repo, repo_type="dataset"):
        if not f.endswith(".parquet"):
            continue
        stem = Path(f).name.split("-")[0]
        if stem in SPLITS:
            df = pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset"))
            # hub files are often sorted by class; shuffle so row order / file numbers carry no label signal
            out[SPLITS[stem]] = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    if set(out) != {"train", "val", "test"}:
        raise RuntimeError(f"{repo}: expected train/validation/test parquet files, got {sorted(out)}")
    return out


def _readme(name: str, desc: str, target: str, metric: str, layout: str) -> str:
    return (f"# {name}\n\n{desc}\n\n{layout}\n\nThe target is `{target}`. "
            f"Submissions are evaluated with {metric} on the test set.\n")


def fetch(name: str, data: Path) -> None:
    repo, kind, target, metric, desc = SETS[name]
    task = data / "tasks" / name
    labels = data / "practice_labels" / name
    if task.exists():
        print(f"{name}: already present, skipped ({task})")
        return
    frames = _split_frames(repo)
    tmp = task.with_name(task.name + ".partial")
    labels.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    if kind == "image":
        from PIL import Image
        n = 0
        rows = []
        for split, df in frames.items():
            feat = df.columns[df.columns != target]
            img_col = next(c for c in feat if isinstance(df[c].iloc[0], dict) and "bytes" in df[c].iloc[0])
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
    (tmp / "README.md").write_text(_readme(name, desc, target, metric, layout), encoding="utf-8")
    tmp.rename(task)
    print(f"{name}: " + ", ".join(f"{k} {len(v)}" for k, v in frames.items()) + f" -> {task}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    _endpoint()
    for name in a.only or list(SETS):
        fetch(name, a.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
