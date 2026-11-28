"""Offline tests for scripts/fetch_practice.py: split normaliser, readers, pinning and leakage guards."""
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest
import sys

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def fp():
    spec = importlib.util.spec_from_file_location("fetch_practice_under_test", ROOT / "scripts" / "fetch_practice.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


def _frame(n, start=0, classes=3):
    return pd.DataFrame({"text": [f"row {i}" for i in range(start, start + n)],
                         "label": [i % classes for i in range(start, start + n)]})


def _fake_hub(fp, monkeypatch, tmp_path, files: dict, rev="abc123"):
    """files: repo path -> DataFrame (written as parquet/arrow/csv by suffix) or bytes."""
    root = tmp_path / "hub"
    for rel, obj in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(obj, bytes):
            p.write_bytes(obj)
        elif rel.endswith(".parquet"):
            obj.to_parquet(p)
        elif rel.endswith(".arrow"):
            t = pa.Table.from_pandas(obj, preserve_index=False)
            with pa.OSFile(str(p), "wb") as sink, pa.ipc.new_stream(sink, t.schema) as w:
                w.write_table(t)
        else:
            obj.to_csv(p, index=False)
    calls = []

    def lst(repo, revision):
        assert revision == rev
        return list(files)

    def dl(repo, path, revision):
        assert revision == rev
        calls.append(path)
        return root / path

    monkeypatch.setattr(fp, "_list", lst)
    monkeypatch.setattr(fp, "_download", dl)
    return calls


def _spec(fp, **kw):
    base = dict(kind="text", target="label", metric="accuracy", desc="d", repo="org/x", revision="abc123")
    base.update(kw)
    return fp.Spec(**base)


def test_split_of_name_token_or_parent(fp):
    assert fp.split_of("data/train-00000-of-00002.parquet") == "train"
    assert fp.split_of("chn_senti_corp-validation.arrow") == "val"
    assert fp.split_of("split/train/0000.parquet") == "train"
    assert fp.split_of("default/valid/0000.parquet") == "val"
    assert fp.split_of("x/dev.csv") == "val"
    assert fp.split_of("data/test.parquet") == "test"
    assert fp.split_of("data/other-00000.parquet") is None


def test_shards_concatenated_not_overwritten(fp, monkeypatch, tmp_path):
    _fake_hub(fp, monkeypatch, tmp_path, {
        "data/train-00000-of-00002.parquet": _frame(30, 0),
        "data/train-00001-of-00002.parquet": _frame(30, 30),
        "data/validation-00000-of-00001.parquet": _frame(12, 100),
        "data/test-00000-of-00001.parquet": _frame(12, 200),
    })
    frames, hashes = fp.read_hub(_spec(fp))
    assert len(frames["train"]) == 60 and len(frames["val"]) == 12 and len(frames["test"]) == 12
    assert len(hashes) == 4 and all(len(h) == 64 for h in hashes.values())


def test_config_filter_skips_unsplit_overlap(fp, monkeypatch, tmp_path):
    """dair-ai/emotion layout: `unsplit/train` contains the test rows; it must never be read."""
    test = _frame(15, 200)
    calls = _fake_hub(fp, monkeypatch, tmp_path, {
        "split/train-00000-of-00001.parquet": _frame(40, 0),
        "split/validation-00000-of-00001.parquet": _frame(15, 100),
        "split/test-00000-of-00001.parquet": test,
        "unsplit/train-00000-of-00001.parquet": pd.concat([_frame(40, 0), _frame(15, 100), test]),
    })
    out, stats = fp.load(_spec(fp, config="split"))
    assert not any(c.startswith("unsplit/") for c in calls)
    assert len(out["train"]) == 40
    assert not set(out["train"]["text"]) & set(out["test"]["text"])
    assert all(k.startswith("split/") for k in stats["files_sha256"])


def test_convert_layout_parent_folder_and_valid_alias(fp, monkeypatch, tmp_path):
    _fake_hub(fp, monkeypatch, tmp_path, {
        "split/train/0000.parquet": _frame(40, 0),
        "split/train/0001.parquet": _frame(20, 40),
        "split/valid/0000.parquet": _frame(10, 100),
        "split/test/0000.parquet": _frame(10, 200),
        "other/train/0000.parquet": _frame(99, 500),
    })
    frames, _ = fp.read_hub(_spec(fp, config="split"))
    assert {k: len(v) for k, v in frames.items()} == {"train": 60, "val": 10, "test": 10}


def test_arrow_reader_never_runs_loading_script(fp, monkeypatch, tmp_path):
    marker = tmp_path / "script_ran"
    script = f"open(r'{marker}', 'w').write('x')\nraise SystemExit('loading script executed')\n".encode()
    calls = _fake_hub(fp, monkeypatch, tmp_path, {
        "ChnSentiCorp.py": script,
        "dataset_info.json": b"{}",
        "chn_senti_corp-train.arrow": _frame(40, 0, classes=2),
        "chn_senti_corp-validation.arrow": _frame(10, 100, classes=2),
        "chn_senti_corp-test.arrow": _frame(10, 200, classes=2),
    })
    out, _ = fp.load(_spec(fp))
    assert {k: len(v) for k, v in out.items()} == {"train": 40, "val": 10, "test": 10}
    assert "ChnSentiCorp.py" not in calls and not marker.exists()


def test_carve_leak_dedupe_and_cap(fp):
    df = _frame(400, 0, classes=4)
    df["duration"] = range(400)  # post-outcome leak column
    dup = df.iloc[:10].copy()
    pool = pd.concat([df, dup], ignore_index=True)
    spec = _spec(fp, kind="table", leak=("duration",), val_frac=0.25, test_frac=0.2)
    out, stats = fp.normalise({"all": pool}, spec)
    assert all("duration" not in v.columns for v in out.values())
    assert stats["duplicates_dropped"]["train"] == 10
    assert {k: len(v) for k, v in out.items()} == {"train": 240, "val": 80, "test": 80}
    for v in out.values():  # stratified: four classes, balanced
        assert v["label"].value_counts().nunique() == 1
    texts = [set(v["text"]) for v in out.values()]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])
    again, _ = fp.normalise({"all": pool}, spec)  # seeded: deterministic
    assert all(out[k].equals(again[k]) for k in out)
    capped, _ = fp.normalise({"all": pool}, fp.Spec(**{**spec.__dict__, "cap": 200}))
    assert sum(len(v) for v in capped.values()) <= 200 and len(capped["test"]) == 40


def test_cross_split_duplicates_removed_test_wins(fp):
    train = _frame(30, 0)
    val = pd.concat([_frame(6, 100), train.iloc[:2]], ignore_index=True)
    test = pd.concat([_frame(6, 200), train.iloc[2:5], val.iloc[:1]], ignore_index=True)
    out, stats = fp.normalise({"train": train, "val": val, "test": test}, _spec(fp))
    assert len(out["test"]) == 10 and len(out["val"]) == 7 and len(out["train"]) == 25
    assert not set(out["train"]["text"]) & (set(out["test"]["text"]) | set(out["val"]["text"]))


def test_image_duplicates_detected_by_bytes(fp):
    img = lambda b: {"bytes": b, "path": None}  # noqa: E731
    train = pd.DataFrame({"image": [img(b"a"), img(b"b"), img(b"c"), img(b"d")], "labels": [0, 1, 0, 1]})
    test = pd.DataFrame({"image": [img(b"a"), img(b"z")], "labels": [0, 1]})
    val = pd.DataFrame({"image": [img(b"y"), img(b"x")], "labels": [0, 1]})
    out, _ = fp.normalise({"train": train, "val": val, "test": test}, _spec(fp, kind="image", target="labels"))
    assert len(out["train"]) == 3 and b"a" not in {d["bytes"] for d in out["train"]["image"]}


def test_url_csv_sha256_checked_and_zip_member(fp, monkeypatch):
    csv = _frame(100, 0, classes=2).to_csv(index=False, sep=";").encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("folder/data.csv", csv)
    raw = buf.getvalue()
    monkeypatch.setattr(fp, "_http_get", lambda url: raw)
    good = hashlib.sha256(raw).hexdigest()
    base = dict(kind="table", target="label", metric="accuracy", desc="d", url="https://x/y.zip",
                member="folder/data.csv", csv_sep=";")
    out, stats = fp.load(fp.Spec(**base, url_sha256=good))
    assert sum(len(v) for v in out.values()) == 100 and stats["files_sha256"] == {"https://x/y.zip": good}
    with pytest.raises(RuntimeError, match="sha256"):
        fp.load(fp.Spec(**base, url_sha256="0" * 64))
    with pytest.raises(ValueError):
        fp.load(fp.Spec(**base))


def test_revision_required_and_pinned_file_hash_enforced(fp, monkeypatch, tmp_path):
    _fake_hub(fp, monkeypatch, tmp_path, {"data/train.parquet": _frame(30)})
    with pytest.raises(ValueError, match="revision"):
        fp.read_hub(_spec(fp, revision=""))
    with pytest.raises(RuntimeError, match="sha256"):
        fp.read_hub(_spec(fp, sha256={"data/train.parquet": "0" * 64}))


def test_every_registered_set_is_pinned(fp):
    for name, s in fp.SETS.items():
        assert (s.repo and len(s.revision) == 40) or (s.url and len(s.url_sha256) == 64), name


def test_fetch_writes_task_labels_and_manifest(fp, monkeypatch, tmp_path):
    _fake_hub(fp, monkeypatch, tmp_path, {"data/train-0.parquet": _frame(200, 0, classes=2)})
    monkeypatch.setitem(fp.SETS, "p99", _spec(fp, kind="table"))
    fp.fetch("p99", tmp_path / "d")
    task = tmp_path / "d" / "tasks" / "p99"
    labels = tmp_path / "d" / "practice_labels" / "p99"
    assert "label" not in pd.read_csv(task / "test.csv").columns
    assert len(pd.read_csv(labels / "test_labels.csv")) == len(pd.read_csv(task / "test.csv")) == 40
    man = json.loads((labels / "manifest.json").read_text(encoding="utf-8"))
    assert man["source"]["revision"] == "abc123" and list(man["files_sha256"]) == ["data/train-0.parquet"]
    assert not (task / "manifest.json").exists()


def test_unnamed_single_file_is_pool(fp, monkeypatch, tmp_path):
    _fake_hub(fp, monkeypatch, tmp_path, {"adult.csv": _frame(100, 0, classes=2)})
    frames, hashes = fp.read_hub(_spec(fp))
    assert list(frames) == ["all"] and list(hashes) == ["adult.csv"]
    out, _ = fp.normalise(frames, _spec(fp))
    assert {k: len(v) for k, v in out.items()} == {"train": 68, "val": 12, "test": 20}


def test_unnamed_file_beside_named_splits_ignored(fp, monkeypatch, tmp_path):
    _fake_hub(fp, monkeypatch, tmp_path, {"data/train.parquet": _frame(30), "data/extra.parquet": _frame(99, 500)})
    frames, hashes = fp.read_hub(_spec(fp))
    assert list(frames) == ["train"] and len(frames["train"]) == 30 and list(hashes) == ["data/train.parquet"]


def _source_tokens(s) -> set[str]:
    """Distinctive words of a set's source (repo owner/name or URL path), lower case, 4+ letters."""
    import re
    src = (s.repo or s.url).lower()
    return {t for t in re.split(r"[^a-z0-9]+", src) if len(t) >= 4} - {"https", "http", "dataset", "datasets",
                                                                       "data", "archive", "files"}


def test_registered_names_and_readmes_are_neutral(fp):
    """2.14: practice folders are p<NN>; neither the heading nor the description names the source dataset."""
    for name, s in fp.SETS.items():
        assert fp.NAME_RE.fullmatch(name) and name.startswith("p"), name
        readme = fp._readme(name, s.desc, s.target, s.metric, "layout").lower()
        assert readme.startswith(f"# task {name}\n")
        # the target column name is data, not the dataset's name (p04's column is `income`)
        hits = {t for t in _source_tokens(s) - {s.target.lower()} if t in readme}
        assert not hits, (name, hits)
        sys.path.insert(0, str(ROOT / "tests"))
        from test_hygiene import DATASET_TERMS
        assert not [t for t in DATASET_TERMS if t in s.desc.lower()], name


def test_seeded_sets_declare_caps_config_and_leaks(fp):
    """P5 step 4: p03-p08 carry the card-checked config / leak columns and the per-modality row caps."""
    assert fp.SETS["p03"].config == "split" and fp.SETS["p03"].cap <= 20_000
    assert fp.SETS["p04"].kind == "table" and fp.SETS["p04"].cap <= 100_000
    p05 = fp.SETS["p05"]
    assert p05.kind == "image" and p05.cap <= 8_000 and set(p05.leak) == {"image_id", "label_cat_dog"}
    # s40: p06-p08
    p06, p07, p08 = fp.SETS["p06"], fp.SETS["p07"], fp.SETS["p08"]
    assert p06.kind == "table" and p06.config == "subscription" and p06.cap <= 100_000 and "duration" not in p06.leak
    assert p07.kind == "table" and p07.cap <= 100_000 and len(p07.columns) == 55 and p07.columns[-1] == p07.target
    assert p07.skip_rows == 1
    assert len(set(p07.columns)) == 55
    assert p08.kind == "text" and p08.cap == 0  # ~12k rows: under the 20k text cap without subsampling
    # s79: harder image sets, all under the image cap; coarser label columns / file paths dropped
    for n in ("p09", "p10", "p11", "p12"):
        assert fp.SETS[n].kind == "image" and 0 < fp.SETS[n].cap <= 8_000, n
    assert fp.SETS["p10"].leak == ("path",) and fp.SETS["p10"].metric == "macro F1"
    assert set(fp.SETS["p12"].leak) == {"label", "manufacturer"} and fp.SETS["p12"].target == "variation"


def test_one_element_sequence_target_unwrapped(fp):
    import numpy as np
    img = lambda b: {"bytes": b, "path": None}  # noqa: E731
    df = pd.DataFrame({"image": [img(bytes([i])) for i in range(40)],
                       "label": [np.array([i % 4], dtype="uint8") for i in range(40)]})
    out, _ = fp.normalise({"all": df}, _spec(fp, kind="image"))
    assert all(isinstance(v, int) for o in out.values() for v in o["label"])
    assert sorted(set(out["train"]["label"])) == [0, 1, 2, 3]
    bad = df.copy()
    bad["label"] = [[0, 1]] * 40
    with pytest.raises(RuntimeError, match="length 1"):
        fp.normalise({"all": bad}, _spec(fp, kind="image"))


def test_headerless_data_file_named_by_columns(fp, monkeypatch, tmp_path):
    """s40: a headerless `.data` file (no split name -> pool) is read with the spec's names; a count mismatch fails."""
    rows = "".join(f"{i},{i * 2},{1 + i % 3}\n" for i in range(60)).encode()
    _fake_hub(fp, monkeypatch, tmp_path, {"x.data": rows, "loader.py": b"raise SystemExit"})
    spec = _spec(fp, kind="table", target="y", columns=("a", "b", "y"))
    frames, hashes = fp.read_hub(spec)
    assert list(hashes) == ["x.data"] and list(frames["all"].columns) == ["a", "b", "y"]
    assert len(frames["all"]) == 60  # the first line is data, not a header
    out, _ = fp.normalise(frames, spec)
    assert sum(len(v) for v in out.values()) == 60
    with pytest.raises(RuntimeError, match="2 column names for a file with 3 fields"):
        fp.read_hub(_spec(fp, kind="table", target="y", columns=("a", "y")))
    # a header line that does not fit the rows (fewer names) is skipped with skip_rows
    _fake_hub(fp, monkeypatch, tmp_path, {"x.data": b"a,y\n" + rows})
    frames, _ = fp.read_hub(_spec(fp, kind="table", target="y", columns=("a", "b", "y"), skip_rows=1))
    assert len(frames["all"]) == 60 and frames["all"]["a"].iloc[0] == 0


def test_readme_refuses_a_dataset_name(fp):
    with pytest.raises(ValueError, match="not neutral"):
        fp._readme("beans_leaf_disease", "d", "y", "accuracy", "x")


def test_reserved_specs_load_from_outside_file(fp, tmp_path):
    p = tmp_path / "reserved.json"
    p.write_text(json.dumps({"r1": {"kind": "table", "target": "y", "metric": "MCC", "desc": "d",
                                    "url": "https://example.org/x.csv", "url_sha256": "0" * 64,
                                    "leak": ["after"]}}), encoding="utf-8")
    specs = fp.load_specs(p)
    assert specs["r1"].leak == ("after",) and specs["r1"].metric == "MCC"
    p.write_text(json.dumps({"students": {"kind": "table", "target": "y", "metric": "m", "desc": "d"}}),
                 encoding="utf-8")
    with pytest.raises(ValueError, match="r<digits>"):
        fp.load_specs(p)
