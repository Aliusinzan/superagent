import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from superagent.metrics import UnknownMetricError
from superagent.task import TARGET_COL, TaskContractError, TaskSpec, load_task

SA_DATA = Path(os.environ["SA_DATA_TASKS"]) if os.environ.get("SA_DATA_TASKS") else (
    Path(r"C:\sa_data\tasks") if Path(r"C:\sa_data\tasks").exists() else Path(r"D:\sa_data\tasks"))
RNG = np.random.default_rng(0)


def _tab(n, with_target=True):
    df = pd.DataFrame({"num": RNG.normal(size=n), "cat": RNG.choice(["a", "b", "c"], n)})
    if with_target:
        df["outcome"] = RNG.choice(["yes", "no"], n)
    return df


def test_csv_with_labelled_test_never_reads_target(tmp_path):
    _tab(100).to_csv(tmp_path / "train.csv", index=False)
    _tab(30).to_csv(tmp_path / "val.csv", index=False)
    _tab(40).to_csv(tmp_path / "test.csv", index=False)  # labelled test file, like the course provides
    (tmp_path / "README.md").write_text("Predict the target `outcome`. Report macro-F1.", encoding="utf-8")
    lt = load_task(tmp_path, tmp_path / "_w")
    assert lt.spec.target == "outcome"
    assert "outcome" not in lt.test.columns and TARGET_COL not in lt.test.columns
    assert lt.spec.metric == "f1_macro"
    assert lt.spec.classes == ["no", "yes"]
    assert set(lt.train[TARGET_COL].unique()) <= {0, 1}
    assert lt.spec.n_rows == {"train": 100, "val": 30, "test": 40}
    assert lt.spec.modality == "tabular"


def test_target_inferred_from_missing_test_column(tmp_path):
    _tab(60).to_csv(tmp_path / "data_train.tsv", sep="\t", index=False)
    _tab(20, with_target=False).to_csv(tmp_path / "data_test.tsv", sep="\t", index=False)
    lt = load_task(tmp_path, tmp_path / "_w")
    assert lt.spec.target == "outcome"
    assert any("no metric" in w for w in lt.spec.warnings)
    assert lt.spec.has_val is False


def test_npy_separate_labels_names_from_readme(tmp_path):
    X = np.array([["red", 1, None], ["blue", 0, "x"]] * 20, dtype=object)
    for s in ["train", "val", "test"]:
        np.save(tmp_path / f"X_{s}.npy", X, allow_pickle=True)
    np.save(tmp_path / "y_train.npy", np.array([0, 1] * 20))
    np.save(tmp_path / "y_val.npy", np.array([1, 0] * 20))
    np.save(tmp_path / "y_test.npy", np.array([9] * 40))  # must never be opened
    (tmp_path / "Readme.md").write_text(
        "The columns in each `X_*.npy` file are `colour`, `flag`, `extra`. Report accuracy.", encoding="utf-8")
    lt = load_task(tmp_path, tmp_path / "_w")
    assert lt.spec.feature_cols == ["colour", "flag", "extra"]
    assert lt.spec.sources["array_columns"] == ["colour", "flag", "extra"]   # for the standalone predictor
    assert lt.spec.sources["test_label_file_ignored"] is True
    assert "y" not in lt.spec.sources["files"]["test"]
    assert lt.spec.classes == [0, 1]  # a 9 from y_test would show up here if it had been read


def test_text_and_input_restriction(tmp_path):
    words = "the a quick brown fox jumps over lazy dog today again".split()
    def sent():
        return " ".join(RNG.choice(words, 10))
    for s, n in [("train", 80), ("val", 20), ("test", 30)]:
        pd.DataFrame({"left": [sent() for _ in range(n)], "right": [sent() for _ in range(n)],
                      "noise": RNG.integers(0, 5, n), "y": RNG.integers(0, 2, n)}).to_csv(tmp_path / f"{s}.csv", index=False)
    (tmp_path / "README.md").write_text("Use `left` and `right` as input. The target `y` is 1 if left wins.", encoding="utf-8")
    lt = load_task(tmp_path, tmp_path / "_w")
    assert lt.spec.feature_cols == ["left", "right"]
    assert lt.spec.modality == "text"


def test_image_folders(tmp_path):
    from PIL import Image
    for split, classes in [("train", ["cat", "dog"]), ("test", [None])]:
        for c in classes:
            d = tmp_path / split / c if c else tmp_path / split
            d.mkdir(parents=True, exist_ok=True)
            for i in range(3):
                Image.new("RGB", (8, 8)).save(d / f"{i}.png")
    lt = load_task(tmp_path, tmp_path / "_w")
    assert lt.spec.modality == "image" and lt.spec.classes == ["cat", "dog"]
    assert lt.spec.n_rows["train"] == 6 and lt.spec.n_rows["test"] == 3
    # predictions are keyed by the test image's file name, not by row position
    assert lt.spec.id_col == "id" and lt.test["id"].tolist() == ["0.png", "1.png", "2.png"]
    assert lt.spec.feature_cols == ["__path__"]


def test_zip(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    _tab(50).to_csv(src / "train.csv", index=False)
    _tab(10, with_target=False).to_csv(src / "test.csv", index=False)
    task = tmp_path / "task"; task.mkdir()
    with zipfile.ZipFile(task / "data.zip", "w") as z:
        for f in src.iterdir():
            z.write(f, f.name)
    lt = load_task(task, tmp_path / "_w")
    assert lt.spec.n_rows["train"] == 50


def test_unknown_metric_fails_at_minute_zero(tmp_path):
    _tab(50).to_csv(tmp_path / "train.csv", index=False)
    _tab(10, with_target=False).to_csv(tmp_path / "test.csv", index=False)
    (tmp_path / "task.json").write_text(json.dumps({"metric": "G-mean"}), encoding="utf-8")
    with pytest.raises(UnknownMetricError):
        load_task(tmp_path, tmp_path / "_w")


def test_missing_test_file(tmp_path):
    _tab(50).to_csv(tmp_path / "train.csv", index=False)
    with pytest.raises(TaskContractError):
        load_task(tmp_path, tmp_path / "_w")


def test_spec_json_roundtrip(tmp_path):
    _tab(50).to_csv(tmp_path / "train.csv", index=False)
    _tab(10, with_target=False).to_csv(tmp_path / "test.csv", index=False)
    s = load_task(tmp_path, tmp_path / "_w").spec
    assert TaskSpec.from_json(s.to_json()) == s


@pytest.mark.skipif(not SA_DATA.exists(), reason="sample tasks not on this machine")
def test_sample_tasks_row_counts():
    a = load_task(SA_DATA / "headlines_ctr_clean").spec
    assert a.n_rows == {"train": 8301, "val": 940, "test": 3232}
    assert a.target == "label_pairwise" and a.metric == "accuracy" and a.feature_cols == ["headline_A", "headline_B"]
    b = load_task(SA_DATA / "in_vehicle_coupon_recommendation").spec
    assert b.n_rows == {"train": 8117, "val": 2030, "test": 2537}
    assert b.metric == "accuracy" and len(b.feature_cols) == 21 and b.feature_cols[0] == "temperature"
