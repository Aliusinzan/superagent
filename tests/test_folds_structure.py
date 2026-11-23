import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from superagent.folds import HOLDOUT, check_contract, make_folds
from superagent.structure import detect_structure
from superagent.task import load_task

SA_DATA = Path(os.environ["SA_DATA_TASKS"]) if os.environ.get("SA_DATA_TASKS") else (
    Path(r"C:\sa_data\tasks") if Path(r"C:\sa_data\tasks").exists() else Path(r"D:\sa_data\tasks"))
RNG = np.random.default_rng(1)


def test_stratified_contract():
    y = RNG.integers(0, 3, 1000)
    plan = make_folds(y, {"entities": {"candidates": []}}, n_repeats=3)
    assert plan.scheme == "stratified"
    assert check_contract(plan) == []
    assert 0.13 < plan.holdout_mask.mean() < 0.16          # under 5k rows -> ~15%
    big = make_folds(RNG.integers(0, 2, 6000), {"entities": {"candidates": []}})
    assert 0.09 < big.holdout_mask.mean() < 0.11           # otherwise ~10%
    assert set(np.unique(plan.fold_of[0])) == {HOLDOUT, 0, 1, 2, 3, 4}


def test_grouped_contract():
    groups = RNG.integers(0, 150, 1200)
    y = RNG.integers(0, 2, 1200)
    st = {"entities": {"candidates": [{"kind": "pair_components", "val_row_overlap": 0.0, "recurring_values": 10}],
                       "groups": groups.tolist()}}
    plan = make_folds(y, st)
    assert plan.scheme == "grouped"
    assert check_contract(plan) == []


def test_small_data_holdout_and_rare_class():
    y = np.array([0] * 200 + [1] * 3)
    plan = make_folds(y, {"entities": {"candidates": []}})
    assert plan.n_folds <= 3 and check_contract(plan) == []


def _write_pair_task(root: Path, swap_names: bool = False):
    """Synthetic pair task; entities reused within train, unseen in val."""
    words = [f"w{i}" for i in range(300)]
    def items(lo, hi):
        return [" ".join(RNG.choice(words, 9)) + f" item{i}" for i in range(lo, hi)]
    tr_items, va_items = items(0, 400), items(400, 500)
    def pairs(pool, n):
        a = RNG.choice(pool, n); b = RNG.choice(pool, n)
        score = lambda s: hash(s) % 1000  # a latent quality per item; label = A beats B
        return pd.DataFrame({"first": a, "second": b, "win": [int(score(x) > score(y)) for x, y in zip(a, b)]})
    tr, va, te = pairs(tr_items, 800), pairs(va_items, 100), pairs(va_items, 100).drop(columns="win")
    if swap_names:
        ren = {"first": "colX", "second": "colY", "win": "outcome_flag"}
        tr, va, te = tr.rename(columns=ren)[["colY", "colX", "outcome_flag"]], va.rename(columns=ren), te.rename(columns=ren)
    root.mkdir(parents=True, exist_ok=True)
    tr.to_csv(root / "train.csv", index=False); va.to_csv(root / "val.csv", index=False); te.to_csv(root / "test.csv", index=False)


def test_pair_routing_is_name_independent(tmp_path):
    """Generality: a renamed, reordered copy must give the same structure and fold scheme."""
    _write_pair_task(tmp_path / "orig")
    _write_pair_task(tmp_path / "disguised", swap_names=True)
    out = []
    for d in ["orig", "disguised"]:
        lt = load_task(tmp_path / d, tmp_path / f"_w{d}")
        st = detect_structure(lt)
        plan = make_folds(lt.train["__target__"].to_numpy(), st)
        out.append((len(st["parallel"]), bool(st["antisymmetry"]["antisymmetric"]), plan.scheme))
        assert check_contract(plan) == []
    assert out[0] == out[1] == (1, True, "grouped")


@pytest.mark.skipif(not SA_DATA.exists(), reason="sample tasks not on this machine")
def test_sample_tasks_structure_and_folds():
    a = load_task(SA_DATA / "headlines_ctr_clean"); sa = detect_structure(a)
    pa = make_folds(a.train["__target__"].to_numpy(), sa)
    assert sa["antisymmetry"]["antisymmetric"] and pa.scheme == "grouped" and check_contract(pa) == []   # K8
    b = load_task(SA_DATA / "in_vehicle_coupon_recommendation"); sb = detect_structure(b)
    pb = make_folds(b.train["__target__"].to_numpy(), sb)
    assert pb.scheme == "stratified"                                                                    # K8
    assert sb["constants"]["constant"] == ["toCoupon_GEQ5min"]
    assert ["direction_same", "direction_opp"] in sb["constants"]["complementary"]
    assert sb["entities"]["conflicting_groups"] == 43
    assert len(sb["missing"]) == 5


def test_image_duplicates_by_content(tmp_path):
    """Image-only task: rows are compared by file content, not by an empty feature set."""
    import shutil

    from PIL import Image

    from superagent.structure import detect_entities
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for cls in ("a", "b"):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            for i in range(6):
                Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).save(d / f"{split}{i}.png")
    (tmp_path / "test").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "test" / "t0.png")
    res = detect_entities(load_task(tmp_path, tmp_path / "_w"), [])
    assert res["duplicate_feature_rows"] == 0 and res["val_rows_seen_in_train"] == 0.0
    assert res["conflicting_groups"] == 0
    # one val image is a byte copy of a train image under another name -> 1 of 12 val rows seen
    shutil.copy(tmp_path / "train" / "a" / "train0.png", tmp_path / "val" / "b" / "copy.png")
    (tmp_path / "val" / "b" / "val0.png").unlink()
    res = detect_entities(load_task(tmp_path, tmp_path / "_w2"), [])
    assert res["val_rows_seen_in_train"] == round(1 / 12, 4)


# ----------------------------------------------------------------------------- tiny classes (audit 2026-11-23)

@pytest.mark.parametrize("n_min", [1, 2, 3])
def test_tiny_minority_class_stays_in_the_folds(n_min):
    """The holdout never takes a 1-2 row class's rows; with >= 2 rows left every training fold sees the class.
    Before the fix, 2 minority rows out of 13 lost one to an unstratified holdout and fold 0 trained on one class."""
    y = np.array([1] * n_min + [0] * 11)
    plan = make_folds(y, {"entities": {"candidates": []}}, n_folds=5)
    assert check_contract(plan) == []
    ho = plan.holdout_mask
    assert (y[~ho] == 1).sum() >= min(n_min, 2)
    if n_min >= 2:
        for tr, _ in plan.splits(0):
            assert set(y[tr]) == {0, 1}
    else:
        assert any("one row" in n for n in plan.notes)


def test_tiny_class_multiclass_folds_respect_rest_counts():
    y = np.array([2] * 2 + [1] * 40 + [0] * 60)
    plan = make_folds(y, {"entities": {"candidates": []}}, n_folds=5)
    assert check_contract(plan) == [] and plan.n_folds == 2
    assert (y[plan.holdout_mask] == 2).sum() == 0
