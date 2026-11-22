"""P1 pool_val (TA, 2026-11-19): train + val pooled for the folds, the holdout and the final refit; test untouched."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superagent import folds as F
from superagent.cli import main
from superagent.seal import seal
from superagent.structure import detect_entities, pooled_entity_groups
from superagent.task import TARGET_COL

RNG = np.random.default_rng(7)


def _frame(n, target=True):
    x = RNG.normal(size=n)
    df = pd.DataFrame({"row_id": np.arange(n) + 1000, "num": x, "cat": RNG.choice(["a", "b", "c"], n)})
    if target:
        df["outcome"] = np.where(x + RNG.normal(scale=0.5, size=n) > 0, "yes", "no")
    return df


def _task(root, n_train=300, n_val=120, n_test=60):
    root.mkdir()
    _frame(n_train).to_csv(root / "train.csv", index=False)
    _frame(n_val).to_csv(root / "val.csv", index=False)
    _frame(n_test, target=False).to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text("Predict the target `outcome`. Report accuracy.", encoding="utf-8")
    return root


def _lt(n_train=80, n_val=30, n_test=20):
    def f(n, y=True):
        d = pd.DataFrame({"a": RNG.normal(size=n), "b": RNG.choice(["x", "y"], n)})
        if y:
            d[TARGET_COL] = RNG.integers(0, 2, n)
        return d
    spec = SimpleNamespace(target="label", task_dir="unused", feature_cols=["a", "b"], image_col=None)
    return SimpleNamespace(spec=spec, train=f(n_train), val=f(n_val), test=f(n_test, y=False))


def test_seal_pools_val_into_train(tmp_path, monkeypatch):
    import superagent.seal as S
    monkeypatch.setattr(S, "hash_tree", lambda p: {})
    lt = _lt()
    res = seal(lt, tmp_path, pool_val=True)
    tr = pd.read_parquet(tmp_path / "data" / "train.parquet")
    assert len(tr) == 110 and not (tmp_path / "data" / "val.parquet").exists()
    # train rows first, then val rows, in their own order
    assert np.allclose(tr["a"].to_numpy(), np.concatenate([lt.train["a"], lt.val["a"]]))
    assert res["pooled_val_rows"] == 30
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["pooled_val_rows"] == 30
    assert len(pd.read_parquet(tmp_path / "sealed" / "test_X.parquet")) == 20

    other = tmp_path / "unpooled"
    other.mkdir()
    assert seal(lt, other)["pooled_val_rows"] == 0
    assert len(pd.read_parquet(other / "data" / "train.parquet")) == 80
    assert len(pd.read_parquet(other / "data" / "val.parquet")) == 30


def test_pooled_groups_cover_every_row_and_keep_grouped_folds():
    # pair task: rows share entities within train; val entities are new (unseen at test time -> grouped folds)
    ents = [f"e{i}" for i in range(60)]
    def pairs(n, pool):
        return pd.DataFrame({"p": RNG.choice(pool, n), "q": RNG.choice(pool, n), TARGET_COL: RNG.integers(0, 2, n)})
    tr, va = pairs(400, ents[:45]), pairs(150, ents[45:])
    spec = SimpleNamespace(feature_cols=["p", "q"], image_col=None)
    lt = SimpleNamespace(spec=spec, train=tr, val=va)
    st = {"entities": detect_entities(lt, [{"kind": "text", "a": "p", "b": "q"}])}
    assert st["entities"].get("groups") is not None and len(st["entities"]["groups"]) == 400

    y = np.concatenate([tr[TARGET_COL], va[TARGET_COL]])
    # without recomputing, the train-only groups do not cover the pooled rows: refused, never silently misaligned
    with pytest.raises(ValueError, match="cover 400 rows"):
        F.make_folds(y, st, pool_val=True)
    stale = F.FoldPlan("grouped", "", 2, [42], np.zeros((1, 550), int), groups=np.zeros(400, int))
    assert F.check_contract(stale) == ["groups do not cover every fold row"]

    st["entities"].update(pooled_entity_groups(lt, st))
    assert len(st["entities"]["groups"]) == 550
    plan = F.make_folds(y, st, pool_val=True)
    assert plan.scheme == "grouped" and plan.pool_val and F.check_contract(plan) == []
    assert plan.summary()["pool_val"] is True
    # val rows are in the folds or the holdout like any other row
    assert set(np.unique(plan.fold_of[0][400:])) - {F.HOLDOUT}


def test_pooled_groups_empty_without_pair_groups():
    lt = _lt()
    assert pooled_entity_groups(lt, {"entities": {"candidates": []}}) == {}


def test_cli_pools_by_default_and_flag_turns_it_off(tmp_path):
    task = _task(tmp_path / "task")
    run = tmp_path / "run"
    assert main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "floor"]) == 0
    folds = json.loads((run / "folds.json").read_text(encoding="utf-8"))
    assert folds["pool_val"] is True
    assert folds["holdout_rows"] + sum(folds["fold_sizes"]) == 420
    assert not (run / "data" / "val.parquet").exists()
    assert json.loads((run / "state.json").read_text(encoding="utf-8"))["pool_val"] is True
    assert "val pooled: True" in (run / "final" / "run_report.md").read_text(encoding="utf-8")
    assert main(["verify", str(run)]) == 0

    off = tmp_path / "run_off"
    assert main(["run", str(task), "--out", str(off), "--timeout-min", "5", "--strategy", "floor",
                 "--no-pool-val"]) == 0
    folds = json.loads((off / "folds.json").read_text(encoding="utf-8"))
    assert folds["pool_val"] is False and folds["holdout_rows"] + sum(folds["fold_sizes"]) == 300
    assert len(pd.read_parquet(off / "data" / "val.parquet")) == 120
    cv = json.loads((off / "exps" / "floor" / "cv.json").read_text(encoding="utf-8"))
    assert cv.get("val_score") is not None
    assert main(["verify", str(off)]) == 0


SA_DATA = __import__("pathlib").Path(__import__("os").environ.get("SA_DATA_TASKS", r"C:\sa_data\tasks"))


@pytest.mark.skipif(not (SA_DATA / "in_vehicle_coupon_recommendation").exists(), reason="no task data")
def test_coupon_pooled_floor_and_ops():
    """Open targets (Gate 1 coupon floor 75.8 ± 1; 2.6 hand ops ~76.4) under the run's protocol with val pooled
    (holdout carved from the pooled rows, 5 stratified folds, seed 42). S38: floor 0.7551 (was 0.7463 train only),
    ops 0.7594. A test of pooling and the ops, never used for routing."""
    from superagent.evaluate import cross_validate
    from superagent.metrics import get_metric
    from superagent.structure import detect_structure
    from superagent.task import load_task
    lt = load_task(SA_DATA / "in_vehicle_coupon_recommendation")
    st = detect_structure(lt)
    st["entities"].update(pooled_entity_groups(lt, st))
    pooled = pd.concat([lt.train, lt.val[list(lt.train.columns)]], ignore_index=True)
    plan = F.make_folds(pooled[TARGET_COL].to_numpy(), st, pool_val=True)
    assert plan.scheme == "stratified" and F.check_contract(plan) == []
    freq = ["never", "less1", "1~3", "4~8", "gt8"]
    venue = {"Bar": "Bar", "Coffee House": "CoffeeHouse", "Carry out & Take away": "CarryAway",
             "Restaurant(<20)": "RestaurantLessThan20", "Restaurant(20-50)": "Restaurant20To50"}
    ops = [{"op": "ordinal_map", "col": o["column"], "order": o["order"]} for o in st["ordinal"]]
    ops += [{"op": "match_lookup", "key": "coupon", "table": venue, "order": freq},
            {"op": "cross", "cols": ["coupon", "expiration"]}, {"op": "cross", "cols": ["coupon", "time"]}]
    base = {"family": "gbdt", "encoding": "onehot", "n_estimators": 400, "learning_rate": 0.03,
            "colsample_bytree": 0.5, "subsample": 0.8, "min_child_samples": 10}
    m = get_metric(lt.spec.metric)
    floor = cross_validate(base, lt.spec, pooled, None, plan, m)["mean"]
    withops = cross_validate(dict(base, feature_ops=ops), lt.spec, pooled, None, plan, m)["mean"]
    assert abs(floor - 0.7551) < 0.002, floor
    assert abs(floor - 0.758) <= 0.01                    # Gate 1 band
    assert withops - floor >= 0.002, (floor, withops)
