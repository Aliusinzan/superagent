"""Module 2.6 feature ops and 2.7 structure detectors. Every op is unit-tested on an unrelated synthetic
table; the coupon numbers are regression tests (never routing rules) and skip without the data."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from superagent import menu as M
from superagent.features import FeatureOps, FeaturedModel, entity_overlap
from superagent.pipelines import build
from superagent.structure import (conflicting_duplicates, detect_ordinal, level_anchor, nested_chains)
from superagent.task import TARGET_COL, LoadedTask, TaskSpec

SA_DATA = Path(__import__("os").environ.get("SA_DATA_TASKS", r"C:\sa_data\tasks"))
SW = {"gbdt": True, "linear": True, "tfidf_linear": True}


def _table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "size": rng.choice(["tiny", "big", "mid"], n),
        "shade": rng.choice(["red", "blue"], n),
        "weight": rng.normal(size=n),
        "plan": rng.choice(["alpha", "beta"], n),
        "use_alpha": rng.choice(["lo", "hi"], n),
        "use_beta": rng.choice(["lo", "hi"], n),
        "owner": rng.choice([f"o{i}" for i in range(40)], n),
        "note": ["some words"] * n,
    })
    df.loc[:5, "size"] = None
    # label depends on the plan-matched usage column and on the owner
    used = np.where(df["plan"] == "alpha", df["use_alpha"], df["use_beta"])
    owner_bias = df["owner"].str[1:].astype(int) % 2
    y = ((used == "hi").astype(int) + owner_bias + rng.normal(scale=0.3, size=n) > 1).astype(int)
    return df, y.to_numpy()


def _spec(cols, k=2, text=()):
    return TaskSpec(task_dir="synthetic", modality="tabular", target="y", classes=list(range(k)), metric="accuracy",
                    feature_cols=list(cols), text_cols=list(text), image_col=None, id_col=None, has_val=False,
                    n_rows={"train": 400})


# ----------------------------------------------------------------------------- ops

def test_cross_and_ordinal():
    X, y = _table()
    fo = FeatureOps([{"op": "cross", "cols": ["size", "shade"]},
                     {"op": "ordinal_map", "col": "size", "order": ["tiny", "mid", "big"]}], 2)
    T = fo.fit_transform(X, y)
    assert list(T.columns) == ["cross(size+shade)", "ordinal_map(size)"]
    assert T["cross(size+shade)"].iloc[10] == f"{X['size'].iloc[10]}|{X['shade'].iloc[10]}"
    assert T["cross(size+shade)"].iloc[0] == "<NA>|" + X["shade"].iloc[0]   # missing part kept as a level
    assert T["ordinal_map(size)"].iloc[0] != T["ordinal_map(size)"].iloc[0]  # missing -> NaN
    pos = X["size"].map({"tiny": 0, "mid": 1, "big": 2})
    assert np.allclose(T["ordinal_map(size)"].iloc[6:], pos.iloc[6:])
    new = pd.DataFrame({"size": ["huge"], "shade": ["red"]})
    assert np.isnan(fo.transform(new)["ordinal_map(size)"].iloc[0])        # unknown level -> NaN


def test_ordinal_numeric_spellings_agree():
    X = pd.DataFrame({"v": [1, 2, 3, 1]})
    T = FeatureOps([{"op": "ordinal_map", "col": "v", "order": ["3", 2.0, 1]}], 2).fit_transform(X, np.array([0, 1, 0, 1]))
    assert T.iloc[:, 0].tolist() == [2, 1, 0, 2]


def test_entity_key_rare_and_counts():
    X = pd.DataFrame({"a": ["x", "x", "y", "z", "z", "z"], "b": [1, 1, 1, 2, 2, 2]})
    fo = FeatureOps([{"op": "entity_key", "cols": ["a", "b"]}], 2)
    T = fo.fit_transform(X, np.array([0, 1, 0, 1, 1, 0]))
    assert T["entity_key(a+b)"].tolist() == ["x|1", "x|1", None, "z|2", "z|2", "z|2"]   # seen once -> missing
    assert T["entity_key(a+b)#n"].tolist() == [2, 2, 1, 3, 3, 3]
    U = fo.transform(pd.DataFrame({"a": ["z", "q"], "b": [2, 2]}))
    assert U["entity_key(a+b)"].tolist() == ["z|2", None] and U["entity_key(a+b)#n"].tolist() == [3, 0]


def test_entity_rate_never_sees_own_label():
    n = 200
    X = pd.DataFrame({"id": [f"r{i}" for i in range(n)]})          # every entity appears once
    y = np.random.default_rng(1).integers(0, 2, n)
    fo = FeatureOps([{"op": "entity_rate", "cols": ["id"], "smoothing": 0}], 2)
    T = fo.fit_transform(X, y)
    # training rows get inner out-of-fold rates: an unseen entity -> that inner fold's prior, never its own label
    assert T.iloc[:, 0].between(0.3, 0.7).all()
    # prediction uses the whole training fold: a seen entity with smoothing 0 -> its own rate exactly
    assert np.allclose(fo.transform(X).iloc[:, 0], y)


def test_entity_rate_smoothing_and_multiclass():
    X = pd.DataFrame({"g": ["a"] * 30 + ["b"] * 30})
    y = np.array([0] * 30 + [1] * 15 + [2] * 15)
    fo = FeatureOps([{"op": "entity_rate", "cols": ["g"], "smoothing": 10}], 3)
    T = fo.fit_transform(X, y)
    assert list(T.columns) == ["entity_rate(g)#p0", "entity_rate(g)#p1", "entity_rate(g)#p2"]
    U = fo.transform(pd.DataFrame({"g": ["a", "unseen"]}))
    prior = np.array([0.5, 0.25, 0.25])
    assert np.allclose(U.iloc[0], (np.array([30, 0, 0]) + 10 * prior) / 40)
    assert np.allclose(U.iloc[1], prior)


def test_match_lookup_reads_the_assigned_column():
    X, y = _table()
    op = {"op": "match_lookup", "key": "plan", "table": {"alpha": "use_alpha", "beta": "use_beta"},
          "order": ["lo", "hi"]}
    T = FeatureOps([op], 2).fit_transform(X, y)
    want = np.where(X["plan"] == "alpha", X["use_alpha"], X["use_beta"])
    assert (T["match_lookup(plan)"].to_numpy() == want).all()
    assert (T["match_lookup(plan)#ord"].to_numpy() == (want == "hi")).all()
    U = FeatureOps([op], 2).fit(X, y).transform(pd.DataFrame({"plan": ["gamma"], "use_alpha": ["hi"], "use_beta": ["hi"]}))
    assert U.iloc[0, 0] is None and np.isnan(U.iloc[0, 1])


def test_featured_model_fitted_in_fold_and_pickles():
    X, y = _table()
    cols = [c for c in X.columns if c != "note"]
    spec = _spec(cols)
    ops = [{"op": "entity_key", "cols": ["owner"]}, {"op": "entity_rate", "cols": ["owner"]},
           {"op": "match_lookup", "key": "plan", "table": {"alpha": "use_alpha", "beta": "use_beta"}}]
    m = build({"family": "gbdt", "n_estimators": 50, "feature_ops": ops}, spec)
    assert isinstance(m, FeaturedModel)
    m.fit(X[cols].iloc[:200], y[:200])
    counts = m.ops.state[0]["counts"]
    assert sum(counts.values()) == 200                                  # state from the training rows only
    assert counts == X["owner"].iloc[:200].value_counts().to_dict()
    p = m.predict_proba(X[cols].iloc[200:])
    assert p.shape == (200, 2)
    m2 = pickle.loads(pickle.dumps(m))
    assert np.array_equal(m2.predict_proba(X[cols].iloc[200:]), p)


def test_ops_help_where_the_signal_lives():
    """The label is the plan-matched usage column (an interaction a linear model cannot form); the lookup
    exposes exactly that."""
    from sklearn.metrics import accuracy_score
    X, _ = _table(n=1200)
    flip = np.random.default_rng(3).random(len(X)) < 0.1
    y = (np.where(X["plan"] == "alpha", X["use_alpha"], X["use_beta"]) == "hi").astype(int) ^ flip
    cols = [c for c in X.columns if c != "note"]
    spec = _spec(cols)
    ops = [{"op": "match_lookup", "key": "plan", "table": {"alpha": "use_alpha", "beta": "use_beta"}}]
    acc = {}
    for name, cfg in {"plain": {"family": "linear"}, "ops": {"family": "linear", "feature_ops": ops}}.items():
        m = build(cfg, spec).fit(X[cols].iloc[:800], y[:800])
        acc[name] = accuracy_score(y[800:], m.predict_proba(X[cols].iloc[800:]).argmax(1))
    assert acc["ops"] > acc["plain"] + 0.03, acc


def test_column_names_do_not_matter():
    X, y = _table()
    cols = [c for c in X.columns if c != "note"]
    ops = [{"op": "cross", "cols": ["size", "shade"]}, {"op": "entity_rate", "cols": ["owner"]},
           {"op": "match_lookup", "key": "plan", "table": {"alpha": "use_alpha", "beta": "use_beta"}}]
    ren = {c: f"c{i}" for i, c in enumerate(cols)}
    ops2 = json.loads(json.dumps(ops))
    for o in ops2:
        for k in ("cols",):
            if k in o:
                o[k] = [ren[c] for c in o[k]]
        if o["op"] == "match_lookup":
            o["key"] = ren[o["key"]]
            o["table"] = {kv: ren[c] for kv, c in o["table"].items()}
    a = build({"family": "gbdt", "n_estimators": 30, "feature_ops": ops}, _spec(cols)).fit(X[cols], y)
    b = build({"family": "gbdt", "n_estimators": 30, "feature_ops": ops2},
              _spec(list(ren.values()))).fit(X[cols].rename(columns=ren), y)
    assert np.allclose(a.predict_proba(X[cols]), b.predict_proba(X[cols].rename(columns=ren)))


def test_entity_overlap():
    a = pd.DataFrame({"u": ["p", "q", "r"], "v": [1, 1, 2]})
    b = pd.DataFrame({"u": ["p", "q", "s", "r"], "v": [1, 2, 1, 2]})
    assert entity_overlap(a, b, ["u"]) == 0.75 and entity_overlap(a, b, ["u", "v"]) == 0.5


# ----------------------------------------------------------------------------- menu

def test_menu_admits_ops_and_passes_them_on():
    X, y = _table()
    cols = [c for c in X.columns if c != "note"]
    raw = {"family": "gbdt", "feature_ops": [
        {"op": "cross", "cols": ["size", "shade"]},
        {"op": "match_lookup", "key": "plan", "table": {"alpha": "use_alpha", "beta": "use_beta"}}]}
    a = M.admit(raw, _spec(cols), switches=SW)
    assert a.runner["feature_ops"][1] == {"op": "match_lookup", "key": "plan",
                                          "table": {"alpha": "use_alpha", "beta": "use_beta"}}


@pytest.mark.parametrize("raw, stage, text", [
    ({"family": "tfidf_linear", "feature_ops": [{"op": "cross", "cols": ["size", "shade"]}]}, "data", "tabular family"),
    ({"family": "gbdt", "feature_ops": [{"op": "cross", "cols": ["size", "note"]}]}, "data", "note"),
    ({"family": "gbdt", "feature_ops": [{"op": "match_lookup", "key": "plan", "table": {"alpha": "zzz"}}]}, "data", "zzz"),
    ({"family": "gbdt", "feature_ops": [{"op": "match_lookup", "key": "plan", "table": {}}]}, "schema", "table"),
    ({"family": "gbdt", "feature_ops": [{"op": "ordinal_map", "col": "size", "order": ["a"]}]}, "schema", "order"),
])
def test_menu_rejects_bad_ops(raw, stage, text, tmp_path):
    X, _ = _table()
    with pytest.raises(M.MenuRejected) as ei:
        M.admit(raw, _spec(list(X.columns), text=["note"]), run_dir=tmp_path, switches=SW)
    assert ei.value.stage == stage and text in ei.value.reason, ei.value.reason
    assert (tmp_path / "menu_refusals.jsonl").exists()


def test_menu_entity_ops_need_val_entities_seen_in_train(tmp_path):
    X, y = _table()
    cols = [c for c in X.columns if c != "note"]
    tr = X.iloc[:300]
    seen, unseen = X.iloc[300:].copy(), X.iloc[300:].copy()
    unseen["owner"] = "new_" + unseen["owner"]
    raw = {"family": "gbdt", "feature_ops": [{"op": "entity_rate", "cols": ["owner"]}]}
    assert M.admit(raw, _spec(cols), switches=SW, data=(tr, seen)).runner["feature_ops"]
    with pytest.raises(M.MenuRejected) as ei:
        M.admit(raw, _spec(cols), run_dir=tmp_path, switches=SW, data=(tr, unseen))
    assert ei.value.stage == "data" and "seen in train" in ei.value.reason
    # read from the run directory when no frames are passed
    (tmp_path / "data").mkdir()
    tr.to_parquet(tmp_path / "data" / "train.parquet")
    unseen.to_parquet(tmp_path / "data" / "val.parquet")
    with pytest.raises(M.MenuRejected):
        M.admit({"family": "gbdt", "feature_ops": [{"op": "entity_key", "cols": ["owner"]}]}, _spec(cols),
                run_dir=tmp_path, switches=SW)
    # non-entity ops are not affected
    M.admit({"family": "gbdt", "feature_ops": [{"op": "cross", "cols": ["owner", "plan"]}]}, _spec(cols),
            run_dir=tmp_path, switches=SW)


def test_featured_experiment_packages_standalone(tmp_path):
    from superagent.executor import run_experiment
    from superagent.package import package
    from test_executor import _run_dir
    run, _ = _run_dir(tmp_path)
    (run / "manifest.json").write_text(json.dumps({"test_rows": 50}), encoding="utf-8")
    cfg = {"family": "gbdt", "feature_ops": [{"op": "cross", "cols": ["c", "c"]}, {"op": "entity_rate", "cols": ["c"]},
                                             {"op": "ordinal_map", "col": "c", "order": ["a", "b"]}]}
    res = run_experiment(run, "ops", cfg, timeout_s=300)
    assert res["status"] == "ok", res
    assert package(run, "ops")["standalone_identical"]


# ----------------------------------------------------------------------------- 2.7 detectors

@pytest.mark.parametrize("v, want", [
    ("never", 0.0), ("less1", 0.5), ("1~3", 2.0), ("4~8", 6.0), ("gt8", 8.5), ("below21", 20.5), ("50plus", 50.5),
    ("$12500 - $24999", 18749.5), ("Less than $12500", 12499.5), ("$100000 or More", 100000.5),
    ("7AM", 7.0), ("10PM", 22.0), ("12am", 0.0), ("3:30 pm", 15.5), ("red", None), ("a1b2c3", None),
])
def test_level_anchor(v, want):
    assert level_anchor(v) == want


def _lt(df, y, text=()):
    spec = _spec(list(df.columns), text=text)
    tr = df.copy()
    tr[TARGET_COL] = y
    return LoadedTask(spec=spec, train=tr, val=None, test=df.head(1))


def test_detect_ordinal_synthetic():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({
        "q1": rng.choice(["none", "under 5", "5-10", "over 10"], n),     # ordinal
        "q2": rng.choice(["red", "green", "blue"], n),                   # no numbers
        "q3": rng.choice(["2 cats", "3 dogs", "x"], n),                  # one level has no number
        "q4": rng.choice(["1", "2"], n),                                 # two levels only
        "q5": rng.integers(0, 9, n),                                     # numeric already
        "q6": rng.choice(["1-2", "1.5", "3"], n),                        # tie in anchors (1.5)
    })
    out = detect_ordinal(_lt(df, rng.integers(0, 2, n)))
    assert [o["column"] for o in out] == ["q1"]
    assert out[0]["order"] == ["none", "under 5", "5-10", "over 10"]


def test_nested_chains_synthetic():
    rng = np.random.default_rng(0)
    d = rng.integers(0, 4, 500)
    tr = pd.DataFrame({"k": 1, "g1": (d >= 1).astype(int), "g2": (d >= 2).astype(int), "g3": (d >= 3).astype(int),
                       "s": rng.integers(0, 2, 500)})
    tr["t"] = 1 - tr["s"]
    from superagent.structure import detect_constants
    const = detect_constants(_lt(tr, rng.integers(0, 2, 500)))
    ch = nested_chains(const, tr)
    assert len(ch) == 1 and ch[0]["chain"] == ["g3", "g2", "g1"] and ch[0]["constant_members"] == ["k"]
    assert sorted(ch[0]["merged_levels"]) == [0, 1, 2, 3]


def test_conflicting_duplicates_noise_floor():
    key = pd.Series(["a", "a", "a", "b", "b", "c"])
    y = pd.Series([0, 0, 1, 1, 0, 1])
    r = conflicting_duplicates(key, y)
    assert r == {"conflicting_groups": 2, "conflicting_rows": 5, "noise_floor_errors": 2,
                 "noise_floor_error_rate": round(2 / 6, 5)}


# ----------------------------------------------------------------------------- coupon regression (not routing)

needs_coupon = pytest.mark.skipif(not (SA_DATA / "in_vehicle_coupon_recommendation").exists(), reason="no task data")


@needs_coupon
def test_coupon_detectors():
    from superagent.structure import detect_structure
    from superagent.task import load_task
    st = detect_structure(load_task(SA_DATA / "in_vehicle_coupon_recommendation"))
    assert len(st["ordinal"]) == 8
    assert len(st["nested_chains"]) == 1 and st["nested_chains"][0]["n_columns"] == 3
    assert st["entities"]["conflicting_groups"] == 43


@needs_coupon
def test_coupon_hand_ops_beat_the_floor():
    """Hand-written ops (a test of the ops, never used for routing) on the floor's LightGBM settings, under the
    run's own protocol (stratified folds, holdout carved, val never fitted). S11: floor 74.63, ops 74.93 in this
    op order (75.29 in another order: colsample 0.5 draws differ by column order, so the gain is ~1 SE)."""
    from superagent.evaluate import cross_validate
    from superagent.folds import make_folds
    from superagent.metrics import get_metric
    from superagent.structure import detect_structure
    from superagent.task import load_task
    lt = load_task(SA_DATA / "in_vehicle_coupon_recommendation")
    st = detect_structure(lt)
    plan = make_folds(lt.train[TARGET_COL].to_numpy(), st)
    freq = ["never", "less1", "1~3", "4~8", "gt8"]
    venue = {"Bar": "Bar", "Coffee House": "CoffeeHouse", "Carry out & Take away": "CarryAway",
             "Restaurant(<20)": "RestaurantLessThan20", "Restaurant(20-50)": "Restaurant20To50"}
    ops = [{"op": "ordinal_map", "col": o["column"], "order": o["order"]} for o in st["ordinal"]]   # detector output
    ops += [{"op": "match_lookup", "key": "coupon", "table": venue, "order": freq},
            {"op": "cross", "cols": ["coupon", "expiration"]}, {"op": "cross", "cols": ["coupon", "time"]}]
    base = {"family": "gbdt", "encoding": "onehot", "n_estimators": 400, "learning_rate": 0.03,
            "colsample_bytree": 0.5, "subsample": 0.8, "min_child_samples": 10}
    m = get_metric(lt.spec.metric)
    floor = cross_validate(base, lt.spec, lt.train, None, plan, m)["mean"]
    withops = cross_validate(dict(base, feature_ops=ops), lt.spec, lt.train, None, plan, m)["mean"]
    assert abs(floor - 0.7463) < 0.002, floor
    assert withops - floor >= 0.002, (floor, withops)
