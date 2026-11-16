"""Module 2.5 Tier 2A runners: gbdt backends (XGBoost, CatBoost), linear, pairwise modes."""
import pickle

import numpy as np
import pandas as pd
import pytest

from superagent import pipelines as P
from superagent.task import TaskSpec

RNG = np.random.default_rng(11)
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma".split()


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


CUDA = _cuda()


def _spec(feats, text=(), classes=(0, 1)):
    return TaskSpec(task_dir="synthetic", modality="tabular", target="y", classes=list(classes), metric="accuracy",
                    feature_cols=list(feats), text_cols=list(text), image_col=None, id_col=None, has_val=False,
                    n_rows={"train": 0})


def _tabular(n=500):
    df = pd.DataFrame({"num": RNG.normal(size=n), "cat": RNG.choice(["a", "b", "c", None], n),
                       "num2": RNG.normal(size=n)})
    df.loc[RNG.random(n) < 0.05, "num"] = np.nan
    y = ((df["num"].fillna(0) > 0) ^ (df["cat"] == "a")).astype(int).to_numpy()
    return df, y


def _check_proba(p, n, k):
    assert p.shape == (n, k)
    assert np.all(np.isfinite(p)) and np.allclose(p.sum(1), 1, atol=1e-6)


def _unseen(X):
    Xt = X.head(20).copy()
    Xt.loc[Xt.index[:5], "cat"] = "never_seen"
    return Xt


GBDT_CASES = [("xgboost", "cpu"), ("catboost", "cpu")] + ([("xgboost", "gpu"), ("catboost", "gpu")] if CUDA else [])


@pytest.mark.parametrize("backend, device", GBDT_CASES)
@pytest.mark.parametrize("encoding", ["native", "ordinal", "onehot"])
def test_gbdt_backends_learn_unseen_and_pickle(backend, device, encoding):
    X, y = _tabular()
    m = P.build({"family": "gbdt", "backend": backend, "device": device, "encoding": encoding,
                 "n_estimators": 60, "subsample": 0.8, "class_weight": "balanced"}, _spec(X.columns)).fit(X, y)
    Xt = _unseen(X)
    _check_proba(m.predict_proba(Xt), 20, 2)
    m2 = pickle.loads(pickle.dumps(m))
    assert np.allclose(m2.predict_proba(Xt), m.predict_proba(Xt))
    assert (m.predict_proba(X).argmax(1) == y).mean() > 0.8


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost", "catboost"])
def test_gbdt_multiclass_missing_class_and_single_class(backend):
    X, _ = _tabular(300)
    y = RNG.choice([0, 2], 300)                         # spec has 3 classes, fit sees 0 and 2
    spec = _spec(X.columns, classes=[0, 1, 2])
    m = P.build({"family": "gbdt", "backend": backend, "n_estimators": 20}, spec).fit(X, y)
    p = m.predict_proba(X.head(10))
    _check_proba(p, 10, 3)
    assert np.all(p[:, 1] == 0)
    m = P.build({"family": "gbdt", "backend": backend}, spec).fit(X, np.full(300, 2))
    assert np.all(m.predict_proba(X.head(4)) == [0, 0, 1])


def test_gbdt_seed_reproducible_and_bad_args():
    X, y = _tabular()
    for backend in ("xgboost", "catboost"):
        cfg = {"family": "gbdt", "backend": backend, "n_estimators": 30, "subsample": 0.7, "colsample_bytree": 0.7}
        p1 = P.build(cfg, _spec(X.columns)).fit(X, y).predict_proba(X)
        p2 = P.build(cfg, _spec(X.columns)).fit(X, y).predict_proba(X)
        assert np.array_equal(p1, p2)
    with pytest.raises(ValueError, match="device=gpu"):
        P.build({"family": "gbdt", "device": "gpu"}, _spec(X.columns))
    with pytest.raises(ValueError, match="colsample"):
        P.build({"family": "gbdt", "backend": "catboost", "device": "gpu", "colsample_bytree": 0.5}, _spec(X.columns))
    with pytest.raises(ValueError, match="backend"):
        P.build({"family": "gbdt", "backend": "sklearn"}, _spec(X.columns))


def test_mixed_gbdt_takes_a_backend():
    n = 300
    X = pd.DataFrame({"t": [" ".join(RNG.choice(WORDS, 6)) for _ in range(n)], "num": RNG.normal(size=n)})
    y = (X["num"] > 0).astype(int).to_numpy()
    m = P.build({"family": "mixed_gbdt", "backend": "xgboost", "svd_dims": 4, "n_estimators": 30},
                _spec(["t", "num"], text=["t"])).fit(X, y)
    assert (m.predict_proba(X).argmax(1) == y).mean() > 0.8


@pytest.mark.parametrize("encoding", ["onehot", "ordinal"])
@pytest.mark.parametrize("scaling", ["standard", "quantile", "none"])
@pytest.mark.parametrize("penalty", ["l2", "l1"])
def test_linear_learns_missing_unseen_pickle(encoding, scaling, penalty):
    n = 500
    X = pd.DataFrame({"num": RNG.normal(size=n), "cat": RNG.choice(["a", "b", "c", None], n),
                      "t": ["x"] * n})                  # a text column the linear family must ignore
    X.loc[RNG.random(n) < 0.05, "num"] = np.nan
    y = ((X["num"].fillna(0) + (X["cat"] == "a") * 2.0) > 0.5).astype(int).to_numpy()
    spec = _spec(["num", "cat", "t"], text=["t"])
    m = P.build({"family": "linear", "encoding": encoding, "scaling": scaling, "penalty": penalty, "C": 1.0},
                spec).fit(X, y)
    Xt = _unseen(X)
    _check_proba(m.predict_proba(Xt), 20, 2)
    assert np.allclose(pickle.loads(pickle.dumps(m)).predict_proba(Xt), m.predict_proba(Xt))
    assert (m.predict_proba(X).argmax(1) == y).mean() > 0.75


def test_linear_multiclass_and_bad_args():
    X, _ = _tabular(300)
    y = RNG.integers(0, 2, 300)
    spec = _spec(X.columns, classes=[0, 1, 2])
    _check_proba(P.build({"family": "linear", "class_weight": "balanced"}, spec).fit(X, y).predict_proba(X), 300, 3)
    for bad in ({"scaling": "minmax"}, {"penalty": "elasticnet"}, {"encoding": "native"}, {"Cc": 1}):
        with pytest.raises(ValueError):
            P.build({"family": "linear", **bad}, spec)


# ----------------------------------------------------------------------------- pairwise

def _teams(n=800, n_teams=12):
    """Bradley-Terry: each team has a strength; y = 1 if team a beats team b."""
    s = {f"T{i}": v for i, v in enumerate(RNG.normal(size=n_teams) * 2)}
    names = list(s)
    a = RNG.choice(names, n)
    b = np.array([RNG.choice([t for t in names if t != x]) for x in a])
    X = pd.DataFrame({"ta": a, "tb": b, "ra": [s[t] + RNG.normal(0, .3) for t in a],
                      "rb": [s[t] + RNG.normal(0, .3) for t in b]})
    y = (np.array([s[x] - s[z] for x, z in zip(a, b)]) + RNG.logistic(size=n) * 0.5 > 0).astype(int)
    return X, y


def _swap(X, a, b):
    return X.rename(columns={a: b, b: a})


@pytest.mark.parametrize("base", [{"family": "linear"}, {"family": "linear", "encoding": "ordinal"},
                                  {"family": "gbdt", "n_estimators": 40},
                                  {"family": "gbdt", "backend": "xgboost", "n_estimators": 40},
                                  {"family": "gbdt", "backend": "catboost", "n_estimators": 40}])
@pytest.mark.parametrize("cols", [("ta", "tb"), ("ra", "rb")])
def test_pairwise_difference_tabular_exactly_antisymmetric(base, cols):
    X, y = _teams()
    a, b = cols
    spec = _spec(X.columns)
    m = P.build({"family": "pairwise", "mode": "difference", "a": a, "b": b, "base": base}, spec).fit(X, y)
    p = m.predict_proba(X)
    _check_proba(p, len(X), 2)
    assert np.allclose(p[:, 1], 1 - m.predict_proba(_swap(X, a, b))[:, 1], atol=1e-12)
    assert (p.argmax(1) == y).mean() > 0.7
    assert np.allclose(pickle.loads(pickle.dumps(m)).predict_proba(X.head(9)), p[:9])


@pytest.mark.parametrize("mode", ["siamese", "cross"])
@pytest.mark.parametrize("base", [{"family": "linear"}, {"family": "gbdt", "n_estimators": 60},
                                  {"family": "gbdt", "backend": "catboost", "n_estimators": 60}])
def test_pairwise_siamese_cross_tabular(mode, base):
    X, y = _teams()
    m = P.build({"family": "pairwise", "mode": mode, "a": "ta", "b": "tb", "base": base,
                 "class_weight": "balanced"}, _spec(X.columns)).fit(X, y)
    Xt = X.head(20).copy()
    Xt.loc[Xt.index[:3], "ta"] = "T_unseen"
    _check_proba(m.predict_proba(Xt), 20, 2)
    assert (m.predict_proba(X).argmax(1) == y).mean() > 0.7


@pytest.mark.parametrize("mode", ["difference", "siamese", "cross"])
def test_pairwise_text_modes(mode):
    n = 400
    A = [" ".join(RNG.choice(WORDS, 8)) for _ in range(n)]
    B = [" ".join(RNG.choice(WORDS, 8)) for _ in range(n)]
    X = pd.DataFrame({"a": A, "b": B})
    y = np.array([int(a.count("alpha") > b.count("alpha")) for a, b in zip(A, B)])
    spec = _spec(["a", "b"], text=["a", "b"])
    m = P.build({"family": "pairwise", "mode": mode, "a": "a", "b": "b",
                 "base": {"family": "tfidf_linear", "C": 4.0, "char_ngrams": None}}, spec).fit(X, y)
    p = m.predict_proba(X)
    _check_proba(p, n, 2)
    if mode == "difference":
        assert np.allclose(p[:, 1], 1 - m.predict_proba(_swap(X, "a", "b"))[:, 1], atol=1e-12)
    assert (p.argmax(1) == y).mean() > 0.7


def test_pairwise_multiclass_siamese_and_refusals():
    X, _ = _teams(300)
    y = RNG.integers(0, 3, 300)
    spec3 = _spec(X.columns, classes=[0, 1, 2])
    m = P.build({"family": "pairwise", "mode": "siamese", "a": "ta", "b": "tb", "base": {"family": "linear"}}, spec3)
    _check_proba(m.fit(X, y).predict_proba(X.head(5)), 5, 3)
    bad = [({"mode": "difference", "base": {"family": "linear"}}, spec3, "binary"),
           ({"mode": "zigzag", "base": {"family": "linear"}}, _spec(X.columns), "mode"),
           ({"base": {"family": "image_cnn"}}, _spec(X.columns), "base"),
           ({"base": {"family": "tfidf_linear"}}, _spec(X.columns), "text columns"),
           ({"base": {"family": "linear", "bogus": 1}}, _spec(X.columns), "bogus"),
           ({"base": {"family": "gbdt", "drop_cols": ["ra"]}}, _spec(X.columns), "drop_cols")]
    for extra, spec, msg in bad:
        with pytest.raises(ValueError, match=msg):
            P.build({"family": "pairwise", "a": "ta", "b": "tb", **extra}, spec)
    with pytest.raises(ValueError, match="one kind"):
        P.build({"family": "pairwise", "a": "ta", "b": "ra", "base": {"family": "linear"}},
                _spec(X.columns)).fit(X, (y > 0).astype(int))
