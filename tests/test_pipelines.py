"""Floor pipelines and the evaluator: shapes, pickling, antisymmetry, in-fold fitting, routing."""
import pickle

import numpy as np
import pandas as pd
import pytest

from superagent import pipelines as P
from superagent.evaluate import cross_validate, route_floor
from superagent.folds import make_folds
from superagent.metrics import get_metric
from superagent.task import TARGET_COL, TaskSpec

RNG = np.random.default_rng(7)
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma".split()


def _spec(modality, feats, text=(), classes=(0, 1), image_col=None):
    return TaskSpec(task_dir="synthetic", modality=modality, target="y", classes=list(classes), metric="accuracy",
                    feature_cols=list(feats), text_cols=list(text), image_col=image_col, id_col=None, has_val=False,
                    n_rows={"train": 0})


def _sentence(n=8):
    return " ".join(RNG.choice(WORDS, n))


def _tabular(n=400):
    df = pd.DataFrame({"num": RNG.normal(size=n), "cat": RNG.choice(["a", "b", "c", None], n),
                       "num2": RNG.normal(size=n)})
    y = ((df["num"] > 0) ^ (df["cat"] == "a")).astype(int).to_numpy()
    return df, y


def _check_proba(p, n, k):
    assert p.shape == (n, k)
    assert np.all(np.isfinite(p)) and np.allclose(p.sum(1), 1, atol=1e-6)


@pytest.mark.parametrize("encoding", ["native", "ordinal", "onehot"])
def test_gbdt_encodings_unseen_category_and_pickle(encoding):
    X, y = _tabular()
    spec = _spec("tabular", X.columns)
    m = P.build({"family": "gbdt", "encoding": encoding}, spec).fit(X, y)
    Xt = X.head(20).copy()
    Xt.loc[Xt.index[:5], "cat"] = "never_seen"
    _check_proba(m.predict_proba(Xt), 20, 2)
    m2 = pickle.loads(pickle.dumps(m))
    assert np.allclose(m2.predict_proba(Xt), m.predict_proba(Xt))
    assert (m.predict_proba(X).argmax(1) == y).mean() > 0.8


def test_unknown_config_key_rejected():
    spec = _spec("tabular", ["num"])
    with pytest.raises(ValueError, match="bad config"):
        P.build({"family": "gbdt", "encodng": "onehot"}, spec)
    with pytest.raises(ValueError, match="unknown family"):
        P.build({"family": "nope"}, spec)


def test_tfidf_linear_multiclass_missing_class_in_fit():
    n = 300
    X = pd.DataFrame({"t": [_sentence() for _ in range(n)]})
    y = RNG.integers(0, 2, n)  # spec has 3 classes, fit sees 2
    spec = _spec("text", ["t"], text=["t"], classes=[0, 1, 2])
    m = P.build({"family": "tfidf_linear"}, spec).fit(X, y)
    p = m.predict_proba(X.head(10))
    _check_proba(p, 10, 3)
    assert np.all(p[:, 2] == 0)


def test_pair_tfidf_exactly_antisymmetric():
    n = 300
    A = [_sentence() for _ in range(n)]
    B = [_sentence() for _ in range(n)]
    X = pd.DataFrame({"a": A, "b": B})
    y = np.array([int(a.count("alpha") > b.count("alpha")) for a, b in zip(A, B)])
    spec = _spec("text", ["a", "b"], text=["a", "b"])
    m = P.build({"family": "pair_tfidf", "a": "a", "b": "b"}, spec).fit(X, y)
    p = m.predict_proba(X)
    swapped = m.predict_proba(X.rename(columns={"a": "b", "b": "a"}))
    _check_proba(p, n, 2)
    assert np.allclose(p[:, 1], 1 - swapped[:, 1], atol=1e-12)


def test_mixed_gbdt_and_pickle():
    n = 300
    X = pd.DataFrame({"t": [_sentence() for _ in range(n)], "num": RNG.normal(size=n)})
    y = (X["num"] > 0).astype(int).to_numpy()
    spec = _spec("mixed", ["t", "num"], text=["t"])
    m = P.build({"family": "mixed_gbdt", "svd_dims": 8}, spec).fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    _check_proba(m2.predict_proba(X.head(15)), 15, 2)
    with pytest.raises(ValueError, match="bad config"):
        P.build({"family": "mixed_gbdt", "bogus": 1}, spec)


def test_image_hist_handles_unreadable(tmp_path):
    from PIL import Image
    paths, y = [], []
    for i in range(40):
        c = i % 2
        p = tmp_path / f"{i}.png"
        Image.fromarray(np.full((32, 32, 3), 200 if c else 30, np.uint8)).save(p)
        paths.append(str(p)); y.append(c)
    paths[0] = str(tmp_path / "missing.png")
    X = pd.DataFrame({"img": paths})
    spec = _spec("image", ["img"], image_col="img")
    m = P.build({"family": "image_hist", "size": 32}, spec).fit(X, np.array(y))
    _check_proba(m.predict_proba(X), 40, 2)


def test_image_cnn_learns_and_pickles(tmp_path):
    """Bright vs dark squares (one unreadable file): the CNN learns it on CPU, survives pickling without its
    torch module, and the reloaded model predicts the same probabilities."""
    import pickle
    from PIL import Image
    rng = np.random.default_rng(0)
    paths, y = [], []
    for i in range(64):
        c = i % 2
        p = tmp_path / f"{i}.png"
        base = 190 if c else 60
        Image.fromarray(np.clip(base + rng.normal(0, 20, (24, 24, 3)), 0, 255).astype(np.uint8)).save(p)
        paths.append(str(p)); y.append(c)
    paths[0] = str(tmp_path / "missing.png")
    X = pd.DataFrame({"img": paths})
    spec = _spec("image", ["img"], image_col="img")
    m = P.build({"family": "image_cnn", "size": 16, "width": 8, "epochs": 15, "batch_size": 16, "device": "cpu"},
                spec).fit(X, np.array(y))
    pr = m.predict_proba(X)
    _check_proba(pr, 64, 2)
    assert (pr[1:].argmax(1) == np.array(y[1:])).mean() >= 0.9
    m2 = pickle.loads(pickle.dumps(m))
    assert m2._net is None
    assert np.allclose(m2.predict_proba(X), pr, atol=1e-6)


class _Spy:
    """Records the row index labels it is fitted on and predicts for."""
    log: list = []

    def __init__(self, spec):
        self.spec = spec

    def fit(self, X, y):
        _Spy.log.append(("fit", set(X.index)))
        self.p = np.bincount(y, minlength=self.spec.n_classes) / len(y)
        return self

    def predict_proba(self, X):
        _Spy.log.append(("predict", set(X.index)))
        return np.tile(self.p, (len(X), 1))


def test_fitted_rows_never_overlap_valid_rows():
    P.FAMILIES["_spy"] = _Spy
    try:
        n = 600
        groups = RNG.integers(0, 80, n)
        train = pd.DataFrame({"f": RNG.normal(size=n), TARGET_COL: RNG.integers(0, 2, n)},
                             index=pd.RangeIndex(1000, 1000 + n))
        st = {"entities": {"candidates": [{"kind": "pair_components", "val_row_overlap": 0.0, "recurring_values": 10}],
                           "groups": groups.tolist()}}
        plan = make_folds(train[TARGET_COL].to_numpy(), st)
        assert plan.scheme == "grouped"
        spec = _spec("tabular", ["f"])
        _Spy.log = []
        fit_log = []
        res = cross_validate({"family": "_spy"}, spec, train, None, plan, get_metric("accuracy"), fit_log=fit_log)
        holdout = set(train.index[plan.holdout_mask])
        events = _Spy.log
        assert len(fit_log) == plan.n_folds
        for i in range(plan.n_folds):
            (kind_f, fitted), (kind_p, valid) = events[2 * i], events[2 * i + 1]
            assert kind_f == "fit" and kind_p == "predict"
            assert not fitted & valid                    # no row on both sides
            assert not fitted & holdout and not valid & holdout
            fg = set(groups[train.index.get_indexer(list(fitted))])
            vg = set(groups[train.index.get_indexer(list(valid))])
            assert not fg & vg                           # no group on both sides
        assert np.isnan(res["oof"][plan.holdout_mask]).all()
        assert np.isfinite(res["oof"][~plan.holdout_mask]).all()
    finally:
        P.FAMILIES.pop("_spy", None)


def test_route_floor_structure_then_modality():
    pair = {"parallel": [{"kind": "text", "a": "x", "b": "z"}], "antisymmetry": {"antisymmetric": True}}
    s = _spec("text", ["x", "z"], text=["x", "z"])
    assert route_floor(s, pair)["family"] == "pair_tfidf"
    assert route_floor(s, {})["family"] == "tfidf_linear"
    assert route_floor(_spec("tabular", ["a"]), {})["family"] == "gbdt"
    assert route_floor(_spec("mixed", ["t", "n"], text=["t"]), {})["family"] == "mixed_gbdt"
    from superagent import encoders, menu
    img = _spec("image", ["i"], image_col="i")
    expect = "embed_image" if encoders.available("facebook/dinov2-small") else "image_cnn"
    assert route_floor(img, {})["family"] == expect          # P4: frozen DINOv2-S when its weights are here
    orig = menu.load_switches
    try:
        menu.load_switches = lambda *a, **k: {**orig(), "embed_image": False}
        assert route_floor(img, {})["family"] == "image_cnn"  # switched off -> CNN from scratch
    finally:
        menu.load_switches = orig
