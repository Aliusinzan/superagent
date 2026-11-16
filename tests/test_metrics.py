import numpy as np
import pytest
from sklearn import metrics as skm

from superagent.metrics import UnknownMetricError, find_metric_in_text, get_metric, known_metrics

RNG = np.random.default_rng(0)


def _proba(n, k):
    p = RNG.random((n, k))
    return p / p.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("k", [2, 4])
def test_matches_sklearn(k):
    y = RNG.integers(0, k, 200)
    p = _proba(200, k)
    pred = p.argmax(1)
    assert get_metric("accuracy")(y, p) == pytest.approx(skm.accuracy_score(y, pred))
    assert get_metric("balanced accuracy")(y, p) == pytest.approx(skm.balanced_accuracy_score(y, pred))
    assert get_metric("macro f1")(y, p) == pytest.approx(skm.f1_score(y, pred, average="macro"))
    assert get_metric("weighted-f1")(y, p) == pytest.approx(skm.f1_score(y, pred, average="weighted"))
    assert get_metric("mcc")(y, p) == pytest.approx(skm.matthews_corrcoef(y, pred))
    assert get_metric("kappa")(y, p) == pytest.approx(skm.cohen_kappa_score(y, pred))
    assert get_metric("log loss")(y, p) == pytest.approx(skm.log_loss(y, p, labels=list(range(k))))
    expect_auc = skm.roc_auc_score(y, p[:, 1]) if k == 2 else skm.roc_auc_score(y, p, multi_class="ovr")
    assert get_metric("roc-auc")(y, p) == pytest.approx(expect_auc)


def test_binary_1d_proba_and_explicit_pred():
    y = np.array([0, 1, 1, 0, 1])
    p1 = np.array([0.2, 0.9, 0.4, 0.3, 0.6])
    assert get_metric("accuracy")(y, p1) == pytest.approx(0.8)
    assert get_metric("accuracy")(y, p1, pred=(p1 > 0.35).astype(int)) == pytest.approx(1.0)


def test_single_class_fold():
    y = np.zeros(10, dtype=int)
    p = _proba(10, 2)
    assert np.isnan(get_metric("roc_auc")(y, p))
    assert 0.0 <= get_metric("accuracy")(y, p) <= 1.0
    assert get_metric("f1_macro")(y, p) >= 0.0


def test_multiclass_auc_with_missing_class():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = _proba(6, 3)
    assert np.isfinite(get_metric("roc_auc")(y, p))


def test_direction():
    assert get_metric("log_loss").greater_is_better is False
    assert get_metric("log_loss").better(0.3, 0.5)
    assert get_metric("accuracy").better(0.7, 0.6)
    assert get_metric("log_loss").sign == -1.0


def test_unknown_metric_fails_loudly():
    with pytest.raises(UnknownMetricError):
        get_metric("G-mean")


def test_find_metric_in_text():
    assert find_metric_in_text("Use the test set only for final evaluation and report **test accuracy**.") == ["accuracy"]
    assert find_metric_in_text("Evaluated by macro-F1.") == ["f1_macro"]
    assert find_metric_in_text("We report balanced accuracy.") == ["balanced_accuracy"]
    assert find_metric_in_text("Submissions scored with ROC AUC") == ["roc_auc"]
    assert find_metric_in_text("whether a driver would accept an offered coupon") == []


def test_registry_complete():
    for name in ["accuracy", "balanced_accuracy", "f1_macro", "f1_micro", "f1_weighted",
                 "roc_auc", "log_loss", "mcc", "cohen_kappa"]:
        assert name in known_metrics()
