"""Module 2.11: the selection rule on synthetic leaderboards (every branch), plus threshold off and holdout."""
import numpy as np
import pandas as pd
import pytest

from superagent import evaluate as E
from superagent import menu as M
from superagent.folds import make_folds
from superagent.metrics import get_metric
from superagent.task import TARGET_COL, TaskSpec

ACC = get_metric("accuracy")
LL = get_metric("log_loss")


def _c(family, folds, name=None, **extra):
    return {"name": name or family, "config": {"family": family, **extra}, "fold_scores": folds}


# ----------------------------------------------------------------------------- paired gate

def test_gate_accepts_consistent_gain():
    inc = [0.70, 0.72, 0.68, 0.71, 0.69]
    cand = [s + g for s, g in zip(inc, [0.010, 0.012, 0.008, 0.011, 0.009])]
    g = E.paired_gate(cand, inc, ACC)
    assert g["accept"] and g["lower"] > 0 and g["mean_diff"] == pytest.approx(0.01)


def test_gate_rejects_higher_mean_with_noisy_pairs():
    # mean gain is positive, but one fold loses badly: the 80% lower bound is below zero
    inc = [0.70, 0.70, 0.70, 0.70, 0.70]
    cand = [0.73, 0.73, 0.73, 0.73, 0.62]
    g = E.paired_gate(cand, inc, ACC)
    assert g["mean_diff"] > 0 and not g["accept"] and g["lower"] < 0


def test_gate_is_paired_not_unpaired():
    # huge fold-to-fold spread, tiny consistent gain: an unpaired test would never accept this
    inc = [0.50, 0.90, 0.60, 0.80, 0.70]
    cand = [s + 0.005 + 0.0005 * i for i, s in enumerate(inc)]
    assert E.paired_gate(cand, inc, ACC)["accept"]


def test_gate_rejects_worse_and_equal():
    inc = [0.70, 0.72, 0.68, 0.71, 0.69]
    assert not E.paired_gate([s - 0.01 for s in inc], inc, ACC)["accept"]
    eq = E.paired_gate(inc, inc, ACC)
    assert not eq["accept"] and eq["reason"] == "no gain on any fold"


def test_gate_constant_gain_accepted():
    inc = [0.70, 0.72, 0.68]
    g = E.paired_gate([s + 0.02 for s in inc], inc, ACC)
    assert g["accept"] and g["se"] == pytest.approx(0, abs=1e-12)


def test_gate_log_loss_lower_is_better():
    inc = [0.60, 0.62, 0.58, 0.61, 0.59]
    lower = [s - 0.03 - 0.001 * i for i, s in enumerate(inc)]
    higher = [s + 0.03 + 0.001 * i for i, s in enumerate(inc)]
    assert E.paired_gate(lower, inc, LL)["accept"]          # lower log loss wins
    assert not E.paired_gate(higher, inc, LL)["accept"]
    assert E.paired_gate(lower, inc, LL)["mean_diff"] > 0   # reported in the better direction


def test_gate_drops_nan_pairs_and_needs_two():
    inc = [0.70, np.nan, 0.68, 0.71, 0.69]
    cand = [0.72, 0.75, np.nan, 0.73, 0.71]
    g = E.paired_gate(cand, inc, ACC)
    assert g["n_pairs"] == 3 and g["dropped_pairs"] == 2 and g["accept"]
    one = E.paired_gate([0.9, np.nan], [0.5, 0.5], ACC)
    assert not one["accept"] and one["n_pairs"] == 1


def test_gate_unpaired_lengths_raise():
    with pytest.raises(ValueError):
        E.paired_gate([0.7, 0.7], [0.7, 0.7, 0.7], ACC)


def test_gate_confidence_matters():
    inc = [0.70, 0.70, 0.70, 0.70, 0.70]
    cand = [0.72, 0.71, 0.69, 0.72, 0.71]   # mean +0.01, sd ~0.012
    assert E.paired_gate(cand, inc, ACC, confidence=0.80)["accept"]
    assert not E.paired_gate(cand, inc, ACC, confidence=0.99)["accept"]


# ----------------------------------------------------------------------------- simplest within one SE

def test_pick_best_when_alone_in_band():
    lb = [_c("tfidf_linear", [0.60, 0.61, 0.59, 0.60, 0.60]),
          _c("gbdt", [0.70, 0.71, 0.69, 0.70, 0.70])]
    p = E.pick_final(lb, ACC)
    assert p["pick"] == 1 and p["best"] == 1 and p["within_band"] == [1]


def test_pick_simpler_within_one_se():
    lb = [_c("finetune_text", [0.70, 0.74, 0.66, 0.72, 0.68]),   # mean 0.70, SE ~0.014
          _c("tfidf_linear", [0.69, 0.73, 0.65, 0.71, 0.67]),    # mean 0.69: within one SE
          _c("gbdt", [0.695, 0.735, 0.655, 0.715, 0.675])]       # also within, but rank 1 > 0
    p = E.pick_final(lb, ACC)
    assert p["best_name"] == "finetune_text" and p["pick_name"] == "tfidf_linear"
    assert set(p["within_band"]) == {0, 1, 2} and "simpler" in p["reason"]


def test_pick_order_linear_gbdt_embed_finetune_stack():
    folds = [0.70, 0.72, 0.68, 0.71, 0.69]
    names = ["stack", "finetune_image", "embed_linear", "gbdt", "linear"]
    for keep in range(len(names), 0, -1):
        lb = [_c(f, folds) for f in names[:keep]]
        assert E.pick_final(lb, ACC)["pick_name"] == names[keep - 1]


def test_pick_outside_band_not_chosen():
    lb = [_c("stack", [0.80, 0.81, 0.79, 0.80, 0.80]),
          _c("linear", [0.70, 0.71, 0.69, 0.70, 0.70])]
    assert E.pick_final(lb, ACC)["pick_name"] == "stack"


def test_pick_log_loss_direction():
    lb = [_c("stack", [0.40, 0.42, 0.38, 0.41, 0.39]),            # best (lowest), SE ~0.007
          _c("gbdt", [0.405, 0.425, 0.385, 0.415, 0.395]),       # within one SE above
          _c("linear", [0.60, 0.62, 0.58, 0.61, 0.59])]          # far worse
    p = E.pick_final(lb, LL)
    assert p["best_name"] == "stack" and p["pick_name"] == "gbdt"


def test_pick_pairwise_takes_base_rank_and_unknown_rank():
    folds = [0.70, 0.72, 0.68, 0.71, 0.69]
    lb = [_c("pairwise", folds, name="pw_gbdt", base={"family": "gbdt"}),
          _c("my_generated_family", folds),
          _c("finetune_text", folds)]
    assert E.pick_final(lb, ACC)["pick_name"] == "pw_gbdt"
    assert E.complexity({"family": "my_generated_family"}) == E.UNKNOWN_RANK
    assert E.complexity({"family": "finetune_text"}) < E.UNKNOWN_RANK < E.complexity({"family": "stack"})


def test_pick_skips_all_nan_and_ties_go_to_better_mean():
    lb = [_c("gbdt", [np.nan, np.nan]), _c("linear", [0.70, 0.71, 0.69], name="l1"),
          _c("linear", [0.705, 0.715, 0.695], name="l2")]
    p = E.pick_final(lb, ACC)
    assert p["pick_name"] == "l2" and all(r["idx"] != 0 for r in p["table"])
    with pytest.raises(ValueError):
        E.pick_final([_c("gbdt", [np.nan])], ACC)


# ----------------------------------------------------------------------------- holdout overfit guard

def _h(name, cv, cv_se, ho, ho_se):
    return {"name": name, "cv_mean": cv, "cv_se": cv_se, "holdout": ho, "holdout_se": ho_se}


def test_holdout_within_guard_keeps_pick():
    r = E.holdout_check(_h("stack", 0.80, 0.01, 0.79, 0.01), _h("floor", 0.70, 0.01, 0.70, 0.01), ACC)
    assert not r["overfit"] and not r["fallback"] and r["final"] == "stack"


def test_holdout_overfit_falls_back_to_floor():
    # CV 0.80 but holdout 0.68: drop 0.12 >> 2 SE (0.028); the floor does 0.70 on the holdout
    r = E.holdout_check(_h("stack", 0.80, 0.01, 0.68, 0.01), _h("floor", 0.70, 0.01, 0.70, 0.01), ACC)
    assert r["overfit"] and r["fallback"] and r["final"] == "floor"


def test_holdout_hard_for_everyone_keeps_pick():
    # big drop, but the pick still beats the floor on the holdout: the holdout is just harder
    r = E.holdout_check(_h("stack", 0.80, 0.01, 0.72, 0.01), _h("floor", 0.70, 0.01, 0.65, 0.01), ACC)
    assert r["overfit"] and not r["fallback"] and r["final"] == "stack" and "kept" in r["reason"]


def test_holdout_pick_is_floor():
    f = _h("floor", 0.70, 0.01, 0.50, 0.01)
    r = E.holdout_check(f, f, ACC)
    assert not r["fallback"] and r["final"] == "floor"
    assert E.holdout_check(f, None, ACC)["reason"] == "pick is the floor"


def test_holdout_log_loss_direction():
    # log loss rising from 0.40 to 0.60 is a drop; floor holdout 0.55 is better than 0.60
    r = E.holdout_check(_h("stack", 0.40, 0.01, 0.60, 0.02), _h("floor", 0.55, 0.01, 0.55, 0.02), LL)
    assert r["drop"] == pytest.approx(0.20) and r["fallback"] and r["final"] == "floor"
    ok = E.holdout_check(_h("stack", 0.40, 0.01, 0.38, 0.02), _h("floor", 0.55, 0.01, 0.55, 0.02), LL)
    assert ok["drop"] < 0 and not ok["fallback"]


def test_holdout_two_se_boundary():
    floor = _h("floor", 0.70, 0.01, 0.80, 0.01)
    se = np.sqrt(2) * 0.01
    just_in = E.holdout_check(_h("x", 0.80, 0.01, 0.80 - 1.9 * se, 0.01), floor, ACC)
    just_out = E.holdout_check(_h("x", 0.80, 0.01, 0.80 - 2.1 * se, 0.01), floor, ACC)
    assert not just_in["fallback"] and just_out["fallback"]


# ----------------------------------------------------------------------------- data paths

RNG = np.random.default_rng(3)


def _task(n=600, metric="f1"):
    df = pd.DataFrame({"num": RNG.normal(size=n), "num2": RNG.normal(size=n)})
    y = ((df["num"] + 0.3 * RNG.normal(size=n)) > 0.8).astype(int).to_numpy()   # imbalanced -> threshold matters
    df[TARGET_COL] = y
    spec = TaskSpec(task_dir="synthetic", modality="tabular", target="y", classes=[0, 1], metric=metric,
                    feature_cols=["num", "num2"], text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": n})
    return df, spec, make_folds(y, {}, n_folds=5)


def test_threshold_off_skips_decision_tuning():
    train, spec, plan = _task()
    m = get_metric("f1")
    cfg = {"family": "gbdt", "n_estimators": 50}
    auto = E.cross_validate(cfg, spec, train, None, plan, m)
    off = E.cross_validate({**cfg, "threshold": "off"}, spec, train, None, plan, m)
    assert "decision" in auto and "decision" not in off
    assert auto["fold_scores"] == off["fold_scores"]   # fold scores are untuned either way


def test_menu_admits_threshold_off():
    _, spec, _ = _task()
    hw = {"machine": "test", "cuda": True, "vram_usable_gb": 8.0, "vram_guard_gb": 6.5, "ram_total_gb": 32.0,
          "families": {"gbdt_lightgbm": {"sec_per_unit": 2e-9}}}
    a = M.admit({"family": "gbdt", "threshold": "off"}, spec, hw=hw, switches={"gbdt": True})
    assert a.runner["threshold"] == "off"


def test_holdout_scores_and_final_rows():
    train, spec, plan = _task()
    assert plan.holdout_mask.any()
    r = E.holdout_scores({"family": "gbdt", "n_estimators": 50}, spec, train, plan, get_metric("accuracy"))
    assert 0.5 < r["holdout"] <= 1.0 and 0 < r["holdout_se"] < 0.1
    assert E.final_fit_rows(train, None, plan) is train   # holdout rows are part of the refit
    val = train.iloc[:10]
    assert len(E.final_fit_rows(train, val, plan)) == len(train)   # val not pooled by default
    plan.pool_val = True
    assert len(E.final_fit_rows(train, val, plan)) == len(train) + 10


def test_bootstrap_se_reproducible():
    y = RNG.integers(0, 2, 200)
    p = np.column_stack([1 - (q := RNG.random(200)), q])
    assert E.bootstrap_se(y, p, ACC) == E.bootstrap_se(y, p, ACC)


def test_one_row_class_does_not_crash_a_two_class_family():
    """Audit 2026-11-23: one minority row leaves a training fold with only the majority class. Logistic
    regression (family linear) raised on that fold; fit_fold now predicts the constant class there."""
    n = 30
    df = pd.DataFrame({"num": RNG.normal(size=n), "num2": RNG.normal(size=n)})
    y = np.array([1] + [0] * (n - 1))
    df[TARGET_COL] = y
    spec = TaskSpec(task_dir="synthetic", modality="tabular", target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=["num", "num2"], text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": n})
    plan = make_folds(y, {}, n_folds=5)
    res = E.cross_validate({"family": "linear", "C": 1.0}, spec, df, None, plan, ACC)
    assert len(res["fold_scores"]) == plan.n_folds and np.isfinite(res["fold_scores"]).all()
    assert np.isfinite(res["oof"][~plan.holdout_mask]).all()


def test_constant_model_predicts_its_class():
    m = E.ConstantModel(2, 4)
    p = m.predict_proba(np.zeros((3, 1)))
    assert p.shape == (3, 4) and (p[:, 2] == 1).all() and p.sum() == 3
