"""s81: antisymmetry without swapped rows is decided by a swap test, not by label balance alone (review 2026-11-29)."""
import numpy as np
import pandas as pd

from superagent.structure import flip_test

RNG = np.random.default_rng(11)
GOOD, BAD, FILL = ["great", "amazing", "best", "win"], ["awful", "worst", "fail", "sad"], ["the", "a", "news", "day"]


def _side(n, good):
    return [" ".join(RNG.choice(GOOD if g else BAD, 2).tolist() + RNG.choice(FILL, 3).tolist()) for g in good]


def test_antisymmetric_pair_is_detected():
    """y = 1 when side a reads better than side b: swapping the sides flips the label."""
    n = 2000
    ga, gb = RNG.random(n) < 0.5, RNG.random(n) < 0.5
    keep = ga != gb
    a, b = pd.Series(_side(n, ga))[keep], pd.Series(_side(n, gb))[keep]
    y = ga[keep].astype(int)
    r = flip_test(a.reset_index(drop=True), b.reset_index(drop=True), y)
    assert r["verdict"] == "antisymmetric" and r["swapped_acc_vs_flipped_label"] > 0.8


def test_symmetric_pair_is_not_called_antisymmetric():
    """y = 1 when both sides read well (a symmetric label): swapping the sides keeps the label."""
    n = 3000
    ga, gb = RNG.random(n) < 0.7, RNG.random(n) < 0.7
    r = flip_test(pd.Series(_side(n, ga)), pd.Series(_side(n, gb)), (ga & gb).astype(int))
    assert r["verdict"] == "symmetric"
    # a label no linear order-aware model can learn (same tone) is no evidence either way
    same = RNG.random(n) < 0.5
    hb = np.where(same, ga, ~ga)
    assert flip_test(pd.Series(_side(n, ga)), pd.Series(_side(n, hb)), same.astype(int))["verdict"] == "inconclusive"


def test_no_signal_is_inconclusive():
    n = 1000
    a, b = pd.Series(_side(n, RNG.random(n) < 0.5)), pd.Series(_side(n, RNG.random(n) < 0.5))
    r = flip_test(a, b, (RNG.random(n) < 0.5).astype(int))
    assert r["verdict"] == "inconclusive"
