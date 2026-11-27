"""P4 rest: fine-tuned pretrained encoders (pipelines/finetune.py) and their menu entries. Fits run on the CPU
with a few rows (a check of the contract, not of accuracy). Tests that need cached weights skip without them."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from superagent import encoders as E
from superagent import menu as M
from superagent.pipelines import build
from superagent.task import TaskSpec

TXT, IMG = "BAAI/bge-small-en-v1.5", "facebook/dinov2-small"
need_txt = pytest.mark.skipif(not E.available(TXT), reason=f"{TXT} weights not cached")
need_img = pytest.mark.skipif(not E.available(IMG), reason=f"{IMG} weights not cached")
ON = {f: True for f in ["gbdt", "linear", "tfidf_linear", "pairwise", "stack", "embed_linear", "embed_image",
                        "finetune_text", "finetune_image"]}
HW = {"machine": "test", "cuda": True, "vram_guard_gb": 13.0, "ram_total_gb": 32.0,
      "families": {"embed_text": {"sec_per_unit": 2.6e-5, "load_s": 6.0},
                   "embed_image": {"sec_per_unit": 4.2e-4, "load_s": 0.5},
                   "finetune_text": {"sec_per_unit": 1.5e-4, "load_s": 0.5},
                   "finetune_image": {"sec_per_unit": 4.8e-4, "load_s": 0.4}}}
WORDS = {0: "markets fell stocks slump losses bank", 1: "cat dog kitten puppy garden sunny"}


def _spec(feats=("t",), text=("t",), image_col=None, n_classes=2, rows=400):
    return TaskSpec(task_dir="x", target="y", classes=list(range(n_classes)), modality="image" if image_col else "text",
                    metric="accuracy", feature_cols=list(feats), text_cols=list(text), image_col=image_col,
                    id_col=None, has_val=False, n_rows={"train": rows, "val": 0, "test": rows // 4})


def _texts(n, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    return [" ".join(rng.choice(WORDS[int(c)].split(), 6)) for c in y], y


@pytest.fixture(autouse=True)
def _no_cache():
    E.enable_cache(None)
    yield
    E.enable_cache(None)
    E.set_local_dir(None)


def _small_text(**kw):
    return {"family": "finetune_text", "model": TXT, "max_len": 32, "batch_size": 8, "epochs": 1, "lr": 5e-5,
            "device": "cpu", **kw}


# ----------------------------------------------------------------------------- runners

@need_txt
def test_finetune_text_fits_pickles_and_predicts_from_the_stored_weights():
    t, y = _texts(24)
    X = pd.DataFrame({"t": t})
    m = build(_small_text(), _spec()).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (24, 2) and np.allclose(p.sum(1), 1)
    assert all(v.dtype in (np.float16, np.int64) for v in m.state.values())   # rounded weights in the pickle
    m2 = pickle.loads(pickle.dumps(m))
    assert m2._net is None and m2._tok is None
    assert np.allclose(m2.predict_proba(X), p, atol=1e-6)                    # same weights after a reload
    assert m.steps_ == 3 and m.epochs_run_ == 1                              # 24 rows / 8; no inner split (< 100)


@need_txt
def test_finetune_text_difference_mode_is_antisymmetric():
    a, _ = _texts(20, seed=1)
    b, _ = _texts(20, seed=2)
    y = np.random.default_rng(0).integers(0, 2, 20)
    s = _spec(feats=("a", "b"), text=("a", "b"))
    m = build(_small_text(pair=["a", "b"], pair_mode="difference"), s).fit(pd.DataFrame({"a": a, "b": b}), y)
    p_ab = m.predict_proba(pd.DataFrame({"a": a, "b": b}))[:, 1]
    p_ba = m.predict_proba(pd.DataFrame({"a": b, "b": a}))[:, 1]
    assert np.allclose(p_ab + p_ba, 1, atol=1e-5)
    with pytest.raises(ValueError, match="binary"):
        build(_small_text(pair=["a", "b"], pair_mode="difference"), _spec(("a", "b"), ("a", "b"), n_classes=3))


@need_txt
def test_finetune_text_cross_mode_is_antisymmetric_on_a_binary_pair():
    """s78e: a cross-encoder over a binary pair scores g(a, b) - g(b, a), so swapping the sides flips p."""
    a, _ = _texts(20, seed=1)
    b, _ = _texts(20, seed=2)
    y = np.random.default_rng(0).integers(0, 2, 20)
    s = _spec(feats=("a", "b"), text=("a", "b"))
    m = build(_small_text(pair=["a", "b"], pair_mode="cross"), s).fit(pd.DataFrame({"a": a, "b": b}), y)
    assert m._sym_cross() and m.state["head.weight"].shape[0] == 1 and "head.bias" not in m.state
    p_ab = m.predict_proba(pd.DataFrame({"a": a, "b": b}))[:, 1]
    p_ba = m.predict_proba(pd.DataFrame({"a": b, "b": a}))[:, 1]
    assert np.allclose(p_ab + p_ba, 1, atol=1e-5)
    m3 = build(_small_text(pair=["a", "b"], pair_mode="cross"), _spec(("a", "b"), ("a", "b"), n_classes=3))
    assert not m3._sym_cross()                                          # multiclass cross: plain text-pair head


@need_txt
def test_early_stopping_on_an_inner_split_keeps_the_best_epoch():
    t, y = _texts(120)
    m = build(_small_text(epochs=3, batch_size=16), _spec()).fit(pd.DataFrame({"t": t}), y)
    assert 1 <= m.epochs_run_ <= 3 and len(m.history_) == m.epochs_run_
    assert all("inner_loss" in h for h in m.history_)
    assert m.best_epoch_ == int(np.argmin([h["inner_loss"] for h in m.history_])) + 1


@need_txt
def test_gradient_accumulation_steps_on_a_short_epoch():
    """10 rows, batch 16, accumulation 4: one batch per epoch, and its gradient is still applied."""
    t, y = _texts(10)
    m = build(_small_text(batch_size=16, grad_accum=4), _spec()).fit(pd.DataFrame({"t": t}), y)
    assert m.steps_ == 1


@need_img
def test_finetune_image_fits_and_reloads(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(0)
    paths, y = [], []
    for i in range(16):
        c = i % 2
        arr = np.zeros((40, 40, 3), np.uint8)
        arr[..., c] = 200
        arr = np.clip(arr + rng.integers(0, 40, arr.shape), 0, 255).astype(np.uint8)
        p = tmp_path / f"{i}.png"
        Image.fromarray(arr).save(p)
        paths.append(str(p))
        y.append(c)
    s = _spec(feats=("img",), text=(), image_col="img")
    X, y = pd.DataFrame({"img": paths}), np.array(y)
    cfg = {"family": "finetune_image", "model": IMG, "size": 56, "batch_size": 8, "epochs": 2, "augment": "strong",
           "device": "cpu"}
    m = build(cfg, s).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (16, 2) and np.allclose(p.sum(1), 1)
    assert np.allclose(pickle.loads(pickle.dumps(m)).predict_proba(X), p, atol=1e-6)
    with pytest.raises(ValueError, match="divisible by 14"):
        build({**cfg, "size": 64}, s)


# ----------------------------------------------------------------------------- menu

@need_txt
def test_menu_admits_finetune_text_and_pairwise_cross_and_difference(tmp_path):
    s = _spec(feats=("a", "b"), text=("a", "b"), rows=8000)
    a = M.admit({"family": "finetune_text", "model": TXT, "max_len": 64, "class_weight": "balanced"}, s, hw=HW,
                switches=ON)
    assert a.runner["family"] == "finetune_text" and a.runner["class_weight"] == "balanced"
    assert a.runner["max_steps"] == 3000 and a.estimate["minutes"] > 0
    more = M.admit({"family": "finetune_text", "model": TXT, "max_len": 64, "epochs": 6}, s, hw=HW, switches=ON)
    assert more.estimate["minutes"] > a.estimate["minutes"]
    for mode in ("cross", "difference"):
        r = M.admit({"family": "pairwise", "mode": mode, "a": "a", "b": "b",
                     "base": {"family": "finetune_text", "model": TXT}}, s, hw=HW, switches=ON).runner
        assert r["family"] == "finetune_text" and r["pair"] == ["a", "b"] and r["pair_mode"] == mode
    with pytest.raises(M.MenuRejected, match="siamese"):
        M.admit({"family": "pairwise", "mode": "siamese", "a": "a", "b": "b",
                 "base": {"family": "finetune_text", "model": TXT}}, s, hw=HW, switches=ON)
    with pytest.raises(M.MenuRejected, match="switched off"):
        M.admit({"family": "finetune_text", "model": TXT}, s, hw=HW, switches={**ON, "finetune_text": False})
    # over the guard: the batch is halved (grad_accum doubled) until it fits (S76 auto-fit) ...
    big = {"family": "finetune_text", "model": TXT, "batch_size": 512, "max_len": 512}
    fit = M.admit(big, s, run_dir=tmp_path, hw=HW, switches=ON)
    assert fit.runner["batch_size"] * fit.runner["grad_accum"] == 512 and fit.runner["batch_size"] < 512
    assert "batch_fit" in fit.estimate and fit.estimate["vram_gb"] <= HW["vram_guard_gb"]
    # ... and refused when even the smallest batch does not fit
    with pytest.raises(M.HardwareRefused, match="VRAM"):
        M.admit(big, s, run_dir=tmp_path, hw={**HW, "vram_guard_gb": 0.5}, switches=ON)


@need_img
def test_menu_admits_finetune_image():
    s = _spec(feats=("img",), text=(), image_col="img", rows=1000)
    a = M.admit({"family": "finetune_image", "model": IMG, "augment": "light"}, s, hw=HW, switches=ON)
    assert a.runner["augment"] == "light" and a.runner["epochs"] == 10 and a.estimate["minutes"] > 0
    with pytest.raises(M.MenuRejected, match="not a registered image encoder"):
        M.admit({"family": "finetune_image", "model": TXT}, s, hw=HW, switches=ON)
