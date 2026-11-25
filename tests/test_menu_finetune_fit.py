"""Fine-tune estimator calibration (s75 gpu2 probe) and the batch auto-fit in menu.admit.

Measured on gpu2 (RTX 3060, guard 9.48 GB), pair-diff finetune_text, batch 16, max_len 64, bf16, 3 epochs:
e5-large-v2 peak 9.81 GB / 35.85 min, bge-small-en-v1.5 peak 1.21 GB / 9.46 min. The estimator must not be below
the measured peaks (the guard only protects if it errs high), and the auto-fit must make the large fine-tune fit
the guard at a smaller batch with the same effective batch.
"""
import pytest

from superagent import menu as M
from superagent.encoders import available
from superagent.task import TaskSpec

LARGE, SMALL = "intfloat/e5-large-v2", "BAAI/bge-small-en-v1.5"
GPU2 = {"machine": "gpu2-like", "cuda": True, "vram_guard_gb": 9.48, "ram_total_gb": 15.92,
        "families": {"finetune_text": {"sec_per_unit": 0.00010643733723962139,
                                       "sec_per_unit_16": 8.829261067710308e-05, "load_s": 0.44,
                                       "ref": {"model": SMALL, "tokens": 128}},
                     "embed_text": {"sec_per_unit": 3.335918856533891e-05, "load_s": 14.43,
                                    "ref": {"model": SMALL, "tokens": 128}}}}
SPEC = TaskSpec(task_dir="synthetic", modality="text", target="y", classes=[0, 1], metric="accuracy",
                feature_cols=["t1", "t2"], text_cols=["t1", "t2"], image_col=None, id_col=None, has_val=False,
                n_rows={"train": 9000})


def _pair(model, batch=16, accum=1, max_len=64):
    return M.parse({"family": "pairwise", "mode": "difference", "a": "t1", "b": "t2",
                    "base": {"family": "finetune_text", "model": model, "batch_size": batch, "grad_accum": accum,
                             "max_len": max_len}})


def test_vram_estimate_not_below_measured_peaks():
    large = M.estimate(_pair(LARGE), SPEC, GPU2)["vram_gb"]
    small = M.estimate(_pair(SMALL), SPEC, GPU2)["vram_gb"]
    assert 9.81 <= large <= 9.81 * 1.15, large       # calibrated point, at most 15% over
    assert small >= 1.21, small


def test_time_estimate_conservative_but_size_aware():
    large = M.estimate(_pair(LARGE), SPEC, GPU2)["minutes"]
    small = M.estimate(_pair(SMALL), SPEC, GPU2)["minutes"]
    measured, flat = 35.85 / 9.46, 335 / 33          # measured ratio; the old size-independent ratio
    assert measured <= large / small < flat * 0.6, (large, small)
    assert M._size_rate_factor(33, GPU2["families"]["finetune_text"]) == 1.0
    assert M._size_rate_factor(335, {"ref": {"model": "not-registered"}}) == 1.0


def test_fit_halves_batch_and_keeps_effective_batch():
    cfg, note = M._fit_batch(_pair(LARGE), SPEC, GPU2, None)
    assert (cfg.base.batch_size, cfg.base.grad_accum) == (8, 2)
    assert "16x1 -> 8x2" in note
    assert M.estimate(cfg, SPEC, GPU2)["vram_gb"] <= GPU2["vram_guard_gb"]


@pytest.mark.parametrize("hw", [{**GPU2, "vram_guard_gb": 200.0}, {**GPU2, "cuda": False}])
def test_fit_leaves_fitting_or_cpu_configs_alone(hw):
    cfg, note = M._fit_batch(_pair(LARGE), SPEC, hw, None)
    assert note is None and (cfg.base.batch_size, cfg.base.grad_accum) == (16, 1)


def test_fit_stops_at_min_batch_and_guard_still_refuses():
    hw = {**GPU2, "vram_guard_gb": 1.0}
    cfg, note = M._fit_batch(_pair(LARGE), SPEC, hw, None)
    assert cfg.base.batch_size == M.FIT_MIN_BATCH and cfg.base.grad_accum == 8
    est = M.estimate(cfg, SPEC, hw)
    with pytest.raises(M.HardwareRefused, match="VRAM"):
        M._guard(cfg, est, hw)


def test_fit_ignores_non_finetune():
    cfg = M.parse({"family": "pairwise", "mode": "difference", "a": "t1", "b": "t2",
                   "base": {"family": "embed_linear", "model": SMALL}})
    assert M._fit_batch(cfg, SPEC, {**GPU2, "vram_guard_gb": 0.1}, None) == (cfg, None)


@pytest.mark.skipif(not available(SMALL), reason="bge-small weights not cached")
def test_admit_applies_fit_to_runner_and_logs_it():
    hw = {**GPU2, "vram_guard_gb": 1.6}             # bge-small 16x1 is over, a smaller batch fits
    a = M.admit({"family": "pairwise", "mode": "difference", "a": "t1", "b": "t2",
                 "base": {"family": "finetune_text", "model": SMALL, "max_len": 64}},
                SPEC, hw=hw, switches={"pairwise": True, "finetune_text": True})
    base = a.runner.get("base", a.runner)
    assert base["batch_size"] < 16 and base["batch_size"] * base["grad_accum"] == 16
    assert "batch 16x1" in a.estimate["batch_fit"]
    assert a.estimate["vram_gb"] <= hw["vram_guard_gb"]
