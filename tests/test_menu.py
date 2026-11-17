"""Module 2.4 menu and 1.1 benchmark. Acceptance: an invalid config is rejected before any compute; a config
over the device's measured limit is refused and the refusal logged."""
import json
import sys
from pathlib import Path

import pytest

from superagent import menu as M
from superagent.task import TaskSpec

ROOT = Path(__file__).resolve().parents[1]
ON = {f: True for f in ["gbdt", "linear", "tfidf_linear", "pairwise", "stack", "embed_linear", "finetune_text",
                        "embed_image", "finetune_image", "tabpfn"]}
CONFIG_ON = {**ON, **{f: False for f in ["embed_linear", "finetune_text", "embed_image", "finetune_image", "tabpfn"]}}

HW = {"machine": "test", "cuda": True, "vram_usable_gb": 8.0, "vram_guard_gb": 6.5, "ram_total_gb": 32.0,
      "families": {"gbdt_lightgbm": {"sec_per_unit": 2e-9},
                   "image_cnn": {"sec_per_unit": 5e-4, "peak_vram_gb": 0.67,
                                 "ref": {"size": 96, "width": 32, "batch_size": 64}}}}


def _spec(modality="tabular", feats=("num", "cat"), text=(), image_col=None, rows=10_000):
    return TaskSpec(task_dir="synthetic", modality=modality, target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=list(feats), text_cols=list(text), image_col=image_col, id_col=None, has_val=False,
                    n_rows={"train": rows})


def _admit(raw, spec=None, tmp=None, hw=HW, switches=CONFIG_ON):
    return M.admit(raw, spec or _spec(), run_dir=tmp, hw=hw, switches=switches)


@pytest.fixture
def no_compute(monkeypatch):
    """Any fit during admit() is a failure: rejection must happen before compute."""
    from superagent import pipelines as P
    for cls in set(P.FAMILIES.values()):
        if hasattr(cls, "fit"):
            monkeypatch.setattr(cls, "fit", lambda *a, **k: pytest.fail("fit called during admit"), raising=False)


def test_valid_gbdt_maps_to_runner(no_compute):
    a = _admit({"family": "gbdt", "encoding": "onehot", "n_estimators": 400, "class_weight": "balanced",
                "name": "g1", "hypothesis": "one-hot helps"})
    assert a.runner["family"] == "gbdt" and a.runner["encoding"] == "onehot" and a.runner["class_weight"] == "balanced"
    assert a.runner["name"] == "g1" and "backend" not in a.runner
    assert a.estimate["vram_gb"] == 0 and a.estimate["minutes"] > 0


@pytest.mark.parametrize("raw, stage, text", [
    ({"family": "gbdt", "n_estimatorz": 10}, "schema", "n_estimatorz"),                 # misspelled key
    ({"family": "gbdt", "learning_rate": 5}, "schema", "learning_rate"),                # out of range
    ({"family": "gbdt", "device": "gpu"}, "schema", "device=gpu"),                      # lightgbm on gpu
    ({"family": "nope"}, "schema", "family"),                                           # unknown family
    ({"n_estimators": 10}, "schema", "family"),                                          # no family
    ({"family": "tfidf_linear", "word_ngrams": [3, 1]}, "schema", "n-gram"),
    ({"family": "gbdt", "feature_ops": [{"op": "crosss", "cols": ["num", "cat"]}]}, "schema", "feature_ops"),
    ({"family": "pairwise", "a": "t1", "b": "t1", "base": {"family": "tfidf_linear"}}, "schema", "different"),
    ({"family": "finetune_text", "model": "m", "params_m": 100}, "switched_off", "switched off"),
    ({"family": "tfidf_linear"}, "data", "text column"),                                  # tabular task
    ({"family": "image_cnn"}, "data", "image column"),
    ({"family": "gbdt", "drop_cols": ["zzz"]}, "data", "zzz"),
    ({"family": "gbdt", "feature_ops": [{"op": "cross", "cols": ["num", "zzz"]}]}, "data", "zzz"),
    ({"family": "gbdt", "backend": "catboost", "device": "gpu", "colsample_bytree": 0.5}, "schema", "CatBoost"),
    ({"family": "linear", "penalty": "elasticnet"}, "schema", "penalty"),
    ({"family": "pairwise", "a": "num", "b": "cat", "base": {"family": "finetune_text", "model": "m",
                                                           "params_m": 22}}, "switched_off", "finetune_text"),
    ({"family": "stack", "members": ["e1", "e1"]}, "schema", "distinct"),
    ({"family": "pairwise", "a": "t1", "b": "t2", "text_repr": "stats", "base": {"family": "tfidf_linear"}},
     "schema", "text_repr stats"),
    ({"family": "tfidf_linear", "word_ngrams": None, "char_ngrams": None}, "schema", "both are null"),
    ({"family": "pairwise", "mode": "siamese", "a": "num", "b": "cat", "base": {"family": "linear"},
      "feature_ops": [{"op": "cross", "cols": ["num", "cat"]}]}, "data", "tabular family"),
])
def test_invalid_rejected_before_compute(raw, stage, text, tmp_path, no_compute):
    with pytest.raises(M.MenuRejected) as ei:
        _admit(raw, tmp=tmp_path)
    assert ei.value.stage == stage and text in str(ei.value)
    log = [json.loads(l) for l in (tmp_path / "menu_refusals.jsonl").read_text(encoding="utf-8").splitlines()]
    assert log[-1]["decision"] == "rejected" and log[-1]["stage"] == stage and log[-1]["config"] == raw


def test_pairwise_difference_maps_to_pair_tfidf(no_compute):
    s = _spec("text", ["t1", "t2"], text=["t1", "t2"])
    a = _admit({"family": "pairwise", "mode": "difference", "a": "t1", "b": "t2",
                "base": {"family": "tfidf_linear", "C": 2.0, "char_ngrams": None}}, s)
    assert a.runner == {"family": "pair_tfidf", "a": "t1", "b": "t2", "C": 2.0, "word_ngrams": [1, 2],
                        "char_ngrams": None, "max_features": 200_000, "seed": 42}
    a = _admit({"family": "pairwise", "mode": "siamese", "a": "t1", "b": "t2", "base": {"family": "tfidf_linear"}}, s)
    assert a.runner["family"] == "pairwise" and a.runner["mode"] == "siamese"
    assert a.runner["base"]["family"] == "tfidf_linear"
    # class_weight on a difference config leaves the floor runner for the generic one
    a = _admit({"family": "pairwise", "a": "t1", "b": "t2", "class_weight": "balanced",
                "base": {"family": "tfidf_linear"}}, s)
    assert a.runner["family"] == "pairwise" and a.runner["class_weight"] == "balanced"
    with pytest.raises(M.MenuRejected, match="text columns"):
        _admit({"family": "pairwise", "a": "num", "b": "t2", "base": {"family": "tfidf_linear"}},
               _spec("mixed", ["num", "t2"], text=["t2"]))


def test_over_limit_refused_and_logged(tmp_path, no_compute):
    s = _spec("image", ["img"], image_col="img")
    ok = _admit({"family": "image_cnn"}, s, tmp_path)                       # reference config: fits
    assert ok.estimate["vram_gb"] < HW["vram_guard_gb"]
    big = {"family": "image_cnn", "batch_size": 512, "size": 256}          # ~ 57x the reference activations
    with pytest.raises(M.HardwareRefused) as ei:
        _admit(big, s, tmp_path)
    assert "VRAM" in ei.value.reason
    rec = json.loads((tmp_path / "menu_refusals.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["decision"] == "refused" and rec["stage"] == "hardware" and rec["config"] == big
    assert rec["estimate"]["vram_gb"] > rec["limit"]["vram_gb"] == HW["vram_guard_gb"]
    # the same config passes on a machine with more measured memory: the limit comes from hardware.json
    _admit(big, s, hw={**HW, "vram_guard_gb": 200.0})


def test_gpu_family_refused_without_cuda(no_compute):
    s = _spec("image", ["img"], image_col="img")
    with pytest.raises(M.HardwareRefused, match="GPU"):
        _admit({"family": "image_cnn"}, s, hw={**HW, "cuda": False})


def test_pretrained_guard_estimate_when_switched_on():
    """Pretrained families stay unbuilt, but their schema and VRAM estimate work (a 7B full fine-tune is huge)."""
    s = _spec("text", ["t"], text=["t"])
    cfg = M.parse({"family": "finetune_text", "model": "m", "params_m": 7000, "batch_size": 8})
    assert M.estimate(cfg, s, HW)["vram_gb"] > 100
    small = M.parse({"family": "finetune_text", "model": "m", "params_m": 22, "batch_size": 16, "max_len": 128})
    assert M.estimate(small, s, HW)["vram_gb"] < 2
    with pytest.raises(M.MenuRejected, match="not built"):
        _admit({"family": "finetune_text", "model": "m", "params_m": 22}, s, switches=ON)


def test_ram_guard(no_compute):
    with pytest.raises(M.HardwareRefused, match="RAM"):
        _admit({"family": "gbdt", "encoding": "onehot"}, _spec(feats=[f"c{i}" for i in range(500)], rows=10_000_000))


def test_floor_configs_pass_the_menu(no_compute):
    """Every config route_floor emits (except the internal pair_tfidf) is a valid menu config."""
    from superagent.evaluate import route_floor
    for s in (_spec(), _spec("text", ["t"], text=["t"]), _spec("mixed", ["t", "n"], text=["t"]),
              _spec("image", ["i"], image_col="i")):
        cfg = route_floor(s, {})
        assert _admit(cfg, s).runner["family"] == cfg["family"]


def test_describe_and_switches():
    schema = json.dumps(M.describe())
    for f in M.MENU_FAMILIES:
        assert f'"{f}"' in schema
    sw = M.load_switches()
    assert sw["gbdt"] is True and sw["finetune_text"] is False


def test_benchmark_quick(tmp_path):
    out = tmp_path / "hardware.json"
    sys.path.insert(0, str(ROOT / "bench"))
    import day1_benchmark
    assert day1_benchmark.main(["--machine", "pytest", "--out", str(out), "--quick"]) == 0
    hw = json.loads(out.read_text(encoding="utf-8"))
    assert hw["machine"] == "pytest" and hw["cpu_threads"] >= 1 and hw["ram_total_gb"] > 0
    assert hw["families"]["gbdt_lightgbm"]["sec_per_unit"] > 0
    if hw["cuda"]:
        assert 0 < hw["vram_usable_gb"] <= hw["vram_total_gb"]
        assert hw["vram_guard_gb"] == pytest.approx(max(0, hw["vram_usable_gb"] - 1.5), abs=0.02)
    assert not (tmp_path / "hardware_pytest.json").exists()   # --quick never writes the committed copy


def test_s8_runners_admitted(no_compute):
    """S8: linear, XGBoost/CatBoost backends and every pairwise mode map onto runners the build accepts."""
    a = _admit({"family": "linear", "penalty": "l1", "scaling": "quantile", "class_weight": "balanced"})
    assert a.runner == {"family": "linear", "C": 1.0, "penalty": "l1", "scaling": "quantile", "encoding": "onehot",
                        "seed": 42, "class_weight": "balanced"}
    hw = {**HW, "families": {**HW["families"], "linear": {"sec_per_unit": 1e-8}}}
    assert _admit({"family": "linear"}, hw=hw).estimate["minutes"] is not None
    for backend in ("xgboost", "catboost"):
        for device in ("cpu", "gpu"):
            a = _admit({"family": "gbdt", "backend": backend, "device": device})
            assert a.runner["backend"] == backend and a.runner["device"] == device
            assert (a.estimate["vram_gb"] > 0) == (device == "gpu")
    for mode in ("difference", "siamese", "cross"):
        for base in ({"family": "linear"}, {"family": "gbdt", "backend": "catboost"}):
            a = _admit({"family": "pairwise", "mode": mode, "a": "num", "b": "cat", "base": base})
            assert a.runner["family"] == "pairwise" and a.runner["base"]["family"] == base["family"]


def test_pairwise_data_refusals(tmp_path, no_compute):
    mixed = _spec("mixed", ["t1", "t2", "n1", "n2"], text=["t1", "t2"])
    with pytest.raises(M.MenuRejected, match="tabular columns"):
        _admit({"family": "pairwise", "a": "t1", "b": "t2", "base": {"family": "linear"}}, mixed, tmp_path)
    three = TaskSpec(task_dir="synthetic", modality="tabular", target="y", classes=[0, 1, 2], metric="accuracy",
                     feature_cols=["n1", "n2"], text_cols=[], image_col=None, id_col=None, has_val=False,
                     n_rows={"train": 100})
    with pytest.raises(M.MenuRejected, match="binary"):
        _admit({"family": "pairwise", "a": "n1", "b": "n2", "base": {"family": "linear"}}, three, tmp_path)
    assert _admit({"family": "pairwise", "mode": "siamese", "a": "n1", "b": "n2", "base": {"family": "linear"}},
                  three).runner["mode"] == "siamese"
