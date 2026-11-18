"""P4: frozen pretrained encoders (encoders.py), the embed_linear / embed_image runners, pairwise over a frozen
text encoder, the menu's encoder checks, packaging of encoder weights, and the DINOv2-S image floor end to end.
Tests that need cached weights skip on a machine without them."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from superagent import encoders as E
from superagent import menu as M
from superagent.task import TaskSpec

TXT, IMG = "BAAI/bge-small-en-v1.5", "facebook/dinov2-small"
need_txt = pytest.mark.skipif(not E.available(TXT), reason=f"{TXT} weights not cached")
need_img = pytest.mark.skipif(not E.available(IMG), reason=f"{IMG} weights not cached")
ON = {f: True for f in ["gbdt", "linear", "tfidf_linear", "pairwise", "stack", "embed_linear", "embed_image"]}
HW = {"machine": "test", "cuda": True, "vram_guard_gb": 6.5, "ram_total_gb": 32.0,
      "families": {"embed_text": {"sec_per_unit": 2.6e-5, "load_s": 6.0},
                   "embed_image": {"sec_per_unit": 4.2e-4, "load_s": 0.5}}}


def _spec(modality="text", feats=("t",), text=("t",), image_col=None, n_classes=2, rows=400):
    return TaskSpec(task_dir="x", target="y", classes=list(range(n_classes)), modality=modality, metric="accuracy",
                    feature_cols=list(feats), text_cols=list(text), image_col=image_col, id_col=None, has_val=False,
                    n_rows={"train": rows, "val": 0, "test": rows // 4})


@pytest.fixture(autouse=True)
def _no_cache():
    E.enable_cache(None)
    yield
    E.enable_cache(None)
    E.set_local_dir(None)


# ----------------------------------------------------------------------------- encoders.py

def test_registry_kinds_and_unknown_model():
    assert {i["kind"] for i in E.REGISTRY.values()} == {"text", "image"}
    with pytest.raises(E.EncoderUnavailable, match="unknown encoder"):
        E.local_path("someone/not-registered")
    assert not E.available("someone/not-registered")


@need_txt
def test_text_embeddings_normalised_deterministic_and_cached(tmp_path, monkeypatch):
    texts = ["markets fell sharply today", "a cat sat on the mat", "", "markets fell sharply today"]
    v1 = E.embed_texts(TXT, texts)
    assert v1.shape == (4, 384) and v1.dtype == np.float32
    assert np.allclose(np.linalg.norm(v1, axis=1), 1, atol=1e-3)
    assert np.array_equal(v1[0], v1[3]) and not np.allclose(v1[0], v1[1])
    assert np.array_equal(E.embed_texts(TXT, texts), v1)              # no cache: same batches, same bits
    E.enable_cache(tmp_path / "c")
    a = E.embed_texts(TXT, texts[:2])
    b = E.embed_texts(TXT, texts)                                       # rows 0, 1, 3 from memory; row 2 computed
    assert len(list((tmp_path / "c").rglob("*.npz"))) == 2
    assert np.array_equal(a, b[:2]) and np.array_equal(b[0], b[3])
    E.enable_cache(tmp_path / "c")                                      # a new worker: shards only, no compute
    monkeypatch.setattr(E, "_load", lambda *a, **k: pytest.fail("cached rows were recomputed"))
    assert np.array_equal(E.embed_texts(TXT, texts), b)


def _images(root, n_per_class=6, size=48, seed=0):
    """Two classes that a frozen encoder separates easily: reddish vs bluish noise."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    out = []
    for cls, ch in (("red", 0), ("blue", 2)):
        d = root / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            a = rng.integers(0, 90, (size, size, 3), dtype=np.uint8)
            a[..., ch] = rng.integers(160, 255, (size, size), dtype=np.uint8)
            p = d / f"{cls}{i}.png"
            Image.fromarray(a).save(p)
            out.append((str(p), cls))
    return out


@need_img
def test_image_embeddings_and_unreadable_file(tmp_path):
    rows = _images(tmp_path)
    paths = [p for p, _ in rows] + [str(tmp_path / "missing.png")]
    v = E.embed_images(IMG, paths, size=112)
    assert v.shape == (len(paths), 768) and np.isfinite(v).all()
    assert np.array_equal(E.embed_images(IMG, paths, size=112), v)


# ----------------------------------------------------------------------------- runners

@need_txt
def test_embed_linear_runner_and_pairwise_difference_is_antisymmetric():
    from superagent.pipelines import build
    rng = np.random.default_rng(0)
    good = ["great win for the team", "record profits announced", "scientists cure disease", "happy crowds cheer"]
    bad = ["terrible crash kills many", "company goes bankrupt", "storm destroys town", "riots break out"]
    a = [good[i % 4] if i % 2 else bad[i % 4] for i in range(40)]
    b = [bad[(i + 1) % 4] if i % 2 else good[(i + 1) % 4] for i in range(40)]
    y = np.array([i % 2 for i in range(40)])
    X = pd.DataFrame({"a": a, "b": b})
    s = _spec(feats=("a", "b"), text=("a", "b"))
    m = build({"family": "embed_linear", "model": TXT, "C": 1.0}, s).fit(X, y)
    assert (m.predict_proba(X).argmax(1) == y).mean() > 0.9
    assert E.used_in({"model": m}) == {TXT}
    pw = build({"family": "pairwise", "mode": "difference", "a": "a", "b": "b",
                "base": {"family": "embed_linear", "model": TXT, "C": 1.0}}, s).fit(X, y)
    p = pw.predict_proba(X)[:, 1]
    p_swap = pw.predict_proba(X.rename(columns={"a": "b", "b": "a"}))[:, 1]
    assert np.allclose(p, 1 - p_swap, atol=1e-6) and ((p > 0.5) == y).mean() > 0.9
    assert E.used_in(pw) == {TXT}
    for mode in ("siamese", "cross"):
        q = build({"family": "pairwise", "mode": mode, "a": "a", "b": "b",
                   "base": {"family": "embed_linear", "model": TXT}}, s).fit(X, y).predict_proba(X)
        assert q.shape == (40, 2)


def test_runner_refuses_wrong_kind():
    from superagent.pipelines import build
    with pytest.raises(ValueError, match="needs a text encoder"):
        build({"family": "embed_linear", "model": IMG}, _spec())
    with pytest.raises(ValueError, match="needs an image encoder"):
        build({"family": "embed_image", "model": TXT}, _spec("image", ("i",), (), image_col="i"))


# ----------------------------------------------------------------------------- menu

def test_menu_admits_built_encoders_and_refuses_the_rest(tmp_path):
    s = _spec()
    if E.available(TXT):
        a = M.admit({"family": "embed_linear", "model": TXT, "max_len": 128}, s, hw=HW, switches=ON)
        assert a.runner == {"family": "embed_linear", "model": TXT, "max_len": 128, "batch_size": 64, "C": 1.0,
                            "seed": 42}
        assert a.estimate["minutes"] is not None and 0 < a.estimate["vram_gb"] < 2
        pa = M.admit({"family": "pairwise", "a": "a", "b": "b", "base": {"family": "embed_linear", "model": TXT}},
                     _spec(feats=("a", "b"), text=("a", "b")), hw=HW, switches=ON)
        assert pa.runner["base"]["family"] == "embed_linear"
    for raw, why in [({"family": "embed_linear", "model": "x/unknown"}, "not a registered text encoder"),
                     ({"family": "embed_linear", "model": IMG}, "not a registered text encoder"),
                     ({"family": "embed_image", "model": IMG}, "image column")]:
        with pytest.raises(M.MenuRejected, match=why):
            M.admit(raw, s, run_dir=tmp_path, hw=HW, switches=ON)
    with pytest.raises(M.MenuRejected, match="switched off"):
        M.admit({"family": "embed_linear", "model": TXT}, s, hw=HW, switches={**ON, "embed_linear": False})
    with pytest.raises(M.MenuRejected, match="not a registered text encoder"):
        M.admit({"family": "finetune_text", "model": IMG}, s, hw=HW, switches={**ON, "finetune_text": True})
    assert len((tmp_path / "menu_refusals.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_config_yaml_switches_on_embed_families():
    sw = M.load_switches()
    assert sw["embed_linear"] and sw["embed_image"] and sw["finetune_text"] and sw["finetune_image"]
    assert not sw["tabpfn"]


# ----------------------------------------------------------------------------- end to end

@need_img
def test_image_floor_is_dinov2_and_ships_its_weights(tmp_path, capsys):
    """Image task -> floor embed_image (DINOv2-S) -> packaged solution carries the encoder and predicts offline
    in a fresh process, byte-identical (package.py's check); verify ok."""
    from superagent.cli import main
    task = tmp_path / "task"
    _images(task / "train", n_per_class=20)
    from PIL import Image
    (task / "test").mkdir()
    for i, (p, _) in enumerate(_images(tmp_path / "t", n_per_class=4, seed=1)):
        Image.open(p).save(task / "test" / f"{i:03d}.png")
    (task / "README.md").write_text("Classify the images. The target is `label`. Report accuracy.", encoding="utf-8")
    run = tmp_path / "run"
    assert main(["run", str(task), "--out", str(run), "--strategy", "floor", "--budget-min", "10"]) == 0
    floor = json.loads((run / "exps" / "floor" / "result.json").read_text(encoding="utf-8"))
    assert floor["config"]["family"] == "embed_image" and floor["config"]["model"] == IMG
    assert floor["cv"]["mean"] > 0.9
    assert list((run / "cache" / "embeddings").rglob("*.npz"))                # the worker cached its rows
    enc = run / "final" / "solution" / "model" / "encoders" / E.safe_id(IMG)
    assert (enc / "config.json").exists() and (enc / "model.safetensors").exists()
    hashes = json.loads((run / "final" / "hashes.json").read_text(encoding="utf-8"))
    assert any("encoders" in k for k in json.dumps(hashes).split('"'))
    assert main(["verify", str(run)]) == 0
