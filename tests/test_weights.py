"""s78j: the run's `weights` stage (superagent/weights.py). No network: children and HTTP are faked."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import superagent.encoders as E
import superagent.weights as W
from superagent.evaluate import IMAGE_FLOOR_ENCODER
from superagent.ladder import HEAVY_PAIR_ENCODER, IMAGE_RUNG_ENCODERS, TEXT_RUNG_ENCODER


def _spec(image=None, text=()):
    return SimpleNamespace(image_col=image, text_cols=list(text))


def test_needed_follows_the_route_only():
    img = W.needed(_spec(image="img"), {"embed_image": True})
    assert img[0] == IMAGE_FLOOR_ENCODER and set(IMAGE_RUNG_ENCODERS) <= set(img) and len(img) == len(set(img))
    assert W.needed(_spec(image="img"), {"embed_image": False}) == []
    assert W.needed(_spec(text=["a", "b"]), {"embed_image": True}) == [TEXT_RUNG_ENCODER, HEAVY_PAIR_ENCODER]
    assert W.needed(_spec(text=["a"]), {"embed_image": True}) == [TEXT_RUNG_ENCODER]   # no pair possible
    assert W.needed(_spec(), {"embed_image": True}) == []


def test_auto_fetch_off_reports_missing_without_fetching(monkeypatch):
    monkeypatch.setattr(E, "available", lambda m: m == IMAGE_FLOOR_ENCODER)
    monkeypatch.setattr(W, "_child", lambda *a: pytest.fail("no fetch when auto_fetch is off"))
    logs = []
    rec = W.ensure([IMAGE_FLOOR_ENCODER, "facebook/dinov2-base"], {"weights": {"auto_fetch": False}}, 240, logs.append)
    assert rec["missing_before"] == ["facebook/dinov2-base"] and rec["fetched"] == {}
    assert "auto-fetch off" in logs[0]
    monkeypatch.setenv("SA_WEIGHTS_FETCH", "0")
    assert W._settings({})["auto_fetch"] is False


def test_hub_failure_falls_back_to_modelscope_and_cap_holds(monkeypatch):
    have = {IMAGE_FLOOR_ENCODER}
    monkeypatch.setattr(E, "available", lambda m: m in have)
    calls = []

    def child(model, source, timeout_s):
        calls.append((model, source))
        if source == "ms":
            have.add(model)
            return {"ok": True}
        return {"ok": False, "error": "timeout after 240 s"}
    monkeypatch.setattr(W, "_child", child)
    rec = W.ensure([IMAGE_FLOOR_ENCODER, "facebook/dinov2-base"], {}, 240, lambda s: None)
    assert calls == [("facebook/dinov2-base", "hf"), ("facebook/dinov2-base", "ms")]
    assert rec["fetched"]["facebook/dinov2-base"]["source"] == "ms" and rec["missing_after"] == []
    # a budget too small for any fetch (0.1 x 1 min = 6 s < 10 s): nothing is tried, the miss is named
    have.discard("facebook/dinov2-base")
    calls.clear()
    rec = W.ensure(["facebook/dinov2-base"], {}, 1.0, lambda s: None)
    assert calls == [] and rec["fetched"]["facebook/dinov2-base"]["error"] == "fetch time cap reached"


def _setup_weights():
    path = Path(__file__).resolve().parents[1] / "scripts" / "setup_weights.py"
    spec = importlib.util.spec_from_file_location("setup_weights_s78j", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_child_runs_the_setup_script(monkeypatch):
    """The package has no HTTP client: the fetch runs scripts/setup_weights.py --one in a child process."""
    seen = {}

    class P:
        returncode, stdout, stderr = 0, '{"ok": true, "source": "ms"}\n', ""

    def run(cmd, **kw):
        seen.update(cmd=cmd, env=kw["env"], timeout=kw["timeout"])
        return P()
    monkeypatch.setattr(W.subprocess, "run", run)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert W._child("facebook/dinov2-base", "ms", 30) == {"ok": True, "source": "ms"}
    assert Path(seen["cmd"][1]).name == "setup_weights.py" and seen["cmd"][2:] == ["--one", "facebook/dinov2-base",
                                                                                  "--source", "ms"]
    assert "HF_HUB_OFFLINE" not in seen["env"] and seen["timeout"] == 30


def test_modelscope_fetch_lands_where_local_path_looks_and_checks_sha(monkeypatch, tmp_path):
    from huggingface_hub import constants
    SW = _setup_weights()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    blobs = {"config.json": b'{"model_type": "dinov2"}', "model.safetensors": b"\0" * 64, "README.md": b"skip me"}
    files = [{"Type": "blob", "Name": n, "Path": n, "Size": len(b), "Sha256": hashlib.sha256(b).hexdigest(),
              "CommittedDate": 7} for n, b in blobs.items()]

    def urlopen(url, timeout=None):
        if "/api/v1/" in url:
            return io.BytesIO(json.dumps({"Data": {"Files": files}}).encode("utf-8"))
        return io.BytesIO(blobs[url.rsplit("/", 1)[-1]])
    monkeypatch.setattr(SW.urllib.request, "urlopen", urlopen)
    res = SW.fetch_ms("facebook/dinov2-small")
    assert res["ok"] and res["files"] == 2                      # README.md is not on the allow list
    p = E.local_path("facebook/dinov2-small")
    assert p.name == "ms-7" and (p / "model.safetensors").read_bytes() == blobs["model.safetensors"]
    files[1]["Sha256"] = "0" * 64                               # a corrupted download is refused, not cached
    (p / "model.safetensors").unlink()
    with pytest.raises(RuntimeError, match="sha256"):
        SW.fetch_ms("facebook/dinov2-small")
    assert not (p / "model.safetensors").exists()
