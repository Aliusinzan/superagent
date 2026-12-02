"""Frozen pretrained encoders (work queue P4; TA Q1 2026-11-17: general-purpose pretrained encoders allowed).

REGISTRY lists the encoders whose weights Tier 0 cached (`model_cache_status.json`). Experiments run with the
network blocked, so a model resolves only to local files, in this order:
  1. `set_local_dir(d)`: d/<safe id>/ (the packaged solution ships its encoders in solution/model/encoders/);
  2. the Hugging Face cache (`snapshot_download(..., local_files_only=True)`).
A model that resolves to neither is not available, and the menu refuses configs that name it.

`embed_texts` / `embed_images` return float32 (n, d) arrays. Pooling is per model (REGISTRY), never per task.
Inference: fp16 autocast on CUDA, fp32 on CPU, fixed batch order (input order), cuDNN deterministic.

Caching (experiment workers only, `enable_cache(dir)`): the encoder is frozen and sees no labels, so each input
row's vector depends on the row alone; a per-row cache (memory + shard files under `dir`) lets the five folds,
the refit and later experiments of the same run reuse one embedding pass. Outside a worker (packaging, the
standalone predict.py) nothing is cached: every call embeds its rows in full, in input order, so the packager's
predictions and the standalone re-run see identical batches.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np

# DeBERTa-v3 (s78e): fine-tune only ("finetune_only": a mean-pooled DeBERTa is a weak frozen sentence
# embedder, so embed_linear refuses it and the random-policy arm's encoder list leaves it out); its
# tokenizer needs sentencepiece (a dependency since s78e).
# id -> kind (text | image), loader, pooling, params in millions, default input size / max_len, prefix
REGISTRY: dict[str, dict] = {
    "BAAI/bge-small-en-v1.5": {"kind": "text", "loader": "hf_text", "pool": "cls", "params_m": 33,
                               "max_tokens": 512},
    "BAAI/bge-m3": {"kind": "text", "loader": "hf_text", "pool": "cls", "params_m": 568, "max_tokens": 8192},
    "intfloat/e5-base-v2": {"kind": "text", "loader": "hf_text", "pool": "mean", "params_m": 110,
                            "prefix": "query: ", "max_tokens": 512},
    "Qwen/Qwen3-Embedding-0.6B": {"kind": "text", "loader": "hf_text", "pool": "last", "params_m": 596,
                                  "max_tokens": 8192},
    # TA ruling 2026-11-25: Qwen3-Embedding 0.6B/4B, bge-large-en-v1.5 and e5-large-v2 run locally are
    # general-purpose encoders (no token cost). "half": bf16 (fp16 without bf16) weights on CUDA for frozen inference (4B fp32 = 16 GB
    # would not fit a 12 GB card); fine-tunes (fresh copies) and CPU keep fp32.
    "Qwen/Qwen3-Embedding-4B": {"kind": "text", "loader": "hf_text", "pool": "last", "params_m": 4022,
                                "max_tokens": 8192, "half": True},
    "BAAI/bge-large-en-v1.5": {"kind": "text", "loader": "hf_text", "pool": "cls", "params_m": 335,
                               "max_tokens": 512},
    "intfloat/e5-large-v2": {"kind": "text", "loader": "hf_text", "pool": "mean", "params_m": 335,
                             "prefix": "query: ", "max_tokens": 512},
    "microsoft/deberta-v3-base": {"kind": "text", "loader": "hf_text", "pool": "mean", "params_m": 184,
                                  "max_tokens": 512, "finetune_only": True},
    "microsoft/deberta-v3-large": {"kind": "text", "loader": "hf_text", "pool": "mean", "params_m": 435,
                                   "max_tokens": 512, "finetune_only": True},
    "facebook/dinov2-small": {"kind": "image", "loader": "dinov2", "params_m": 22},
    "facebook/dinov2-base": {"kind": "image", "loader": "dinov2", "params_m": 86},
    "facebook/dinov2-large": {"kind": "image", "loader": "dinov2", "params_m": 304},
    "openai/clip-vit-base-patch16": {"kind": "image", "loader": "clip", "params_m": 86},
    "timm/convnext_tiny.fb_in22k_ft_in1k": {"kind": "image", "loader": "timm", "params_m": 28},
    "timm/resnet50.a1_in1k": {"kind": "image", "loader": "timm", "params_m": 26},
    "timm/efficientnet_b2.ra_in1k": {"kind": "image", "loader": "timm", "params_m": 9},
}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
_SKIP = ("onnx", "openvino", "flax_model", "tf_model", "rust_model", ".msgpack", ".h5", ".ot")

_LOCAL_DIR: Path | None = None
_CACHE_DIR: Path | None = None
_MEMO: dict[str, dict[bytes, np.ndarray]] = {}
_MODELS: dict[tuple, object] = {}


class EncoderUnavailable(RuntimeError):
    pass


def safe_id(model_id: str) -> str:
    return model_id.replace("/", "--")


def info(model_id: str) -> dict:
    if model_id not in REGISTRY:
        raise EncoderUnavailable(f"unknown encoder {model_id!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[model_id]


def set_local_dir(d: Path | None) -> None:
    global _LOCAL_DIR
    _LOCAL_DIR = Path(d) if d else None


def enable_cache(d: Path | None) -> None:
    """Per-row embedding cache (memory + shards under d). Workers only; None switches it off."""
    global _CACHE_DIR
    _CACHE_DIR = Path(d) if d else None
    _MEMO.clear()
    if _CACHE_DIR is None:
        _MODELS.clear()


def local_path(model_id: str) -> Path:
    info(model_id)
    if _LOCAL_DIR is not None and (_LOCAL_DIR / safe_id(model_id) / "config.json").exists():
        return _LOCAL_DIR / safe_id(model_id)
    # the hub cache folder directly: Tier 0 cached only the files we use (no ONNX), and the hub's own
    # snapshot_download(local_files_only=True) refuses such partial snapshots
    from huggingface_hub import constants
    repo = Path(constants.HF_HUB_CACHE) / f"models--{safe_id(model_id)}"
    snaps = []
    ref = repo / "refs" / "main"
    if ref.exists():
        snaps.append(repo / "snapshots" / ref.read_text(encoding="utf-8").strip())
    if (repo / "snapshots").is_dir():
        snaps += sorted((repo / "snapshots").iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in snaps:
        if (p / "config.json").exists() and any(p.glob("*.safetensors")) | any(p.glob("*.bin")):
            return p
    raise EncoderUnavailable(f"weights for {model_id!r} are not cached under {repo}")


def available(model_id: str) -> bool:
    try:
        local_path(model_id)
        return True
    except EncoderUnavailable:
        return False


def export(model_id: str, dst_root: Path) -> Path:
    """Copy the model's weights (no ONNX / TF / Flax variants) to dst_root/<safe id>/ for the packaged solution."""
    src = local_path(model_id)
    dst = Path(dst_root) / safe_id(model_id)
    if dst.exists():
        shutil.rmtree(dst)

    def ignore(_d, names):
        return [n for n in names if any(s in n for s in _SKIP)]
    shutil.copytree(src, dst, ignore=ignore)  # follows the hub's symlinks: real files in the copy
    return dst


def used_in(obj, _seen: set | None = None, _depth: int = 0) -> set[str]:
    """Encoder ids referenced by a fitted pipeline (walks attributes, lists, dicts; stacks hold member models)."""
    seen = set() if _seen is None else _seen
    out: set[str] = set()
    if _depth > 8 or id(obj) in seen or isinstance(obj, (str, bytes, int, float, np.ndarray)) or obj is None:
        return out
    seen.add(id(obj))
    enc = getattr(obj, "encoder_id", None) if not isinstance(obj, type) else None
    if isinstance(enc, str) and enc in REGISTRY:
        out.add(enc)
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (list, tuple, set)):
        items = list(obj)
    elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(("superagent", "sa_plugin")):
        items = list(vars(obj).values())
    else:
        items = []
    for v in items:
        out |= used_in(v, seen, _depth + 1)
    return out


# ----------------------------------------------------------------------------- loading

def _device(device: str = "auto"):
    import torch
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _load(model_id: str, dev, fresh: bool = False):
    """The encoder on `dev` (text: (tokenizer, model)). fresh=True: a new instance, never the worker's shared
    cached one (fine-tuning trains its copy) and not cached."""
    key = (model_id, str(dev))
    if key in _MODELS and not fresh:
        return _MODELS[key]
    import torch
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()  # e.g. CLIP's unused text tower is listed weight by weight otherwise
    hf_logging.disable_progress_bar()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    meta, path = info(model_id), local_path(model_id)
    if meta["loader"] == "hf_text":
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if meta["pool"] == "last":
            tok.padding_side = "left"
        dtype = torch.float32
        if meta.get("half") and dev.type == "cuda" and not fresh:  # bf16 = the checkpoint's own dtype: no cast copy
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        net = AutoModel.from_pretrained(path, local_files_only=True, torch_dtype=dtype)
        m = (tok, net.to(dev).eval())
    elif meta["loader"] == "dinov2":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32).to(dev).eval()
    elif meta["loader"] == "clip":
        from transformers import CLIPVisionModelWithProjection
        m = CLIPVisionModelWithProjection.from_pretrained(path, local_files_only=True,
                                                          torch_dtype=torch.float32).to(dev).eval()
    elif meta["loader"] == "timm":
        import timm
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        weights = path / "model.safetensors"
        net = timm.create_model(cfg["architecture"], pretrained=True, num_classes=0,
                                pretrained_cfg_overlay={"file": str(weights)})
        pc = cfg.get("pretrained_cfg") or {}
        net.sa_norm = (tuple(pc.get("mean") or IMAGENET_MEAN), tuple(pc.get("std") or IMAGENET_STD))
        m = net.to(dev).eval()
    else:  # pragma: no cover - registry is static
        raise EncoderUnavailable(f"no loader {meta['loader']!r}")
    if _CACHE_DIR is not None and not fresh:  # workers keep the model for the next fold; elsewhere it is dropped
        _MODELS[key] = m
    return m


def tokenizer(model_id: str):
    """The text encoder's tokenizer alone (no weights loaded); left padding for last-token pooling."""
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    meta = info(model_id)
    if meta["kind"] != "text":
        raise ValueError(f"{model_id} is an image encoder")
    tok = AutoTokenizer.from_pretrained(local_path(model_id), local_files_only=True)
    if meta["pool"] == "last":
        tok.padding_side = "left"
    return tok


# ----------------------------------------------------------------------------- cache

def _cache_name(model_id: str, setting: str) -> str:
    return f"{safe_id(model_id)}__{setting}"


def _memo(name: str) -> dict[bytes, np.ndarray]:
    if name in _MEMO:
        return _MEMO[name]
    m: dict[bytes, np.ndarray] = {}
    d = _CACHE_DIR / name if _CACHE_DIR is not None else None
    if d is not None and d.is_dir():
        for f in sorted(d.glob("*.npz")):
            try:
                z = np.load(f)
                for k, v in zip(z["keys"], z["vecs"]):
                    m[k.tobytes()] = v
            except Exception:  # noqa: BLE001 - a torn shard is skipped; its rows are embedded again
                continue
    _MEMO[name] = m
    return m


def _save_shard(name: str, keys: list[bytes], vecs: np.ndarray) -> None:
    d = _CACHE_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{uuid.uuid4().hex}.tmp.npz"
    np.savez(tmp, keys=np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(-1, 16), vecs=vecs)
    os.replace(tmp, d / f"{uuid.uuid4().hex}.npz")


def _cached(model_id: str, setting: str, keys: list[bytes], compute) -> np.ndarray:
    """Rows whose key is cached come from the cache; the rest go through compute(indices) in input order."""
    if _CACHE_DIR is None:
        return compute(list(range(len(keys))))
    name = _cache_name(model_id, setting)
    memo = _memo(name)
    todo, seen = [], set()
    for i, k in enumerate(keys):
        if k not in memo and k not in seen:
            todo.append(i)
            seen.add(k)
    if todo:
        new = compute(todo)
        for i, v in zip(todo, new):
            memo[keys[i]] = v
        _save_shard(name, [keys[i] for i in todo], new)
    return np.stack([memo[k] for k in keys]) if keys else np.zeros((0, 0), np.float32)


def _key(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=16).digest()


# ----------------------------------------------------------------------------- text

def max_tokens(model_id: str, requested: int | None = None) -> int:
    """The encoder's position limit, or the requested input length if shorter (a longer one would index past
    the position table)."""
    lim = int(info(model_id).get("max_tokens", 512))
    return lim if requested is None else min(int(requested), lim)


def embed_texts(model_id: str, texts: list[str], max_len: int = 256, batch_size: int = 64,
                device: str = "auto") -> np.ndarray:
    meta = info(model_id)
    if meta["kind"] != "text":
        raise ValueError(f"{model_id} is an image encoder")
    max_len = max_tokens(model_id, max_len)
    texts = ["" if t is None else str(t) for t in texts]
    cut = max_len * 16  # characters: far beyond max_len subwords, so the tokenizer never walks a whole long document

    def compute(idx: list[int]) -> np.ndarray:
        import torch
        dev = _device(device)
        tok, net = _load(model_id, dev)
        pre = meta.get("prefix", "")
        out = []
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            for s in range(0, len(idx), batch_size):
                batch = [pre + texts[i][:cut] for i in idx[s:s + batch_size]]
                enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
                h = net(**enc).last_hidden_state.float()
                if meta["pool"] == "cls":
                    v = h[:, 0]
                elif meta["pool"] == "last":
                    v = h[:, -1]  # left padding: the last position is every row's final token
                else:
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    v = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
                v = torch.nn.functional.normalize(v, dim=-1)
                out.append(v.cpu().numpy().astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

    keys = [_key(t) for t in texts]
    return _cached(model_id, f"len{max_len}", keys, compute)


# ----------------------------------------------------------------------------- image

def _image_key(path: str) -> bytes:
    try:
        st = os.stat(path)
        return _key(f"{path}|{st.st_size}|{st.st_mtime_ns}")
    except OSError:
        return _key(f"{path}|missing")


def _load_image(path: str, size: int) -> np.ndarray:
    """Shorter side resized to `size` (bicubic), centre crop size x size; unreadable -> black."""
    from PIL import Image

    from .imgread import open_rgb
    try:
        im = open_rgb(path)
        w, h = im.size
        r = size / min(w, h)
        im = im.resize((max(size, round(w * r)), max(size, round(h * r))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - size) // 2, (h - size) // 2
        return np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.uint8)
    except Exception:  # noqa: BLE001
        return np.zeros((size, size, 3), np.uint8)


def embed_images(model_id: str, paths: list[str], size: int = 224, batch_size: int = 64,
                 device: str = "auto") -> np.ndarray:
    meta = info(model_id)
    if meta["kind"] != "image":
        raise ValueError(f"{model_id} is a text encoder")
    paths = [str(p) for p in paths]

    def compute(idx: list[int]) -> np.ndarray:
        import torch
        dev = _device(device)
        net = _load(model_id, dev)
        if meta["loader"] == "clip":
            mean, std = CLIP_MEAN, CLIP_STD
        elif meta["loader"] == "timm":
            mean, std = net.sa_norm
        else:
            mean, std = IMAGENET_MEAN, IMAGENET_STD
        mean_t = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
        std_t = torch.tensor(std, device=dev).view(1, 3, 1, 1)
        out = []
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            for s in range(0, len(idx), batch_size):
                arr = np.stack([_load_image(paths[i], size) for i in idx[s:s + batch_size]])
                x = torch.from_numpy(arr).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
                x = (x - mean_t) / std_t
                if meta["loader"] == "dinov2":
                    h = net(pixel_values=x).last_hidden_state.float()
                    v = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)  # CLS + mean patch token (linear probe)
                elif meta["loader"] == "clip":
                    v = net(pixel_values=x).image_embeds.float()
                else:
                    v = net(x).float()
                out.append(v.cpu().numpy().astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

    keys = [_image_key(p) for p in paths]
    return _cached(model_id, f"img{size}", keys, compute)
