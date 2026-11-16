"""The menu (module 2.4): the typed list of experiment configs the planner may request.

`admit(raw, spec)` is the single gate between a proposed config (a dict, e.g. parsed from LLM JSON) and the
executor. In order, before any compute:
  1. schema: Pydantic, one model per family, unknown keys and out-of-range values rejected;
  2. switches: the family must be on in `config.yaml` (pretrained families are off until the TA answers);
  3. data fit: the columns a config names must exist and have the right kind for the task's structure;
  4. built: the config must map onto a runner that exists today (`to_runner`), and a dry `pipelines.build`
     must accept it;
  5. hardware guard: estimated VRAM must stay under `bench/hardware.json`'s usable VRAM minus 1.5 GB, and
     estimated RAM under 75% of the machine's RAM.
A failure at 1-4 raises `MenuRejected`, at 5 `HardwareRefused`; both are appended to
`<run_dir>/menu_refusals.jsonl` when a run directory is given.

Shared knobs on every family: `seed`, `class_weight`, `threshold`, `feature_ops`, plus free-text `name` and
`hypothesis`. The `pairwise` wrapper takes a base config and a mode (difference, siamese, cross).
Estimates are deliberately simple and documented next to each formula; they come from the day-1 benchmark.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

ROOT = Path(__file__).resolve().parents[1]
HARDWARE_JSON = ROOT / "bench" / "hardware.json"
CONFIG_YAML = ROOT / "config.yaml"
MARGIN_GB = 1.5
RAM_FRACTION = 0.75
FLOOR_FAMILIES = {"mixed_gbdt", "image_cnn", "image_hist"}  # Tier 1 floors: always on


class MenuRejected(ValueError):
    """Config is invalid, switched off, does not fit the data, or is not built yet."""

    def __init__(self, stage: str, reason: str):
        super().__init__(f"{stage}: {reason}")
        self.stage, self.reason = stage, reason


class HardwareRefused(MenuRejected):
    def __init__(self, reason: str, estimate: dict, limit: dict):
        super().__init__("hardware", reason)
        self.estimate, self.limit = estimate, limit


# ----------------------------------------------------------------------------- feature ops (built in 2.6)

class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid")

    def columns(self) -> list[str]:
        return []


class CrossOp(_Op):
    op: Literal["cross"]
    cols: list[str] = Field(min_length=2, max_length=3)

    def columns(self):
        return self.cols


class OrdinalMapOp(_Op):
    op: Literal["ordinal_map"]
    col: str
    order: list[Any] = Field(min_length=2)

    def columns(self):
        return [self.col]


class EntityKeyOp(_Op):
    op: Literal["entity_key"]
    cols: list[str] = Field(min_length=1, max_length=4)

    def columns(self):
        return self.cols


class EntityRateOp(_Op):
    op: Literal["entity_rate"]
    cols: list[str] = Field(min_length=1, max_length=4)
    smoothing: float = Field(10.0, ge=0, le=1000)

    def columns(self):
        return self.cols


class MatchLookupOp(_Op):
    op: Literal["match_lookup"]
    left: str
    right: str

    def columns(self):
        return [self.left, self.right]


FeatureOp = Annotated[Union[CrossOp, OrdinalMapOp, EntityKeyOp, EntityRateOp, MatchLookupOp], Field(discriminator="op")]


# ----------------------------------------------------------------------------- family configs

class Knobs(BaseModel):
    """Shared knobs. `threshold: auto` = decision tuned on OOF for threshold-sensitive metrics (evaluate.py)."""
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, max_length=120)
    hypothesis: str | None = Field(None, max_length=2000)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    class_weight: Literal["none", "balanced"] = "none"
    threshold: Literal["auto", "off"] = "auto"
    feature_ops: list[FeatureOp] = Field(default_factory=list, max_length=20)

    def tabular_cols(self) -> list[str]:
        return []

    def text_needed(self) -> bool:
        return False

    def image_needed(self) -> bool:
        return False

    def tabular_needed(self) -> bool:
        return False

    def gpu(self) -> bool:
        return False


class _GBDTParams(Knobs):
    backend: Literal["lightgbm", "xgboost", "catboost"] = "lightgbm"
    device: Literal["cpu", "gpu"] = "cpu"
    n_estimators: int = Field(100, ge=10, le=20_000)
    learning_rate: float = Field(0.1, gt=0, le=1.0)
    num_leaves: int = Field(31, ge=2, le=4096)
    min_child_samples: int = Field(20, ge=1, le=10_000)
    subsample: float = Field(1.0, gt=0, le=1.0)
    colsample_bytree: float = Field(1.0, gt=0, le=1.0)
    reg_lambda: float = Field(0.0, ge=0, le=1000)
    encoding: Literal["native", "ordinal", "onehot"] = "native"
    drop_cols: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _device(self):
        if self.device == "gpu" and self.backend == "lightgbm":
            raise ValueError("device=gpu needs backend xgboost or catboost (LightGBM runs on CPU here)")
        return self

    def tabular_cols(self):
        return self.drop_cols

    def gpu(self):
        return self.device == "gpu"

    def gbdt_runner(self) -> dict:
        _not_built_unless(self.backend == "lightgbm", f"gbdt backend {self.backend!r} (work queue S8)")
        r = {k: getattr(self, k) for k in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples",
                                           "subsample", "colsample_bytree", "reg_lambda", "encoding", "seed")}
        if self.drop_cols:
            r["drop_cols"] = list(self.drop_cols)
        if self.class_weight == "balanced":
            r["class_weight"] = "balanced"
        return r


class GBDTConfig(_GBDTParams):
    family: Literal["gbdt"]

    def tabular_needed(self):
        return True

    def to_runner(self) -> dict:
        return {"family": "gbdt", **self.gbdt_runner()}


class MixedGBDTConfig(_GBDTParams):
    family: Literal["mixed_gbdt"]
    svd_dims: int = Field(64, ge=2, le=512)

    def text_needed(self):
        return True

    def to_runner(self) -> dict:
        return {"family": "mixed_gbdt", "svd_dims": self.svd_dims, **self.gbdt_runner()}


class LinearConfig(Knobs):
    family: Literal["linear"]
    C: float = Field(1.0, gt=0, le=1e4)
    penalty: Literal["l2", "l1"] = "l2"
    scaling: Literal["standard", "quantile", "none"] = "standard"
    encoding: Literal["onehot", "ordinal"] = "onehot"

    def tabular_needed(self):
        return True

    def to_runner(self) -> dict:
        _not_built("family 'linear' (work queue S8)")


def _ngrams(v):
    if v is not None and not (1 <= v[0] <= v[1] <= 6):
        raise ValueError(f"n-gram range must satisfy 1 <= lo <= hi <= 6, got {v}")


class TfidfLinearConfig(Knobs):
    family: Literal["tfidf_linear"]
    C: float = Field(4.0, gt=0, le=1e4)
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] | None = (3, 5)
    max_features: int = Field(200_000, ge=1000, le=2_000_000)

    @model_validator(mode="after")
    def _ranges(self):
        _ngrams(self.word_ngrams)
        _ngrams(self.char_ngrams)
        return self

    def text_needed(self):
        return True

    def to_runner(self) -> dict:
        r = {"family": "tfidf_linear", "C": self.C, "word_ngrams": list(self.word_ngrams),
             "char_ngrams": list(self.char_ngrams) if self.char_ngrams else None,
             "max_features": self.max_features, "seed": self.seed}
        if self.class_weight == "balanced":
            r["class_weight"] = "balanced"
        return r


class ImageCNNConfig(Knobs):
    family: Literal["image_cnn"]
    size: int = Field(96, ge=16, le=512)
    width: int = Field(32, ge=8, le=256)
    epochs: int = Field(30, ge=1, le=500)
    max_steps: int = Field(6000, ge=10, le=200_000)
    batch_size: int = Field(64, ge=1, le=1024)
    lr: float = Field(2e-3, gt=0, le=1.0)
    weight_decay: float = Field(5e-4, ge=0, le=1.0)
    dropout: float = Field(0.3, ge=0, lt=1.0)
    label_smoothing: float = Field(0.1, ge=0, lt=1.0)

    def image_needed(self):
        return True

    def gpu(self):
        return True

    def to_runner(self) -> dict:
        _not_built_unless(self.class_weight == "none", "class_weight for image_cnn")
        return {"family": "image_cnn", **self.model_dump(include={"size", "width", "epochs", "max_steps", "batch_size",
                                                                  "lr", "weight_decay", "dropout", "label_smoothing",
                                                                  "seed"})}


class ImageHistConfig(Knobs):
    family: Literal["image_hist"]
    size: int = Field(64, ge=16, le=512)
    C: float = Field(1.0, gt=0, le=1e4)

    def image_needed(self):
        return True

    def to_runner(self) -> dict:
        _not_built_unless(self.class_weight == "none", "class_weight for image_hist")
        return {"family": "image_hist", "size": self.size, "C": self.C, "seed": self.seed}


# pretrained families: schemas exist so the planner's proposals validate; off until the TA allows encoders

class _Pretrained(Knobs):
    model: str = Field(min_length=1, max_length=200)
    params_m: float = Field(gt=0, le=20_000, description="model size in millions of parameters (guard input)")

    def to_runner(self) -> dict:
        _not_built(f"family {self.family!r} (needs TA Q1, work queue P4)")


class EmbedLinearConfig(_Pretrained):
    family: Literal["embed_linear"]
    max_len: int = Field(256, ge=8, le=8192)
    batch_size: int = Field(64, ge=1, le=1024)
    C: float = Field(1.0, gt=0, le=1e4)

    def text_needed(self):
        return True

    def gpu(self):
        return True


class FinetuneTextConfig(_Pretrained):
    family: Literal["finetune_text"]
    max_len: int = Field(256, ge=8, le=8192)
    batch_size: int = Field(16, ge=1, le=512)
    grad_accum: int = Field(1, ge=1, le=64)
    epochs: int = Field(3, ge=1, le=50)
    lr: float = Field(2e-5, gt=0, le=1e-2)
    precision: Literal["fp32", "bf16", "fp16"] = "bf16"

    def text_needed(self):
        return True

    def gpu(self):
        return True


class EmbedImageConfig(_Pretrained):
    family: Literal["embed_image"]
    size: int = Field(224, ge=32, le=1024)
    batch_size: int = Field(64, ge=1, le=1024)
    C: float = Field(1.0, gt=0, le=1e4)

    def image_needed(self):
        return True

    def gpu(self):
        return True


class FinetuneImageConfig(_Pretrained):
    family: Literal["finetune_image"]
    size: int = Field(224, ge=32, le=1024)
    batch_size: int = Field(32, ge=1, le=1024)
    grad_accum: int = Field(1, ge=1, le=64)
    epochs: int = Field(10, ge=1, le=200)
    lr: float = Field(1e-4, gt=0, le=1e-1)
    precision: Literal["fp32", "bf16", "fp16"] = "bf16"

    def image_needed(self):
        return True

    def gpu(self):
        return True


class TabPFNConfig(Knobs):
    family: Literal["tabpfn"]
    n_estimators: int = Field(4, ge=1, le=64)

    def tabular_needed(self):
        return True

    def gpu(self):
        return True

    def to_runner(self) -> dict:
        _not_built("family 'tabpfn' (needs TA Q1, work queue P4)")


class StackConfig(Knobs):
    family: Literal["stack"]
    members: list[str] = Field(min_length=2, max_length=20)
    C: float = Field(1.0, gt=0, le=1e4)
    drop_corr_above: float = Field(0.98, gt=0, le=1.0)

    def to_runner(self) -> dict:
        _not_built("family 'stack' (work queue S10)")


PairBase = Annotated[Union[TfidfLinearConfig, LinearConfig, GBDTConfig, FinetuneTextConfig],
                     Field(discriminator="family")]


class PairwiseConfig(Knobs):
    """Wrapper over a base family for two parallel inputs a, b. difference: one encoder shared by both sides,
    features f(a) - f(b), both orders averaged (antisymmetric). siamese: shared encoder, [f(a), f(b), |f(a)-f(b)|].
    cross: both sides joined into one input."""
    family: Literal["pairwise"]
    mode: Literal["difference", "siamese", "cross"] = "difference"
    a: str
    b: str
    base: PairBase

    @model_validator(mode="after")
    def _sides(self):
        if self.a == self.b:
            raise ValueError("pairwise needs two different columns a and b")
        return self

    def text_needed(self):
        return self.base.family in {"tfidf_linear", "finetune_text"}

    def gpu(self):
        return self.base.gpu()

    def to_runner(self) -> dict:
        built = self.mode == "difference" and isinstance(self.base, TfidfLinearConfig)
        _not_built_unless(built, f"pairwise mode {self.mode!r} over {self.base.family!r} (work queue S8)")
        _not_built_unless(self.class_weight == "none" and self.base.class_weight == "none",
                          "class_weight for pairwise difference")
        b = self.base.to_runner()
        return {"family": "pair_tfidf", "a": self.a, "b": self.b, "C": b["C"], "word_ngrams": b["word_ngrams"],
                "char_ngrams": b["char_ngrams"], "max_features": b["max_features"], "seed": self.seed}


MenuConfig = Annotated[Union[GBDTConfig, MixedGBDTConfig, LinearConfig, TfidfLinearConfig, ImageCNNConfig,
                             ImageHistConfig, EmbedLinearConfig, FinetuneTextConfig, EmbedImageConfig,
                             FinetuneImageConfig, TabPFNConfig, StackConfig, PairwiseConfig],
                       Field(discriminator="family")]
_ADAPTER = TypeAdapter(MenuConfig)
MENU_FAMILIES = sorted(["gbdt", "mixed_gbdt", "linear", "tfidf_linear", "image_cnn", "image_hist", "embed_linear",
                        "finetune_text", "embed_image", "finetune_image", "tabpfn", "stack", "pairwise"])


def _not_built(what: str):
    raise MenuRejected("not_built", f"{what} is on the menu but not built yet")


def _not_built_unless(ok: bool, what: str):
    if not ok:
        _not_built(what)


# ----------------------------------------------------------------------------- config / hardware

def load_switches(path: Path = CONFIG_YAML) -> dict[str, bool]:
    import yaml
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return dict(d.get("families") or {})


def load_hardware(path: Path | None = None) -> dict:
    """bench/hardware.json; without it, a conservative fallback (smallest guard in config.yaml)."""
    p = Path(path) if path else HARDWARE_JSON
    if p.exists():
        hw = json.loads(p.read_text(encoding="utf-8"))
        hw.setdefault("source", str(p))
        return hw
    import yaml
    d = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8")) or {}
    fb = d.get("vram_guard_gb_fallback") or {}
    try:
        import torch
        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    import psutil
    return {"source": "fallback", "cuda": cuda, "vram_guard_gb": min(fb.values()) if fb else 0.0,
            "ram_total_gb": psutil.virtual_memory().total / 2**30, "families": {}}


# ----------------------------------------------------------------------------- data fit

def _check_data(cfg, spec) -> None:
    feats = set(spec.feature_cols)
    text = set(spec.text_cols)
    image = {spec.image_col} if spec.image_col else set()
    tab = feats - text - image

    def need(ok, why):
        if not ok:
            raise MenuRejected("data", why)

    if cfg.family == "pairwise":
        need(cfg.a in feats and cfg.b in feats, f"pairwise columns {cfg.a!r}, {cfg.b!r} must both be feature columns")
        if cfg.text_needed():
            need(cfg.a in text and cfg.b in text, f"pairwise over {cfg.base.family} needs two text columns")
    else:
        need(not cfg.text_needed() or text, f"{cfg.family} needs at least one text column; the task has none")
        need(not cfg.tabular_needed() or tab, f"{cfg.family} needs tabular columns; the task has none")
    need(not cfg.image_needed() or image, f"{cfg.family} needs an image column; the task has none")
    missing = [c for c in cfg.tabular_cols() if c not in feats]
    need(not missing, f"unknown columns in drop_cols: {missing}")
    for op in cfg.feature_ops:
        missing = [c for c in op.columns() if c not in feats]
        need(not missing, f"feature op {op.op} names unknown columns: {missing}")


# ----------------------------------------------------------------------------- estimates

def _n_train(spec) -> int:
    return int((spec.n_rows or {}).get("train", 0))


def _n_tab(spec, encoding: str = "native") -> int:
    n = len(set(spec.feature_cols) - set(spec.text_cols) - ({spec.image_col} if spec.image_col else set()))
    return n * (8 if encoding == "onehot" else 1)  # one-hot: assume ~8 levels per column


def _transformer_shape(params_m: float) -> tuple[int, int]:
    """params ~= 12 L h^2 -> (layers, hidden)."""
    layers = 12 if params_m < 200 else 24 if params_m < 1000 else 32
    return layers, int(math.sqrt(params_m * 1e6 / (12 * layers)))


def estimate(cfg, spec, hw: dict) -> dict:
    """Peak VRAM (GB), peak RAM (GB) and minutes for folds + 1 refit. Formulas are rough by design; the guard
    only needs to catch configs that are clearly too big."""
    fam = hw.get("families") or {}
    rows = max(1, _n_train(spec))
    vram, ram, units, unit_key = 0.0, 0.0, None, None
    c = cfg.base if cfg.family == "pairwise" else cfg
    pair_factor = 2 if cfg.family == "pairwise" else 1  # difference/siamese see both orders or both sides
    f = c.family
    if f in ("gbdt", "mixed_gbdt"):
        feats = _n_tab(spec, c.encoding) + (len(spec.text_cols) * c.svd_dims if f == "mixed_gbdt" else 0)
        data_gb = rows * pair_factor * max(1, feats) * 4 / 2**30
        ram = 4 * data_gb + 0.5
        vram = (4 * data_gb + 0.5) if c.gpu() else 0.0     # quantised matrix + gradients + histograms
        units, unit_key = rows * pair_factor * max(1, feats) * c.n_estimators, f"gbdt_{c.backend}"
    elif f == "linear":
        ram = rows * pair_factor * _n_tab(spec, c.encoding) * 8 * 3 / 2**30 + 0.5
        units, unit_key = rows * pair_factor * _n_tab(spec, c.encoding), "linear"
    elif f == "tfidf_linear":
        chars = rows * pair_factor * 200 * max(1, len(spec.text_cols))  # ~200 characters per text cell
        ram = 2 * c.max_features * 8 * spec.n_classes / 2**30 + chars * 60 / 2**30 + 0.5
        units, unit_key = chars, "tfidf_linear"
    elif f == "image_cnn":
        ref = fam.get("image_cnn") or {}
        rcfg = ref.get("ref") or {"size": 96, "width": 32, "batch_size": 64}
        scale = (c.batch_size * c.size ** 2 * c.width) / (rcfg["batch_size"] * rcfg["size"] ** 2 * rcfg["width"])
        vram = 1.2 * float(ref.get("peak_vram_gb", 0.7)) * scale + 0.5      # + CUDA context
        ram = rows * c.size * c.size * 3 / 2**30 + 1.0                         # decoded uint8 images
        per_epoch = max(1, rows // max(1, c.batch_size))
        epochs = max(3, min(c.epochs, c.max_steps // per_epoch))
        units = rows * epochs * (c.size / rcfg["size"]) ** 2 * (c.width / rcfg["width"]) ** 2
        unit_key = "image_cnn"
    elif f == "image_hist":
        ram = rows * c.size * c.size * 3 * 4 / 2**30 + 0.5
    elif f in ("embed_linear", "embed_image"):
        vram = c.params_m * 1e6 * 2 / 2**30 + 1.0                              # fp16 weights + activations
        ram = 2.0
    elif f in ("finetune_text", "finetune_image"):
        L, h = _transformer_shape(c.params_m)
        tokens = c.max_len * (2 if cfg.family == "pairwise" and cfg.mode == "cross" else 1) if f == "finetune_text" \
            else (c.size // 16) ** 2 + 1
        state = c.params_m * 1e6 * 16 / 2**30                                 # fp32 weights, grads, 2 Adam moments
        act_bytes = 34 if c.precision != "fp32" else 68                        # per token per hidden unit per layer
        acts = c.batch_size * pair_factor * tokens * h * L * act_bytes / 2**30
        vram, ram = state + acts + 0.5, 4.0
    elif f == "tabpfn":
        vram, ram = 2.0 + rows * _n_tab(spec) * 4 * 16 / 2**30, 2.0
    elif f == "stack":
        ram = 0.5
    minutes = None
    if units is not None and unit_key in fam and "sec_per_unit" in fam[unit_key]:
        fits = 5 + 1
        minutes = round(fam[unit_key]["sec_per_unit"] * units * fits / 60, 3)
    return {"vram_gb": round(vram, 3), "ram_gb": round(ram, 3), "minutes": minutes}


def _guard(cfg, est: dict, hw: dict) -> dict:
    limit = {"vram_gb": float(hw.get("vram_guard_gb") or 0.0),
             "ram_gb": round(RAM_FRACTION * float(hw.get("ram_total_gb") or 0.0), 3),
             "hardware": hw.get("machine") or hw.get("source")}
    if cfg.gpu() and not hw.get("cuda"):
        raise HardwareRefused(f"{cfg.family} needs a GPU; none on this machine", est, limit)
    if est["vram_gb"] > limit["vram_gb"]:
        raise HardwareRefused(f"estimated VRAM {est['vram_gb']:.2f} GB > limit {limit['vram_gb']:.2f} GB "
                              f"(usable minus {MARGIN_GB} GB)", est, limit)
    if limit["ram_gb"] and est["ram_gb"] > limit["ram_gb"]:
        raise HardwareRefused(f"estimated RAM {est['ram_gb']:.2f} GB > limit {limit['ram_gb']:.2f} GB", est, limit)
    return limit


# ----------------------------------------------------------------------------- the gate

class Admitted(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    config: Any               # the validated MenuConfig
    runner: dict              # what the executor receives
    estimate: dict
    limit: dict


def parse(raw: dict) -> Any:
    """Schema check only (stage 1)."""
    if not isinstance(raw, dict):
        raise MenuRejected("schema", f"config must be a JSON object, got {type(raw).__name__}")
    try:
        return _ADAPTER.validate_python(raw)
    except ValidationError as e:
        errs = "; ".join(f"{'.'.join(str(p) for p in er['loc'])}: {er['msg']}" for er in e.errors()[:8])
        raise MenuRejected("schema", errs) from None


def _check_switches(cfg, switches: dict) -> None:
    fams = [cfg.family] + ([cfg.base.family] if cfg.family == "pairwise" else [])
    for f in fams:
        if f in FLOOR_FAMILIES:
            continue
        if not switches.get(f, False):
            raise MenuRejected("switched_off", f"family {f!r} is switched off in config.yaml")


def admit(raw: dict, spec, run_dir: Path | None = None, hw: dict | None = None,
          switches: dict | None = None) -> Admitted:
    """Validate a proposed config end to end; raise MenuRejected / HardwareRefused (logged) or return it."""
    try:
        cfg = parse(raw)
        _check_switches(cfg, load_switches() if switches is None else switches)
        _check_data(cfg, spec)
        runner = cfg.to_runner()
        for k in ("name", "hypothesis"):
            if getattr(cfg, k):
                runner[k] = getattr(cfg, k)
        _not_built_unless(cfg.threshold == "auto", "threshold 'off' (work queue S7)")
        _not_built_unless(not cfg.feature_ops, "feature_ops (work queue S11)")
        from .pipelines import build
        try:
            build(runner, spec)
        except ValueError as e:
            raise MenuRejected("not_built", f"runner refused the config: {e}") from None
        hw = load_hardware() if hw is None else hw
        est = estimate(cfg, spec, hw)
        limit = _guard(cfg, est, hw)
    except MenuRejected as e:
        if run_dir is not None:
            from .state import append_jsonl
            rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "decision": "refused" if isinstance(e, HardwareRefused)
                   else "rejected", "stage": e.stage, "reason": e.reason, "config": raw}
            if isinstance(e, HardwareRefused):
                rec.update(estimate=e.estimate, limit=e.limit)
            append_jsonl(Path(run_dir) / "menu_refusals.jsonl", rec)
        raise
    return Admitted(config=cfg, runner=runner, estimate=est, limit=limit)


def describe() -> dict:
    """JSON schema of every menu family (for the planner prompt)."""
    return _ADAPTER.json_schema()
