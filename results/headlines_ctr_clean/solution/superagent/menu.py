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

Shared knobs on every family: `seed`, `class_weight`, `threshold`, `feature_ops`, `seed_avg`, plus free-text
`name` and `hypothesis`. `seed_avg: n > 1` fits n copies with seeds seed, seed+1000, ... and averages their
probabilities (pipelines.SeedAveraged); the time estimate scales by n; not for `stack`. The `pairwise` wrapper takes a base config and a mode (difference, siamese, cross).
Estimates are deliberately simple and documented next to each formula; they come from the day-1 benchmark.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import typing
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

ROOT = Path(__file__).resolve().parents[1]
HARDWARE_JSON = ROOT / "bench" / "hardware.json"
CONFIG_ENV = "SA_CONFIG"   # dev/comparison runs: path of an alternate config file (default: the repo's config.yaml)
CONFIG_YAML = Path(os.environ[CONFIG_ENV]) if os.environ.get(CONFIG_ENV) else ROOT / "config.yaml"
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
    """Categorical: the joined values of 2-3 columns (an interaction the trees need not find split by split)."""
    op: Literal["cross"]
    cols: list[str] = Field(min_length=2, max_length=3)

    def columns(self):
        return self.cols


class OrdinalMapOp(_Op):
    """Numeric: position of the column's value in `order` (unknown or missing -> NaN)."""
    op: Literal["ordinal_map"]
    col: str
    order: list[Any] = Field(min_length=2)

    def columns(self):
        return [self.col]


class EntityKeyOp(_Op):
    """Categorical entity id from 1-16 columns (rows sharing all values are one entity) plus its training-fold count."""
    op: Literal["entity_key"]
    cols: list[str] = Field(min_length=1, max_length=16)

    def columns(self):
        return self.cols


class EntityRateOp(_Op):
    """Smoothed target rate per entity (the joined values of `cols`), out-of-fold inside each training fold."""
    op: Literal["entity_rate"]
    cols: list[str] = Field(min_length=1, max_length=16)
    smoothing: float = Field(10.0, ge=0, le=1000)

    def columns(self):
        return self.cols


class MatchLookupOp(_Op):
    """For each row, the value of the column that `table` assigns to the row's `key` value ({key value: column});
    categorical, plus its position in `order` when given (see hints.lookup_candidates)."""
    op: Literal["match_lookup"]
    key: str
    table: dict[str, str] = Field(min_length=1, max_length=50)
    order: list[Any] | None = Field(None, min_length=2)

    def columns(self):
        return [self.key] + sorted(set(self.table.values()))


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
    seed_avg: int = Field(1, ge=1, le=5)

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


# Filled in when a gbdt / mixed_gbdt proposal omits them (the field defaults 100 / 0.1 suit LightGBM only). Same
# tree counts and rates as ladder.BACKEND_SETTINGS, which the backend stage runs.
BACKEND_DEFAULTS = {
    "lightgbm": {},
    "xgboost": {"n_estimators": 800, "learning_rate": 0.03},
    "catboost": {"n_estimators": 1500, "learning_rate": 0.05},
}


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

    @model_validator(mode="before")
    @classmethod
    def _backend_defaults(cls, data):
        """Tree count and learning rate the proposal left out come from its backend (BACKEND_DEFAULTS), not the
        LightGBM-sized 100 / 0.1 (s83 coupon: CatBoost got 100 trees at lr 0.1 -> 0.719, refuted)."""
        if isinstance(data, dict):
            d = BACKEND_DEFAULTS.get(data.get("backend") or "lightgbm", {})
            missing = {k: v for k, v in d.items() if data.get(k) is None}
            if missing:
                data = {**data, **missing}
        return data

    @model_validator(mode="after")
    def _device(self):
        if self.device == "gpu" and self.backend == "lightgbm":
            raise ValueError("device=gpu needs backend xgboost or catboost (LightGBM runs on CPU here)")
        if self.device == "gpu" and self.backend == "catboost" and self.colsample_bytree < 1:
            raise ValueError("CatBoost on GPU does not support colsample_bytree < 1")
        return self

    def tabular_cols(self):
        return self.drop_cols

    def gpu(self):
        return self.device == "gpu"

    def gbdt_runner(self) -> dict:
        r = {} if self.backend == "lightgbm" else {"backend": self.backend, "device": self.device}
        r |= {k: getattr(self, k) for k in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples",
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
        r = {"family": "linear", "C": self.C, "penalty": self.penalty, "scaling": self.scaling,
             "encoding": self.encoding, "seed": self.seed}
        if self.class_weight == "balanced":
            r["class_weight"] = "balanced"
        return r


def _ngrams(v):
    if v is not None and not (1 <= v[0] <= v[1] <= 6):
        raise ValueError(f"n-gram range must satisfy 1 <= lo <= hi <= 6, got {v}")


class TfidfLinearConfig(Knobs):
    family: Literal["tfidf_linear"]
    C: float = Field(4.0, gt=0, le=1e4)
    word_ngrams: tuple[int, int] | None = (1, 2)
    char_ngrams: tuple[int, int] | None = (3, 5)
    max_features: int = Field(200_000, ge=1000, le=2_000_000)

    @model_validator(mode="after")
    def _ranges(self):
        _ngrams(self.word_ngrams)
        _ngrams(self.char_ngrams)
        if self.word_ngrams is None and self.char_ngrams is None:
            raise ValueError("tfidf_linear needs word_ngrams or char_ngrams (both are null)")
        return self

    def text_needed(self):
        return True

    def to_runner(self) -> dict:
        r = {"family": "tfidf_linear", "C": self.C, "word_ngrams": list(self.word_ngrams) if self.word_ngrams else None,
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


# pretrained families (TA Q1, 2026-11-17: allowed). embed_* built in P4 (encoders.py); finetune_* built in P4 rest
# (pipelines/finetune.py; fine-tuning treated as allowed, user 2026-11-18).

class _Pretrained(Knobs):
    model: str = Field(min_length=1, max_length=200)
    params_m: float | None = Field(None, gt=0, le=20_000,
                                   description="model size in millions of parameters; taken from the encoder "
                                               "registry when the model is a registered encoder")

    def size_m(self) -> float:
        from .encoders import REGISTRY
        if self.model in REGISTRY:
            return float(REGISTRY[self.model]["params_m"])
        return float(self.params_m or 1000.0)

    def to_runner(self) -> dict:
        _not_built(f"family {self.family!r}")


def _encoder_runner(cfg, kind: str, keys: tuple[str, ...]) -> dict:
    """Runner dict of an embed_* config; the model must be a registered encoder of `kind` with local weights."""
    from .encoders import REGISTRY, available
    if cfg.model not in REGISTRY or REGISTRY[cfg.model]["kind"] != kind:
        ok = sorted(m for m, i in REGISTRY.items() if i["kind"] == kind)
        raise MenuRejected("not_built", f"{cfg.family} model {cfg.model!r} is not a registered {kind} encoder; "
                                        f"registered: {ok}")
    if cfg.family == "embed_linear" and REGISTRY[cfg.model].get("finetune_only"):
        raise MenuRejected("not_built", f"{cfg.model} is registered for finetune_text only (a weak frozen embedder)")
    if not available(cfg.model):
        raise MenuRejected("not_built", f"weights for {cfg.model!r} are not cached on this machine "
                                        "(experiments run offline)")
    r = {"family": cfg.family, "model": cfg.model, **{k: getattr(cfg, k) for k in keys}, "seed": cfg.seed}
    if cfg.class_weight == "balanced":
        r["class_weight"] = "balanced"
    return r


class EmbedLinearConfig(_Pretrained):
    family: Literal["embed_linear"]
    max_len: int = Field(256, ge=8, le=8192)
    batch_size: int = Field(64, ge=1, le=1024)
    C: float = Field(1.0, gt=0, le=1e4)

    def text_needed(self):
        return True

    def gpu(self):
        return True

    def to_runner(self) -> dict:
        return _encoder_runner(self, "text", ("max_len", "batch_size", "C"))


class FinetuneTextConfig(_Pretrained):
    family: Literal["finetune_text"]
    max_len: int = Field(256, ge=8, le=8192)
    batch_size: int = Field(16, ge=1, le=512)
    grad_accum: int = Field(1, ge=1, le=64)
    epochs: int = Field(3, ge=1, le=50)
    lr: float = Field(2e-5, gt=0, le=1e-2)
    precision: Literal["fp32", "bf16", "fp16"] = "bf16"
    max_steps: int = Field(3000, ge=10, le=200_000)

    def text_needed(self):
        return True

    def gpu(self):
        return True

    def to_runner(self) -> dict:
        return _encoder_runner(self, "text", ("max_len", "batch_size", "grad_accum", "epochs", "lr", "precision",
                                              "max_steps"))


class EmbedImageConfig(_Pretrained):
    family: Literal["embed_image"]
    size: int = Field(224, ge=32, le=1024)
    batch_size: int = Field(64, ge=1, le=1024)
    C: float = Field(1.0, gt=0, le=1e4)

    def image_needed(self):
        return True

    def gpu(self):
        return True

    def to_runner(self) -> dict:
        return _encoder_runner(self, "image", ("size", "batch_size", "C"))


class FinetuneImageConfig(_Pretrained):
    family: Literal["finetune_image"]
    size: int = Field(224, ge=32, le=1024)
    batch_size: int = Field(32, ge=1, le=1024)
    grad_accum: int = Field(1, ge=1, le=64)
    epochs: int = Field(10, ge=1, le=200)
    lr: float = Field(1e-4, gt=0, le=1e-1)
    precision: Literal["fp32", "bf16", "fp16"] = "bf16"
    max_steps: int = Field(3000, ge=10, le=200_000)
    augment: Literal["none", "light", "standard", "strong"] = "standard"

    def image_needed(self):
        return True

    def gpu(self):
        return True

    def to_runner(self) -> dict:
        return _encoder_runner(self, "image", ("size", "batch_size", "grad_accum", "epochs", "lr", "precision",
                                               "max_steps", "augment"))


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
    """Logistic regression on finished experiments' out-of-fold logits (stack.py). members / incumbent are
    experiment ids of this run; the stack is kept only if it passes the paired gate against the incumbent
    (default: its best member)."""
    family: Literal["stack"]
    members: list[str] = Field(min_length=2, max_length=20)
    C: float = Field(1.0, gt=0, le=1e4)
    drop_corr_above: float = Field(0.98, gt=0, le=1.0)
    incumbent: str | None = None

    @model_validator(mode="after")
    def _unique(self):
        if len(set(self.members)) != len(self.members):
            raise ValueError("stack members must be distinct experiment ids")
        return self

    def to_runner(self) -> dict:
        _not_built_unless(self.class_weight == "none", "class_weight for stack")
        r = {"family": "stack", "members": list(self.members), "C": self.C, "drop_corr_above": self.drop_corr_above}
        if self.incumbent:
            r["incumbent"] = self.incumbent
        return r


PairBase = Annotated[Union[TfidfLinearConfig, EmbedLinearConfig, LinearConfig, GBDTConfig, FinetuneTextConfig],
                     Field(discriminator="family")]


class PairwiseConfig(Knobs):
    """Wrapper over a base family for two parallel inputs a, b. difference: one encoder shared by both sides,
    features f(a) - f(b), both orders averaged (antisymmetric). siamese: shared encoder, [f(a), f(b), |f(a)-f(b)|].
    cross: both sides joined into one input. text_repr "stats": text sides through a linear or gbdt base as
    surface statistics (lengths, word shapes, digits, punctuation counts) instead of TF-IDF."""
    family: Literal["pairwise"]
    mode: Literal["difference", "siamese", "cross"] = "difference"
    a: str
    b: str
    base: PairBase
    text_repr: Literal["tfidf", "stats"] = "tfidf"

    @model_validator(mode="after")
    def _sides(self):
        if self.a == self.b:
            raise ValueError("pairwise needs two different columns a and b")
        if self.text_repr == "stats" and self.base.family not in ("linear", "gbdt"):
            raise ValueError("text_repr stats needs base linear or gbdt")
        return self

    def text_needed(self):
        return self.base.family in {"tfidf_linear", "embed_linear", "finetune_text"} or self.text_repr == "stats"

    def gpu(self):
        return self.base.gpu()

    def to_runner(self) -> dict:
        _not_built_unless(not self.base.feature_ops, "feature_ops inside a pairwise base")
        b = self.base.to_runner()
        if b["family"] == "finetune_text":
            # one fine-tuned encoder over the pair: cross = text-pair input, difference = antisymmetric score
            _not_built_unless(self.mode != "siamese", "pairwise siamese over finetune_text (cross or difference)")
            _not_built_unless(self.text_repr != "stats", "text_repr stats over finetune_text")
            b.update(pair=[self.a, self.b], pair_mode=self.mode, seed=self.seed)
            if self.class_weight == "balanced":
                b["class_weight"] = "balanced"
            return b
        if (self.mode == "difference" and b["family"] == "tfidf_linear" and "class_weight" not in b
                and self.class_weight == "none"):
            # the Tier 1 floor runner: same model, kept so floor predictions stay byte-identical
            return {"family": "pair_tfidf", "a": self.a, "b": self.b, "C": b["C"], "word_ngrams": b["word_ngrams"],
                    "char_ngrams": b["char_ngrams"], "max_features": b["max_features"], "seed": self.seed}
        r = {"family": "pairwise", "mode": self.mode, "a": self.a, "b": self.b, "base": b, "seed": self.seed}
        if self.text_repr == "stats":
            r["text_repr"] = "stats"
        if self.class_weight == "balanced":
            r["class_weight"] = "balanced"
        return r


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
            need(cfg.a in text and cfg.b in text, f"pairwise over {cfg.base.family}"
                 + (" with text_repr stats" if cfg.text_repr == "stats" else "") + " needs two text columns")
        else:
            need(cfg.a not in text and cfg.b not in text and cfg.a not in image and cfg.b not in image,
                 f"pairwise over {cfg.base.family} needs two tabular columns (text sides need base tfidf_linear "
                 "or embed_linear)")
        need(cfg.mode != "difference" or spec.n_classes == 2,
             "pairwise difference needs a binary target (swapping sides flips the label); use siamese or cross")
    else:
        need(not cfg.text_needed() or text, f"{cfg.family} needs at least one text column; the task has none")
        need(not cfg.tabular_needed() or tab, f"{cfg.family} needs tabular columns; the task has none")
    need(not cfg.image_needed() or image, f"{cfg.family} needs an image column; the task has none")
    missing = [c for c in cfg.tabular_cols() if c not in feats]
    need(not missing, f"unknown columns in drop_cols: {missing}")
    if cfg.feature_ops:
        need(cfg.family in ("gbdt", "mixed_gbdt", "linear"),
             f"feature_ops need a tabular family (gbdt, mixed_gbdt, linear), not {cfg.family}")
    for op in cfg.feature_ops:
        missing = [c for c in op.columns() if c not in feats]
        need(not missing, f"feature op {op.op} names unknown columns: {missing}")
        bad = [c for c in op.columns() if c in text or c in image]
        need(not bad, f"feature op {op.op} needs tabular columns; text/image columns: {bad}")


def _antisymmetric_pair(profile: dict | None) -> list[str] | None:
    """The pair (a, b) when the profile's structure digest says swapping it flips the label, else None."""
    anti = ((profile or {}).get("structure") or {}).get("antisymmetry") or {}
    pair = anti.get("pair") or []
    return list(pair) if anti.get("antisymmetric") and len(pair) == 2 else None


def _wrap_pair(cfg, spec, profile: dict | None):
    """A plain text encoder (embed_linear, finetune_text) over both sides of an antisymmetric binary pair is
    rewritten into pairwise difference over the same base instead of refused (s77: the planner never retried the
    refused form). Shared knobs move to the wrapper. Returns (cfg, note or None); anything else is unchanged and
    a non-binary target keeps the refusal in _check_pair_order."""
    pair = _antisymmetric_pair(profile)
    text = set(spec.text_cols)
    if (pair is None or cfg.family not in ("embed_linear", "finetune_text") or not text or not text <= set(pair)
            or spec.n_classes != 2):
        return cfg, None
    dump = cfg.model_dump()
    knobs = set(Knobs.model_fields) - {"feature_ops"}
    outer = {k: dump.pop(k) for k in list(dump) if k in knobs}
    dump.pop("feature_ops", None)
    new = parse({"family": "pairwise", "mode": "difference", "a": pair[0], "b": pair[1], "base": dump,
                 **{k: v for k, v in outer.items() if v is not None}})
    _check_data(new, spec)
    return new, (f"{cfg.family} over the antisymmetric pair {pair[0]!r}/{pair[1]!r} rewritten to pairwise "
                 "difference over the same base")


def _check_pair_order(cfg, spec, profile: dict | None) -> None:
    """On an antisymmetric pair (the structure check found the label flips when the two sides swap):
    1. refuse configs that provably cannot tell (a, b) from (b, a): their features are the same after a swap, so
       accuracy is chance on the swapped half of the label signal. Order-free = a TF-IDF bag of n-grams over both
       text sides joined (tfidf_linear when every text column is a pair side, or pairwise cross over tfidf_linear).
    2. refuse the plain text encoders (embed_linear, finetune_text) when every text column is a pair side: they
       read the sides as one joined 'a [SEP] b' input with no built-in antisymmetry and must learn the order from
       the data alone; the same base inside `pairwise` (difference scores both orders) states the structure.
       Pairwise cross over finetune_text stays allowed (the explicit form of the joined input).
    Siamese/difference modes, cross over other bases and tabular configs pass."""
    pair = _antisymmetric_pair(profile)
    if pair is None:
        return
    text = set(spec.text_cols)
    why = None
    if cfg.family == "tfidf_linear" and text and text <= set(pair):
        why = "tfidf_linear joins both pair sides into one bag of n-grams"
    elif (cfg.family == "pairwise" and cfg.mode == "cross" and cfg.base.family == "tfidf_linear"
          and {cfg.a, cfg.b} == set(pair)):
        why = "pairwise cross over tfidf_linear joins both pair sides into one bag of n-grams"
    if why:
        raise MenuRejected("data", f"{why}, so swapping {pair[0]!r} and {pair[1]!r} gives the same features; the "
                                   "structure check found the label flips under that swap (antisymmetric pair). "
                                   "Use pairwise difference or siamese, or an order-aware encoder.")
    if cfg.family in ("embed_linear", "finetune_text") and text and text <= set(pair):
        raise MenuRejected("data", f"{cfg.family} reads {pair[0]!r} and {pair[1]!r} as one joined input with no "
                                   "built-in antisymmetry, but the structure check found the label flips when the "
                                   "sides swap (antisymmetric pair). Put the same base inside pairwise: "
                                   f'{{"family": "pairwise", "mode": "difference", "a": "{pair[0]}", '
                                   f'"b": "{pair[1]}", "base": {{"family": "{cfg.family}", "model": ...}}}}.')


def family_fit(spec, profile: dict | None = None) -> dict[str, str]:
    """Per menu family, whether the task's data can feed it: "ok", "hide" (no column of the kind it needs), or
    "pair_base" (a tabular family on a task without tabular columns but with a text pair: usable only as a
    pairwise base with text_repr stats). Uses each family's own *_needed() methods; pairwise needs two parallel
    inputs from the structure check (or, without a profile, two text columns)."""
    feats = set(spec.feature_cols)
    text = set(spec.text_cols)
    image = {spec.image_col} if spec.image_col else set()
    tab = feats - text - image
    st = (profile or {}).get("structure") or {}
    parallel = st.get("parallel_inputs", st.get("parallel"))
    has_pair = bool(parallel) if parallel is not None else len(text) >= 2
    out: dict[str, str] = {}
    for cls in typing.get_args(typing.get_args(MenuConfig)[0]):
        fam = typing.get_args(cls.model_fields["family"].annotation)[0]
        if fam == "pairwise":
            out[fam] = "ok" if has_pair else "hide"
            continue
        if fam == "stack":
            out[fam] = "ok"
            continue
        c = cls.model_construct()
        if (c.text_needed() and not text) or (c.image_needed() and not image):
            out[fam] = "hide"
        elif c.tabular_needed() and not tab:
            out[fam] = "pair_base" if (has_pair and text and fam in ("linear", "gbdt")) else "hide"
        else:
            out[fam] = "ok"
    return out


def usable_encoders(spec) -> dict[str, list[str]]:
    """Registered encoders with cached weights, by kind, for the modalities the task has."""
    from .encoders import REGISTRY, available
    kinds = (["text"] if spec.text_cols else []) + (["image"] if spec.image_col else [])
    return {k: [m for m, i in REGISTRY.items() if i["kind"] == k and available(m)] for k in kinds}


_STOP_TOKENS = {"and", "the", "for", "less", "than", "more", "out", "not", "with", "per"}


def _name_tokens(s) -> set[str]:
    """Lower-case word tokens of a column name or value: camelCase and non-alphanumerics split; digits kept;
    words shorter than 3 letters and a few connectives dropped."""
    s = re.sub(r"([a-z])([A-Z])", lambda m: m.group(1) + " " + m.group(2), str(s))
    s = re.sub(r"([A-Za-z])([0-9])|([0-9])([A-Za-z])", lambda m: " ".join(g for g in m.groups() if g), s)
    toks = re.split(r"[^0-9a-zA-Z]+", s.lower())
    return {w for w in toks if w and (w.isdigit() or (len(w) >= 3 and w not in _STOP_TOKENS))}


def lookup_candidates(spec, profile: dict | None) -> list[dict]:
    """Categorical columns whose values name other columns (value and column name share a word): each such
    key column is a candidate for match_lookup, whose `table` maps a key value to the column it names. Pure
    header/value structure from the profile (all values of a column of <= 50 levels); no task identity.
    A key qualifies when >= 2 of its values each name a column, and those columns are >= 2 different ones."""
    cols = (profile or {}).get("columns") or {}
    feats = [c for c in spec.feature_cols if c != spec.image_col and c not in set(spec.text_cols)]
    col_toks = {c: _name_tokens(c) for c in feats}
    out = []
    for key in feats:
        info = cols.get(key) or {}
        tops = info.get("top_values") or []
        n = info.get("n_unique") or 0
        if info.get("kind") != "categorical" or not 2 <= n <= 50 or len(tops) < n:
            continue
        table: dict[str, list[str]] = {}
        for tv in tops:
            vt = {w for w in _name_tokens(tv.get("value")) if not w.isdigit()}
            if not vt:
                continue
            best, hits = 0, []
            for c, ct in col_toks.items():
                if c == key:
                    continue
                k = len(vt & ct)
                if k and k > best:
                    best, hits = k, [c]
                elif k and k == best:
                    hits.append(c)
            if hits and len(hits) <= 3:
                table[str(tv.get("value"))] = hits
        if len(table) >= 2 and len({c for v in table.values() for c in v}) >= 2:
            out.append({"key": key, "value_to_columns": table})
    return out


def admissible_hints(spec, profile: dict | None = None) -> dict:
    """Structure-driven notes for the planner prompt: which forms the menu admits on this task's structure and
    which it refuses (the same rules as _check_pair_order), and match_lookup candidates (lookup_candidates).
    Empty when the structure calls for nothing special."""
    out: dict = {}
    lk = lookup_candidates(spec, profile)
    if lk:
        out["lookup_candidates"] = {
            "candidates": lk,
            "note": "the key column's values name other columns; match_lookup(key, table={value: column}) reads, "
                    "per row, the column its key value names (one column per value: pick it where several are "
                    "listed; values left out of table give missing). Give `order` when the read columns share "
                    "ordered levels. Usable in feature_ops of gbdt / linear, with or without other ops."}
    pair = _antisymmetric_pair(profile)
    if pair is None or not spec.text_cols or not set(spec.text_cols) <= set(pair):
        return out
    a, b = pair
    return {**out, "antisymmetric_text_pair": {
        "pair": pair,
        "admitted": [f"pairwise difference or siamese over tfidf_linear, embed_linear (a = {a!r}, b = {b!r})",
                     "pairwise difference or cross over finetune_text",
                     "pairwise difference over linear or gbdt with text_repr stats",
                     "stack of >= 2 finished experiments (members = experiment ids)"],
        "refused": ["tfidf_linear, embed_linear or finetune_text over both sides joined (no pairwise wrapper)",
                    "pairwise cross over tfidf_linear (order-free bag of n-grams)"],
        "note": "pairwise difference over tfidf_linear without class_weight runs as the floor's pair_tfidf runner"}}


def _check_entity_ops(cfg, run_dir: Path | None, data: tuple | None) -> None:
    """Entity ops (entity_key, entity_rate) only when val entities are seen in train (features.ENTITY_MIN_SEEN)."""
    ops = [op for op in cfg.feature_ops if op.op in ("entity_key", "entity_rate")]
    if not ops:
        return
    if data is None and run_dir is not None and (Path(run_dir) / "data" / "train.parquet").exists():
        import pandas as pd
        vp = Path(run_dir) / "data" / "val.parquet"
        data = (pd.read_parquet(Path(run_dir) / "data" / "train.parquet"), pd.read_parquet(vp) if vp.exists() else None)
    if data is None or data[1] is None:
        return  # no validation split to compare with: the folds decide (grouped folds make the op inert)
    from .features import ENTITY_MIN_SEEN, entity_overlap
    for op in ops:
        seen = entity_overlap(data[0], data[1], op.cols)
        if seen < ENTITY_MIN_SEEN:
            raise MenuRejected("data", f"{op.op}({'+'.join(op.cols)}): only {seen:.0%} of val rows have an entity seen "
                                       f"in train (need {ENTITY_MIN_SEEN:.0%}); entity features would be missing at test")


# ----------------------------------------------------------------------------- estimates

def _n_train(spec) -> int:
    return int((spec.n_rows or {}).get("train", 0))


def _tab_list(spec) -> list[str]:
    drop = set(spec.text_cols) | ({spec.image_col} if spec.image_col else set())
    return [c for c in spec.feature_cols if c not in drop]


def _n_tab(spec, encoding: str = "native") -> int:
    n = len(_tab_list(spec))
    return n * (8 if encoding == "onehot" else 1)  # one-hot: assume ~8 levels per column


def _tab_shape(spec, profile: dict | None, encoding: str, cols: list[str] | None = None) -> tuple[int, int]:
    """(numeric columns, native categorical columns) the model sees. Kinds and level counts come from the
    profile when given; without it every tabular column counts as categorical with 8 levels (conservative)."""
    pcols = (profile or {}).get("columns") or {}
    n_num, n_cat, levels = 0, 0, 0
    for c in (cols if cols is not None else _tab_list(spec)):
        info = pcols.get(c) or {}
        if info.get("kind") == "numeric":
            n_num += 1
        else:
            n_cat += 1
            levels += min(int(info.get("n_unique") or 8), 1000) + 1
    if encoding == "onehot":
        return n_num + levels, 0
    if encoding == "ordinal":
        return n_num + n_cat, 0
    return n_num, n_cat


def _text_chars(spec, profile: dict | None, cols: list[str] | None = None) -> float:
    """Characters per row over the text columns: profile median length, else 200 per cell."""
    pcols = (profile or {}).get("columns") or {}
    return float(sum((pcols.get(c) or {}).get("chars_p50") or 200 for c in (cols if cols is not None
                                                                              else spec.text_cols)))


def _gbdt_seconds(b: dict, trees: int, rows: int, n_num: int, n_cat: int) -> float:
    """One fit: trees x (per-tree overhead + per-row cost of numeric and native categorical columns)."""
    c1 = float(b["sec_per_unit"])
    return trees * (float(b.get("sec_per_tree", 0.0)) + c1 * rows * n_num
                    + float(b.get("sec_per_cat_unit", c1)) * rows * n_cat)


def _transformer_shape(params_m: float) -> tuple[int, int]:
    """params ~= 12 L h^2 -> (layers, hidden)."""
    layers = 12 if params_m < 200 else 24 if params_m < 1000 else 32
    return layers, int(math.sqrt(params_m * 1e6 / (12 * layers)))


# Fine-tune text calibration (s75 gpu2 probe, see estimate): activation bytes per token per hidden unit per layer
# at bf16/fp16, and the exponent of the per-parameter time rate in model size relative to the benchmark encoder
# (bigger encoders use the GPU better: e5-large-v2 ran 36 min vs 138 estimated at a size-independent rate;
# -0.35 gives ~61 min, about as conservative as bge-small's 13.7 estimated vs 9.5 measured).
FT_TEXT_ACT_BYTES = 72
FT_TEXT_SIZE_EXP = -0.35
# Fine-tune image calibration (s79 probes, RTX 3070 + 4090, batch 32, 224 px, bf16): peak VRAM DINOv2-B 6.95 GB vs
# 4.39 estimated at 34 B, DINOv2-L 17.34 vs 11.65, ConvNeXt-T 3.43 vs 2.49 -> 68 B (B 6.8, L 18.1, ConvNeXt 3.9 GB).
# ViT (DINOv2) training ran 4.4-13x faster than the benchmark rate predicts (early stopping + better GPU use per
# parameter); its train time is divided by FT_VIT_TIME_DIV, the low end, so the estimate stays an upper bound.
FT_IMAGE_ACT_BYTES = 68
FT_VIT_TIME_DIV = 4.0


def _size_rate_factor(params_m: float, bench: dict) -> float:
    """Per-parameter time rate of a `params_m` encoder relative to the benchmark's reference encoder (<= 1)."""
    from .encoders import REGISTRY
    ref = (REGISTRY.get((bench.get("ref") or {}).get("model")) or {}).get("params_m")
    if not ref or params_m <= float(ref):
        return 1.0
    return (params_m / float(ref)) ** FT_TEXT_SIZE_EXP


def estimate(cfg, spec, hw: dict, profile: dict | None = None) -> dict:
    """Peak VRAM (GB), peak RAM (GB) and minutes for five folds + one refit. Formulas are rough by design; the
    guard only needs to catch configs that are clearly too big. Times come from the day-1 benchmark rates;
    `profile` (profile.json) sharpens them with column kinds, level counts and text lengths."""
    fam = hw.get("families") or {}
    fits = 5 + 1
    rows = max(1, _n_train(spec))
    vram, ram, units, unit_key, seconds = 0.0, 0.0, None, None, None
    c = cfg.base if cfg.family == "pairwise" else cfg
    pairwise = cfg.family == "pairwise"
    pair_factor = 2 if pairwise else 1  # difference trains on both orders; siamese/cross see both sides
    sides = [cfg.a, cfg.b] if pairwise else None
    f = c.family
    stats_sides = pairwise and cfg.text_repr == "stats"
    if stats_sides:
        from .pipelines import TEXT_STATS
    if f in ("gbdt", "mixed_gbdt"):
        n_num, n_cat = _tab_shape(spec, profile, "onehot" if pairwise else c.encoding, sides)
        if stats_sides:
            n_num, n_cat = len(TEXT_STATS), 0
        if pairwise and cfg.mode == "siamese":
            n_num = int(n_num * 1.5)
        if f == "mixed_gbdt":
            n_num += len(spec.text_cols) * c.svd_dims
        feats = n_num + n_cat
        data_gb = rows * pair_factor * max(1, feats) * 4 / 2**30
        ram = 4 * data_gb + 0.5
        vram = (4 * data_gb + 0.5) if c.gpu() else 0.0     # quantised matrix + gradients + histograms
        key = f"gbdt_{c.backend}" + ("_gpu" if c.gpu() else "")
        b = fam.get(key)
        if b and "sec_per_unit" in b:
            seconds = fits * _gbdt_seconds(b, c.n_estimators, rows * pair_factor, n_num, n_cat)
            seconds += float(b.get("first_fit_s", 0.0))
            if f == "mixed_gbdt" and "sec_per_unit" in (fam.get("tfidf_linear") or {}):
                seconds += fits * fam["tfidf_linear"]["sec_per_unit"] * rows * _text_chars(spec, profile)
    elif f == "linear":
        n_num, _ = _tab_shape(spec, profile, c.encoding if not pairwise else "onehot", sides)
        if stats_sides:
            n_num = len(TEXT_STATS)
        ram = rows * pair_factor * max(1, n_num) * 8 * 3 / 2**30 + 0.5
        units, unit_key = rows * pair_factor * max(1, n_num), "linear"
    elif f == "tfidf_linear":
        chars = rows * pair_factor * (_text_chars(spec, profile, [cfg.a]) if pairwise
                                      else _text_chars(spec, profile))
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
        # inference only: fp32 weights + fp16 activations of one batch + CUDA context. The encoder runs once per
        # row (per-row cache shared by the folds and the refit), so time = one pass over every row of every split
        # at the benchmark rate (seconds per row per million parameters at the reference input), then the head.
        params = c.size_m()
        L, h = _transformer_shape(params)
        if f == "embed_linear":
            from .encoders import REGISTRY
            cap = min(c.max_len, int(REGISTRY.get(c.model, {}).get("max_tokens", c.max_len)))  # encoder clamps
            tokens = min(cap, max(8, int(_text_chars(spec, profile, [cfg.a] if pairwise else None) / 4)))
            per_row_units = params * tokens / 128
        else:
            tokens = (c.size // 14) ** 2 + 1
            per_row_units = params * (c.size / 224) ** 2
        acts = c.batch_size * tokens * h * 8 * 2 / 2**30
        from .encoders import REGISTRY as _ENC
        wbytes = 2 if (_ENC.get(c.model) or {}).get("half") else 4          # fp16 weights on CUDA ("half")
        vram = params * 1e6 * wbytes / 2**30 + acts + 0.7
        n_all = sum(int(v) for v in (spec.n_rows or {}).values()) or rows
        sides = 2 if pairwise and cfg.mode != "cross" else 1
        dims = h * (2 if f == "embed_image" else 1)
        ram = n_all * sides * dims * 4 * 3 / 2**30 + 2.0
        b = fam.get(f"embed_{'text' if f == 'embed_linear' else 'image'}")
        if b and "sec_per_unit" in b:
            seconds = float(b["sec_per_unit"]) * n_all * sides * per_row_units + float(b.get("load_s", 0.0))
            seconds += fits * 2e-6 * rows * pair_factor * dims                 # standardise + logistic regression
    elif f in ("finetune_text", "finetune_image"):
        # training: fp32 weights + grads + two Adam moments, activations of one batch. Time: every fit trains
        # epochs x 90% of its rows (inner early-stopping split; early stopping can only shorten it) at the
        # benchmark's train-step rate, then predicts every row once (OOF / val / test, flip-averaged for images).
        params = c.size_m()
        L, h = _transformer_shape(params)
        n_all = sum(int(v) for v in (spec.n_rows or {}).values()) or rows
        if f == "finetune_text":
            from .encoders import REGISTRY
            cap = min(c.max_len, int(REGISTRY.get(c.model, {}).get("max_tokens", c.max_len)))
            side_chars = (_text_chars(spec, profile, [cfg.a]) + _text_chars(spec, profile, [cfg.b]) if pairwise
                          else _text_chars(spec, profile))
            if pairwise and cfg.mode == "difference":
                side_chars /= 2
            tokens = min(cap, max(8, int(side_chars / 4)))                     # typical row: time
            two = pairwise and (cfg.mode == "difference" or (cfg.mode == "cross" and spec.n_classes == 2))
            per_row_units = params * tokens / 128 * (2 if two else 1)            # sym cross: both orders
            ram = 4.0 + n_all * tokens * 8 * 2 / 2**30
            peak_tokens = cap                                                   # longest batch: VRAM
        else:
            tokens = peak_tokens = (c.size // 14) ** 2 + 1
            per_row_units = params * (c.size / 224) ** 2 * 2                  # x2: flip test-time average
            ram = 4.0 + n_all * c.size * c.size * 3 / 2**30                     # decoded uint8 images
        # fp32 weights + grads + two Adam moments (16 B/param); text adds the bf16/fp16 autocast weight copy
        # (2 B/param). Text activations calibrated on the s75 gpu2 probe (e5-large-v2 pair-diff, batch 16, 64
        # tokens, bf16: peak 9.81 GB vs 7.37 estimated with 34 B; bge-small stays over-estimated, 2.0 vs 1.21).
        half = c.precision != "fp32"
        if f == "finetune_text":
            state = params * 1e6 * (18 if half else 16) / 2**30
            act_bytes = FT_TEXT_ACT_BYTES if half else 2 * FT_TEXT_ACT_BYTES
        else:
            state = params * 1e6 * 16 / 2**30
            act_bytes = FT_IMAGE_ACT_BYTES if half else 2 * FT_IMAGE_ACT_BYTES   # per token per hidden unit per layer
        seqs = 2 if pairwise and (cfg.mode == "difference"
                                  or (f == "finetune_text" and cfg.mode == "cross" and spec.n_classes == 2)) else 1
        acts = c.batch_size * seqs * peak_tokens * h * L * act_bytes / 2**30
        vram = state + acts + 0.7
        train_rows = max(1, int(0.9 * rows))
        per_epoch = max(1, math.ceil(train_rows / max(1, c.batch_size)) // c.grad_accum)
        epochs = max(1, min(c.epochs, c.max_steps // per_epoch))
        kind = "text" if f == "finetune_text" else "image"
        bt, bi = fam.get(f"finetune_{kind}") or {}, fam.get(f"embed_{kind}") or {}
        if "sec_per_unit" in bt:
            r_ref = float(bt["sec_per_unit"])                                  # per row per M params
            size_f = _size_rate_factor(params, bt) if kind == "text" else 1.0
            if kind == "text":
                # per sequence, linear in tokens between the 16- and 128-token benchmarks: short rows cost
                # nearly as much as long ones (fixed per-step work), so time does not scale with tokens alone
                r16 = float(bt.get("sec_per_unit_16", r_ref * 16 / 128))
                rate = max(min(r16, r_ref), r16 + (r_ref - r16) * (tokens - 16) / 112)
                train_s = fits * epochs * train_rows * seqs * params * rate * size_f
            else:
                train_s = fits * epochs * train_rows * params * (c.size / 224) ** 2 * r_ref
                from .encoders import REGISTRY
                if (REGISTRY.get(c.model) or {}).get("loader") == "dinov2":
                    train_s /= FT_VIT_TIME_DIV
            seconds = train_s + fits * float(bt.get("load_s", 0.0))
            seconds += float(bi.get("sec_per_unit", r_ref / 3)) * fits * n_all * per_row_units * size_f
    elif f == "tabpfn":
        vram, ram = 2.0 + rows * _n_tab(spec) * 4 * 16 / 2**30, 2.0
    elif f == "stack":
        ram = 0.5
    if seconds is None and units is not None and unit_key in fam and "sec_per_unit" in fam[unit_key]:
        seconds = fam[unit_key]["sec_per_unit"] * units * fits
    minutes = round(seconds / 60, 3) if seconds is not None else None
    return {"vram_gb": round(vram, 3), "ram_gb": round(ram, 3), "minutes": minutes}


FIT_MIN_BATCH = 2


def _fit_batch(cfg, spec, hw: dict, profile: dict | None):
    """A fine-tune whose estimated VRAM is over the guard gets its batch halved and grad_accum doubled (same
    effective batch) until it fits or reaches FIT_MIN_BATCH; anything else comes back unchanged. Returns
    (cfg, note or None). The guard still refuses what does not fit at the smallest batch."""
    ft = cfg.base if cfg.family == "pairwise" else cfg
    if not str(getattr(ft, "family", "")).startswith("finetune") or not hw.get("cuda"):
        return cfg, None
    limit = float(hw.get("vram_guard_gb") or 0.0)
    start = (ft.batch_size, ft.grad_accum)
    while (estimate(cfg, spec, hw, profile)["vram_gb"] > limit and ft.batch_size // 2 >= FIT_MIN_BATCH
           and ft.grad_accum * 2 <= 64):
        ft = ft.model_copy(update={"batch_size": ft.batch_size // 2, "grad_accum": ft.grad_accum * 2})
        cfg = cfg.model_copy(update={"base": ft}) if cfg.family == "pairwise" else ft
    if (ft.batch_size, ft.grad_accum) == start:
        return cfg, None
    return cfg, (f"batch {start[0]}x{start[1]} -> {ft.batch_size}x{ft.grad_accum} "
                 f"(batch x grad_accum) to fit the {limit:.2f} GB VRAM guard")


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


def _check_stack_members(cfg, run_dir: Path | None) -> None:
    """With a run directory, every member (and the incumbent) must be a finished experiment of that run."""
    if run_dir is None:
        return
    ids = list(cfg.members) + ([cfg.incumbent] if cfg.incumbent else [])
    missing = [m for m in ids if not (Path(run_dir) / "exps" / m / "cv.json").exists()
               or not (Path(run_dir) / "exps" / m / "oof.npy").exists()]
    if missing:
        raise MenuRejected("data", f"stack members without a finished experiment in this run: {missing}")


def shared_runner_keys(cfg, runner: dict) -> dict:
    """Shared knobs that reach the runner when not at their default (admit and planner.normalised_keys)."""
    if cfg.threshold == "off":
        runner["threshold"] = "off"
    if cfg.feature_ops:
        runner["feature_ops"] = [op.model_dump(exclude_none=True) for op in cfg.feature_ops]
    if cfg.seed_avg > 1:
        _not_built_unless(cfg.family != "stack", "seed_avg for stack (average its members' seeds instead)")
        _not_built_unless("seed" in runner, f"seed_avg for {cfg.family} (its runner takes no seed)")
        runner["seed_avg"] = int(cfg.seed_avg)
    return runner


def admit(raw: dict, spec, run_dir: Path | None = None, hw: dict | None = None,
          switches: dict | None = None, profile: dict | None = None,
          data: tuple | None = None) -> Admitted:
    """Validate a proposed config end to end; raise MenuRejected / HardwareRefused (logged) or return it.
    `data` = (train, val) frames for the entity-op check; without it they are read from run_dir/data."""
    try:
        cfg = parse(raw)
        _check_switches(cfg, load_switches() if switches is None else switches)
        _check_data(cfg, spec)
        cfg, wrap_note = _wrap_pair(cfg, spec, profile)
        _check_pair_order(cfg, spec, profile)
        hw = load_hardware() if hw is None else hw
        cfg, fit_note = _fit_batch(cfg, spec, hw, profile)
        runner = cfg.to_runner()
        for k in ("name", "hypothesis"):
            if getattr(cfg, k):
                runner[k] = getattr(cfg, k)
        shared_runner_keys(cfg, runner)
        if cfg.feature_ops:
            _check_entity_ops(cfg, run_dir, data)
        if cfg.family == "stack":
            _check_stack_members(cfg, run_dir)
        else:
            from .pipelines import build
            try:
                build(runner, spec)
            except ValueError as e:
                raise MenuRejected("not_built", f"runner refused the config: {e}") from None
        hw = load_hardware() if hw is None else hw
        est = estimate(cfg, spec, hw, profile)
        if fit_note:
            est["batch_fit"] = fit_note
        if wrap_note:
            est["pair_wrap"] = wrap_note
        if cfg.seed_avg > 1 and est.get("minutes") is not None:  # n fits in turn per fold: time x n, memory x 1
            est["minutes"] = round(est["minutes"] * cfg.seed_avg, 3)
        ml = getattr(spec, "multilabel", None)
        if ml and cfg.family != "stack" and est.get("minutes") is not None:  # one-vs-rest: one fit per label
            est["minutes"] = round(est["minutes"] * len(ml["labels"]), 3)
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
