"""Model pipelines. Every pipeline is a picklable object with
    fit(X: DataFrame, y: int array) -> self
    predict_proba(X: DataFrame) -> (n, K) array
All preprocessing (encoders, vectorizers, scalers) is fitted inside `fit`, i.e. inside the fold.

`build(config, spec)` turns a config dict {"family": ..., ...} into a pipeline. Families here are the
Tier 1 floors; Tier 2 adds more (registered in FAMILIES).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

FAMILIES: dict[str, Callable[..., Any]] = {}


def register(name: str):
    def deco(cls):
        FAMILIES[name] = cls
        return cls
    return deco


def build(config: dict, spec) -> Any:
    fam = config["family"]
    if fam not in FAMILIES:
        raise ValueError(f"unknown family {fam!r}; known: {sorted(FAMILIES)}")
    params = {k: v for k, v in config.items() if k not in {"family", "name", "hypothesis", "threshold"}}
    try:
        return FAMILIES[fam](spec=spec, **params)
    except TypeError as e:  # unknown or misspelled config key: fail loudly, never ignore it
        raise ValueError(f"bad config for family {fam!r}: {e}") from e


def _proba_full(model_classes, proba: np.ndarray, k: int) -> np.ndarray:
    """Expand predict_proba columns to all K classes (a fold may miss a class)."""
    out = np.zeros((proba.shape[0], k))
    out[:, np.asarray(model_classes, dtype=int)] = proba
    return out


def class_weights(y: np.ndarray, mode: str | None) -> np.ndarray | None:
    if mode in (None, "none"):
        return None
    counts = np.bincount(y)
    w = len(y) / (len(counts) * np.maximum(counts, 1))
    return w[y]


# ----------------------------------------------------------------------------- tabular

class _TabularEncoder:
    """Categoricals -> pandas category with categories fixed at fit time; numerics pass through."""

    def __init__(self, cols: list[str], drop: list[str] | None = None, encoding: str = "native"):
        self.cols = [c for c in cols if c not in set(drop or [])]
        self.cats: dict[str, list] = {}
        self.encoding = encoding  # native (pandas category) | ordinal (integer codes) | onehot

    def fit(self, X: pd.DataFrame):
        for c in self.cols:
            s = X[c]
            if not pd.api.types.is_numeric_dtype(s):
                self.cats[c] = sorted(s.dropna().astype(str).unique().tolist())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.cols:
            if c in self.cats:
                known = set(self.cats[c])  # unseen or missing values -> NaN (code -1)
                vals = X[c].astype(object).where(X[c].notna(), None).map(
                    lambda v: str(v) if v is not None and str(v) in known else None)
                cat = pd.Categorical(vals, categories=self.cats[c])
                if self.encoding == "native":
                    out[c] = cat
                elif self.encoding == "ordinal":
                    out[c] = np.where(cat.codes < 0, np.nan, cat.codes).astype("float32")
                else:  # onehot; missing -> all zeros plus an explicit missing flag
                    for j, v in enumerate(self.cats[c]):
                        out[f"{c}=={v}"] = (cat.codes == j).astype("float32")
                    out[f"{c}==<NA>"] = (cat.codes < 0).astype("float32")
            else:
                out[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")
        return pd.DataFrame(out, index=X.index)


@register("gbdt")
class GBDT:
    """LightGBM with native categoricals (floor: library defaults)."""

    def __init__(self, spec, backend: str = "lightgbm", n_estimators: int = 100, learning_rate: float = 0.1,
                 num_leaves: int = 31, min_child_samples: int = 20, subsample: float = 1.0,
                 colsample_bytree: float = 1.0, reg_lambda: float = 0.0, class_weight: str | None = None,
                 drop_cols: list[str] | None = None, encoding: str = "native", seed: int = 42):
        if backend != "lightgbm":  # XGBoost and CatBoost arrive in 2.5 (work queue S8); never ignore the key
            raise ValueError(f"gbdt backend {backend!r} not built yet")
        self.spec, self.backend, self.encoding = spec, backend, encoding
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
                           min_child_samples=min_child_samples, subsample=subsample, subsample_freq=1 if subsample < 1 else 0,
                           colsample_bytree=colsample_bytree, reg_lambda=reg_lambda, random_state=seed, verbose=-1,
                           n_jobs=-1)
        self.class_weight, self.drop_cols = class_weight, drop_cols

    def fit(self, X, y):
        import lightgbm as lgb
        self.enc = _TabularEncoder([c for c in self.spec.feature_cols if c not in self.spec.text_cols], self.drop_cols,
                                   self.encoding).fit(X)
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(self.enc.transform(X), y, sample_weight=class_weights(y, self.class_weight))
        return self

    def predict_proba(self, X):
        return _proba_full(self.model.classes_, self.model.predict_proba(self.enc.transform(X)), self.spec.n_classes)


# ----------------------------------------------------------------------------- text

def _join_text(X: pd.DataFrame, cols: list[str]) -> pd.Series:
    if len(cols) == 1:
        return X[cols[0]].fillna("").astype(str)
    return X[cols].fillna("").astype(str).agg(" [SEP] ".join, axis=1)


def _tfidf_union(word_ngrams=(1, 2), char_ngrams=(3, 5), max_features=200_000, min_df=2):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    parts = [("word", TfidfVectorizer(ngram_range=tuple(word_ngrams), min_df=min_df, sublinear_tf=True,
                                      max_features=max_features, lowercase=True))]
    if char_ngrams:
        parts.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(char_ngrams), min_df=min_df,
                                              sublinear_tf=True, max_features=max_features, lowercase=True)))
    return FeatureUnion(parts)


@register("tfidf_linear")
class TfidfLinear:
    """Word (1-2) + char_wb (3-5) TF-IDF with logistic regression over all text columns joined."""

    def __init__(self, spec, C: float = 4.0, word_ngrams=(1, 2), char_ngrams=(3, 5), max_features: int = 200_000,
                 class_weight: str | None = None, seed: int = 42):
        self.spec, self.C, self.cw, self.seed = spec, C, class_weight, seed
        self.vec_args = dict(word_ngrams=word_ngrams, char_ngrams=char_ngrams, max_features=max_features)

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.vec = _tfidf_union(**self.vec_args)
        Z = self.vec.fit_transform(_join_text(X, self.spec.text_cols))
        self.model = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced" if self.cw in ("weights", "balanced") else None,
                                        random_state=self.seed)
        self.model.fit(Z, y)
        return self

    def predict_proba(self, X):
        Z = self.vec.transform(_join_text(X, self.spec.text_cols))
        return _proba_full(self.model.classes_, self.model.predict_proba(Z), self.spec.n_classes)


@register("pair_tfidf")
class PairTfidf:
    """Antisymmetric pair model: one vectorizer over both sides, features v(A) - v(B), no intercept,
    and predictions averaged over both orders: p = (p(A,B) + 1 - p(B,A)) / 2."""

    def __init__(self, spec, a: str, b: str, C: float = 1.0, word_ngrams=(1, 2), char_ngrams=(3, 5),
                 max_features: int = 200_000, seed: int = 42):
        self.spec, self.a, self.b, self.C, self.seed = spec, a, b, C, seed
        self.vec_args = dict(word_ngrams=word_ngrams, char_ngrams=char_ngrams, max_features=max_features)

    def _diff(self, X, swap=False):
        va = self.vec.transform(X[self.a].fillna("").astype(str))
        vb = self.vec.transform(X[self.b].fillna("").astype(str))
        return vb - va if swap else va - vb

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.vec = _tfidf_union(**self.vec_args)
        self.vec.fit(pd.concat([X[self.a], X[self.b]]).fillna("").astype(str))
        # train on both orders: (A,B,y) and (B,A,1-y) -> exactly antisymmetric decision function
        from scipy.sparse import vstack
        Z = vstack([self._diff(X), self._diff(X, swap=True)])
        yy = np.concatenate([y, 1 - y])
        self.model = LogisticRegression(C=self.C, fit_intercept=False, max_iter=3000, random_state=self.seed)
        self.model.fit(Z, yy)
        return self

    def predict_proba(self, X):
        p1 = self.model.predict_proba(self._diff(X))[:, 1]
        p2 = self.model.predict_proba(self._diff(X, swap=True))[:, 1]
        p = (p1 + 1 - p2) / 2
        return np.column_stack([1 - p, p])


# ----------------------------------------------------------------------------- mixed

@register("mixed_gbdt")
class MixedGBDT:
    """LightGBM on tabular columns plus a TF-IDF -> SVD embedding of each text column (fitted in-fold)."""

    def __init__(self, spec, svd_dims: int = 64, seed: int = 42, **gbdt_kw):
        self.spec, self.svd_dims, self.seed, self.gbdt_kw = spec, svd_dims, seed, gbdt_kw
        GBDT(spec, seed=seed, **gbdt_kw)  # validate keys now: unknown keys raise at build time

    def _text_feats(self, X, fit=False):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        cols = {}
        for c in self.spec.text_cols:
            t = X[c].fillna("").astype(str)
            if fit:
                v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100_000)
                Z = v.fit_transform(t)
                k = max(2, min(self.svd_dims, Z.shape[1] - 1))
                s = TruncatedSVD(k, random_state=self.seed).fit(Z)
                self.text_models[c] = (v, s)
            v, s = self.text_models[c]
            E = s.transform(v.transform(t))
            for j in range(E.shape[1]):
                cols[f"{c}__svd{j}"] = E[:, j].astype("float32")
        return pd.DataFrame(cols, index=X.index)

    def fit(self, X, y):
        self.text_models = {}
        T = self._text_feats(X, fit=True)
        self.gbdt = GBDT(self.spec, seed=self.seed, **self.gbdt_kw)
        self.gbdt.spec = _SpecView(self.spec, extra=list(T.columns))
        self.gbdt.fit(pd.concat([X, T], axis=1), y)
        return self

    def predict_proba(self, X):
        return self.gbdt.predict_proba(pd.concat([X, self._text_feats(X)], axis=1))


class _SpecView:
    """A spec whose feature list includes derived columns (keeps text columns out of the GBDT encoder)."""

    def __init__(self, spec, extra):
        self._s, self.extra = spec, extra

    def __getattr__(self, k):
        return getattr(self._s, k)

    @property
    def feature_cols(self):
        return [c for c in self._s.feature_cols if c not in self._s.text_cols] + self.extra

    @property
    def text_cols(self):
        return []

    def __getstate__(self):
        return {"_s": self._s, "extra": self.extra}

    def __setstate__(self, d):
        self.__dict__.update(d)


# ----------------------------------------------------------------------------- image (no pretrained weights)

def _load_rgb(path: str, size: int):
    from PIL import Image
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0, True
    except Exception:
        return np.zeros((size, size, 3), np.float32), False


@register("image_hist")
class ImageHistLinear:
    """Colour histograms + a coarse grayscale thumbnail + gradient-orientation histogram, then logistic
    regression. Used until pretrained encoders are confirmed allowed. Unreadable images get zero features."""

    def __init__(self, spec, size: int = 64, C: float = 1.0, seed: int = 42):
        self.spec, self.size, self.C, self.seed = spec, size, C, seed

    def _feats(self, X):
        rows = []
        for p in X[self.spec.image_col].astype(str):
            im, _ = _load_rgb(p, self.size)
            hist = np.concatenate([np.histogram(im[..., c], bins=16, range=(0, 1))[0] for c in range(3)]) / im[..., 0].size
            g = im.mean(axis=2)
            thumb = g.reshape(16, self.size // 16, 16, self.size // 16).mean(axis=(1, 3)).ravel()
            gy, gx = np.gradient(g)
            ang, mag = np.arctan2(gy, gx), np.hypot(gx, gy)
            hog = np.histogram(ang, bins=12, range=(-np.pi, np.pi), weights=mag)[0]
            hog = hog / (hog.sum() + 1e-8)
            rows.append(np.concatenate([hist, thumb, hog]))
        return np.asarray(rows, dtype=np.float32)

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=3000, random_state=self.seed))
        self.model.fit(self._feats(X), y)
        return self

    def predict_proba(self, X):
        return _proba_full(self.model.classes_, self.model.predict_proba(self._feats(X)), self.spec.n_classes)


def _load_uint8(paths, size: int) -> np.ndarray:
    """(n, size, size, 3) uint8; unreadable images become black."""
    out = np.zeros((len(paths), size, size, 3), np.uint8)
    for i, p in enumerate(paths):
        im, _ = _load_rgb(str(p), size)
        out[i] = np.round(im * 255).astype(np.uint8)
    return out


def _small_cnn(k: int, width: int, dropout: float):
    import torch.nn as nn

    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.MaxPool2d(2))
    w = width
    return nn.Sequential(block(3, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 8 * w),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(8 * w, k))


@register("image_cnn")
class ImageCNN:
    """Small VGG-style CNN trained from scratch (no pretrained weights): 4 conv blocks, global average pool,
    AdamW + one-cycle schedule, flips and pad-crop augmentation, label smoothing, flip test-time averaging.
    Epochs shrink on large sets so total optimizer steps stay under `max_steps`. Weights are pickled as
    CPU numpy arrays, so a packaged model loads with or without a GPU."""

    def __init__(self, spec, size: int = 96, width: int = 32, epochs: int = 30, max_steps: int = 6000,
                 batch_size: int = 64, grad_accum: int = 1, lr: float = 2e-3, weight_decay: float = 5e-4,
                 dropout: float = 0.3, label_smoothing: float = 0.1, device: str = "auto", seed: int = 42):
        self.spec, self.size, self.width, self.epochs, self.max_steps = spec, size, width, epochs, max_steps
        self.batch_size, self.grad_accum, self.lr, self.wd = batch_size, grad_accum, lr, weight_decay
        self.dropout, self.ls, self.device, self.seed = dropout, label_smoothing, device, seed
        self._net = None

    def _dev(self):
        import torch
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    @staticmethod
    def _to_tensor(a, dev):
        import torch
        t = torch.from_numpy(a).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
        return (t - 0.5) / 0.25

    def fit(self, X, y):
        import torch
        import torch.nn.functional as F
        torch.manual_seed(self.seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        dev = self._dev()
        imgs = _load_uint8(X[self.spec.image_col].astype(str).tolist(), self.size)
        y = np.asarray(y, dtype=np.int64)
        n, k = len(y), self.spec.n_classes
        net = _small_cnn(k, self.width, self.dropout).to(dev)
        bs = max(1, min(self.batch_size, n))
        per_epoch = max(1, n // bs) // self.grad_accum or 1
        epochs = max(3, min(self.epochs, self.max_steps // per_epoch))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=epochs * per_epoch, pct_start=0.2)
        rng = np.random.default_rng(self.seed)
        pad = self.size // 8
        net.train()
        for _ in range(epochs):
            order = rng.permutation(n)
            steps = 0
            for bi, s in enumerate(range(0, per_epoch * self.grad_accum * bs, bs)):
                idx = order[s:s + bs]
                if len(idx) == 0:
                    break
                xb = self._to_tensor(imgs[idx], dev)
                # augmentation, per batch from the numpy RNG (reproducible): flips, pad-and-crop shift
                if rng.random() < 0.5:
                    xb = xb.flip(3)
                if rng.random() < 0.5:
                    xb = xb.flip(2)
                dx, dy = rng.integers(0, 2 * pad + 1, size=2)
                xb = F.pad(xb, (pad, pad, pad, pad), mode="reflect")[:, :, dy:dy + self.size, dx:dx + self.size]
                yb = torch.from_numpy(y[idx]).to(dev)
                loss = F.cross_entropy(net(xb), yb, label_smoothing=self.ls) / self.grad_accum
                loss.backward()
                if (bi + 1) % self.grad_accum == 0:
                    opt.step(); opt.zero_grad(set_to_none=True)
                    if steps < per_epoch:
                        sched.step()
                    steps += 1
        net.eval()
        self._net = net
        self.state = {k_: v.detach().cpu().numpy() for k_, v in net.state_dict().items()}
        self.classes_ = np.arange(k)
        return self

    def _net_for_predict(self):
        import torch
        if self._net is None:
            dev = self._dev()
            net = _small_cnn(self.spec.n_classes, self.width, self.dropout)
            net.load_state_dict({k_: torch.from_numpy(v) for k_, v in self.state.items()})
            self._net = net.to(dev).eval()
        return self._net

    def predict_proba(self, X):
        import torch
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        net = self._net_for_predict()
        dev = next(net.parameters()).device
        imgs = _load_uint8(X[self.spec.image_col].astype(str).tolist(), self.size)
        out = []
        with torch.no_grad():
            for s in range(0, len(imgs), 256):
                xb = self._to_tensor(imgs[s:s + 256], dev)
                p = torch.softmax(net(xb), 1) + torch.softmax(net(xb.flip(3)), 1)
                out.append((p / 2).double().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.spec.n_classes))

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_net"] = None
        return d
