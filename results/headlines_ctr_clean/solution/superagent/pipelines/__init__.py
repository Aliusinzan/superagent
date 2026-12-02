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


SEED_STEP = 1000  # seed_avg copies use seed, seed + 1000, seed + 2000, ...


class SeedAveraged:
    """`seed_avg: n` (menu shared knob): n copies of one config with different seeds, probabilities averaged.
    The copies are fitted one after the other, so peak memory is one copy's during fit."""

    def __init__(self, config: dict, spec):
        self.n = int(config["seed_avg"])
        inner = {k: v for k, v in config.items() if k != "seed_avg"}
        seed = int(inner.get("seed", 42))
        self.configs = []
        for i in range(self.n):
            c = {**inner, "seed": seed + SEED_STEP * i}
            if isinstance(c.get("base"), dict) and "seed" in c["base"]:  # pairwise wrapper: its base model too
                c["base"] = {**c["base"], "seed": c["seed"]}
            self.configs.append(c)
        self.spec = spec
        self.models = [build(c, spec) for c in self.configs]  # validates every copy at build time

    def fit(self, X, y):
        self.models = [build(c, self.spec).fit(X, y) for c in self.configs]
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


def binary_spec(spec):
    """The spec one binary one-vs-rest model sees: classes 0/1, no multilabel block."""
    import dataclasses
    if dataclasses.is_dataclass(spec):
        return dataclasses.replace(spec, classes=[0, 1], positive_label=1, multilabel=None)
    raise TypeError(f"one-vs-rest needs a TaskSpec, got {type(spec).__name__}")


class OneVsRest:
    """Multilabel guard (4.6): one binary copy of the config per single label. The task's classes are label
    sets (task.detect_multilabel); predict_proba scores each label set seen in training as the product of the
    per-label probabilities (labels independent), normalised over the sets. A label constant within a fold
    keeps that constant (no model)."""

    def __init__(self, config: dict, spec):
        from ..task import multilabel_matrix
        self.config, self.spec = config, spec
        self.labels, self.Z = multilabel_matrix(spec.classes, spec.multilabel)
        self.bspec = binary_spec(spec)
        build(config, self.bspec)  # validate now: a bad config raises at build time

    def fit(self, X, y):
        Zy = self.Z[np.asarray(y, dtype=int)]
        self.models = []
        for j in range(Zy.shape[1]):
            yj = Zy[:, j].astype(int)
            self.models.append(float(yj[0]) if yj.min() == yj.max() else build(self.config, self.bspec).fit(X, yj))
        return self

    def label_proba(self, X) -> np.ndarray:
        cols = [np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1] for m in self.models]
        return np.column_stack(cols)

    def predict_proba(self, X) -> np.ndarray:
        P = np.clip(self.label_proba(X), 1e-6, 1 - 1e-6)
        logp = np.log(P) @ self.Z.T + np.log1p(-P) @ (1.0 - self.Z).T
        logp -= logp.max(axis=1, keepdims=True)
        e = np.exp(logp)
        return e / e.sum(axis=1, keepdims=True)


def build(config: dict, spec) -> Any:
    fam = config["family"]
    if getattr(spec, "multilabel", None):  # outermost: every inner wrapper and family sees a binary spec
        return OneVsRest(config, spec)
    if int(config.get("seed_avg", 1)) > 1:
        return SeedAveraged(config, spec)
    if config.get("generated"):  # one gated generated function (codegen.py, 3.2) around a tabular pipeline
        from ..codegen import GeneratedModel
        inner = {k: v for k, v in config.items() if k not in {"generated", "name", "hypothesis", "threshold"}}
        return GeneratedModel(spec, config["generated"], inner)
    if config.get("feature_ops"):  # typed feature ops (features.py) wrap the tabular pipeline, fitted in-fold
        from ..features import FeaturedModel
        inner = {k: v for k, v in config.items() if k not in {"feature_ops", "name", "hypothesis", "threshold"}}
        return FeaturedModel(spec, config["feature_ops"], inner)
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
        if self.encoding != "native":
            return self._transform_dense(X)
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

    def _codes(self, X: pd.DataFrame, c: str) -> np.ndarray:
        known = set(self.cats[c])  # unseen or missing values -> code -1
        vals = X[c].astype(object).where(X[c].notna(), None).map(
            lambda v: str(v) if v is not None and str(v) in known else None)
        return pd.Categorical(vals, categories=self.cats[c]).codes

    def _transform_dense(self, X: pd.DataFrame) -> pd.DataFrame:
        """ordinal / onehot: every output column is float32, so they are written into one preallocated
        (columns x rows) block and wrapped without a copy (same values as the dict form; on 1.6M x 212 the dict
        form held two extra copies, fault case 2)."""
        names: list[str] = []
        for c in self.cols:
            if c in self.cats and self.encoding == "onehot":
                names += [f"{c}=={v}" for v in self.cats[c]] + [f"{c}==<NA>"]
            else:
                names.append(c)
        block = np.empty((len(names), len(X)), dtype=np.float32)
        k = 0
        for c in self.cols:
            if c in self.cats:
                codes = self._codes(X, c)
                if self.encoding == "ordinal":
                    block[k] = np.where(codes < 0, np.nan, codes)
                    k += 1
                else:
                    for j in range(len(self.cats[c])):
                        block[k] = codes == j
                        k += 1
                    block[k] = codes < 0
                    k += 1
            else:
                block[k] = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)
                k += 1
        return pd.DataFrame(block.T, columns=names, index=X.index, copy=False)


class GBDTCore:
    """One gradient-boosting backend behind one parameter set (LightGBM names). Fits a DataFrame (pandas
    categoricals allowed) or a numeric/sparse matrix; returns (n, k) probabilities over all k classes.

    Parameter mapping (documented because the backends do not share semantics):
      LightGBM: as named (the Tier 1 floor; unchanged so floor predictions stay byte-identical).
      XGBoost:  hist trees, grow_policy=lossguide with max_leaves=num_leaves (max_depth unlimited);
                no row-count leaf limit exists, so min_child_weight = min_child_samples / 20 (20 -> XGBoost's
                default 1); native categoricals via enable_categorical; device cuda|cpu. Prediction always
                runs on CPU so a packaged model loads without a GPU.
      CatBoost: symmetric trees, depth = ceil(log2(num_leaves)) clipped to 1..16 (min_child_samples does not
                apply to symmetric trees); subsample < 1 -> Bernoulli bootstrap, = 1 -> no bootstrap;
                colsample_bytree -> rsm (CPU only; GPU refuses colsample < 1); reg_lambda -> l2_leaf_reg;
                pandas categoricals passed as native cat features (missing/unseen -> "<NA>").
    A fold with a single class gets a constant prediction instead of a crash."""

    def __init__(self, k: int, backend: str = "lightgbm", device: str = "cpu", n_estimators: int = 100,
                 learning_rate: float = 0.1, num_leaves: int = 31, min_child_samples: int = 20,
                 subsample: float = 1.0, colsample_bytree: float = 1.0, reg_lambda: float = 0.0, seed: int = 42):
        if backend not in ("lightgbm", "xgboost", "catboost"):
            raise ValueError(f"unknown gbdt backend {backend!r}")
        if device not in ("cpu", "gpu"):
            raise ValueError(f"device must be cpu or gpu, got {device!r}")
        if backend == "lightgbm" and device == "gpu":
            raise ValueError("device=gpu needs backend xgboost or catboost")
        if backend == "catboost" and device == "gpu" and colsample_bytree < 1:
            raise ValueError("CatBoost on GPU does not support colsample_bytree < 1")
        self.k, self.backend, self.device = k, backend, device
        self.p = dict(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
                      min_child_samples=min_child_samples, subsample=subsample, colsample_bytree=colsample_bytree,
                      reg_lambda=reg_lambda, seed=seed)

    def _model(self, n_cls: int):
        p = self.p
        if self.backend == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(
                n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
                min_child_samples=p["min_child_samples"], subsample=p["subsample"],
                subsample_freq=1 if p["subsample"] < 1 else 0, colsample_bytree=p["colsample_bytree"],
                reg_lambda=p["reg_lambda"], random_state=p["seed"], verbose=-1, n_jobs=-1)
        if self.backend == "xgboost":
            import xgboost as xgb
            return xgb.XGBClassifier(
                n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_leaves=p["num_leaves"],
                max_depth=0, grow_policy="lossguide", min_child_weight=p["min_child_samples"] / 20,
                subsample=p["subsample"], colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"],
                tree_method="hist", device="cuda" if self.device == "gpu" else "cpu", enable_categorical=True,
                random_state=p["seed"], n_jobs=-1, verbosity=0)
        import catboost as cb
        kw = dict(iterations=p["n_estimators"], learning_rate=p["learning_rate"],
                  depth=int(min(16, max(1, np.ceil(np.log2(max(2, p["num_leaves"])))))),
                  l2_leaf_reg=p["reg_lambda"], random_seed=p["seed"], verbose=0, allow_writing_files=False,
                  thread_count=-1, task_type="GPU" if self.device == "gpu" else "CPU",
                  loss_function="MultiClass" if n_cls > 2 else "Logloss")
        if p["subsample"] < 1:
            kw.update(bootstrap_type="Bernoulli", subsample=p["subsample"])
        else:
            kw.update(bootstrap_type="No")
        if p["colsample_bytree"] < 1:
            kw["rsm"] = p["colsample_bytree"]
        return cb.CatBoostClassifier(**kw)

    @staticmethod
    def _cat_frame(Z):
        """CatBoost: pandas categoricals -> strings, missing -> '<NA>'; returns (frame, cat column names)."""
        if not isinstance(Z, pd.DataFrame):
            return Z, []
        cats = [c for c in Z.columns if isinstance(Z[c].dtype, pd.CategoricalDtype)]
        if not cats:
            return Z, []
        Z = Z.copy()
        for c in cats:
            Z[c] = Z[c].astype(object).where(Z[c].notna(), "<NA>").astype(str)
        return Z, cats

    @staticmethod
    def _xgb_frame(Z):
        """XGBoost refuses '[', ']' and '<' in feature names: rename columns positionally, dtypes kept."""
        if isinstance(Z, pd.DataFrame):
            Z = Z.set_axis([f"f{i}" for i in range(Z.shape[1])], axis=1)
        return Z

    _LGB_REFUSED = frozenset('",:[]{}')  # LightGBM: "Do not support special JSON characters in feature name"

    def _lgb_frame(self, Z):
        """LightGBM refuses JSON characters in feature names (a one-hot column `col==New York, NY` or a column
        named `a:b`). Such frames are renamed positionally, dtypes kept; frames with clean names pass unchanged,
        so tasks that trained before keep their exact models."""
        if getattr(self, "lgb_renamed", False) and isinstance(Z, pd.DataFrame):
            return Z.set_axis([f"f{i}" for i in range(Z.shape[1])], axis=1)
        return Z

    def fit(self, Z, y, sample_weight=None):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            self.model = None
            return self
        if self.backend == "lightgbm":  # labels as given (floor path unchanged)
            self.lgb_renamed = isinstance(Z, pd.DataFrame) and any(
                set(str(c)) & self._LGB_REFUSED for c in Z.columns)
            self.model = self._model(len(self.classes_))
            self.model.fit(self._lgb_frame(Z), y, sample_weight=sample_weight)
            return self
        yy = np.searchsorted(self.classes_, y)  # XGBoost/CatBoost multiclass needs labels 0..m-1
        self.model = self._model(len(self.classes_))
        if self.backend == "xgboost":
            self.model.fit(self._xgb_frame(Z), yy, sample_weight=sample_weight)
            self.model.set_params(device="cpu")
        else:
            Z, cats = self._cat_frame(Z)
            self.model.fit(Z, yy, cat_features=cats or None, sample_weight=sample_weight)
        return self

    def predict_proba(self, Z):
        n = Z.shape[0]
        if self.model is None:
            out = np.zeros((n, self.k))
            out[:, int(self.classes_[0])] = 1.0
            return out
        if self.backend == "lightgbm":
            return _proba_full(self.model.classes_, self.model.predict_proba(self._lgb_frame(Z)), self.k)
        Z = self._cat_frame(Z)[0] if self.backend == "catboost" else self._xgb_frame(Z)
        return _proba_full(self.classes_, self.model.predict_proba(Z), self.k)


@register("gbdt")
class GBDT:
    """Gradient boosting on the tabular columns (backend lightgbm | xgboost | catboost, device cpu | gpu).
    Floor: LightGBM with native categoricals and library defaults."""

    def __init__(self, spec, backend: str = "lightgbm", device: str = "cpu", n_estimators: int = 100,
                 learning_rate: float = 0.1, num_leaves: int = 31, min_child_samples: int = 20,
                 subsample: float = 1.0, colsample_bytree: float = 1.0, reg_lambda: float = 0.0,
                 class_weight: str | None = None, drop_cols: list[str] | None = None, encoding: str = "native",
                 seed: int = 42):
        self.spec, self.backend, self.encoding = spec, backend, encoding
        self.core_args = dict(backend=backend, device=device, n_estimators=n_estimators, learning_rate=learning_rate,
                              num_leaves=num_leaves, min_child_samples=min_child_samples, subsample=subsample,
                              colsample_bytree=colsample_bytree, reg_lambda=reg_lambda, seed=seed)
        GBDTCore(spec.n_classes, **self.core_args)  # validate now: a bad backend/device raises at build time
        self.class_weight, self.drop_cols = class_weight, drop_cols

    def fit(self, X, y):
        self.enc = _TabularEncoder([c for c in self.spec.feature_cols if c not in self.spec.text_cols], self.drop_cols,
                                   self.encoding).fit(X)
        self.model = GBDTCore(self.spec.n_classes, **self.core_args)
        self.model.fit(self.enc.transform(X), y, sample_weight=class_weights(y, self.class_weight))
        return self

    def predict_proba(self, X):
        Z = self.enc.transform(X)
        if not isinstance(self.model, GBDTCore):  # package pickled before S8: a bare LGBMClassifier
            return _proba_full(self.model.classes_, self.model.predict_proba(Z), self.spec.n_classes)
        return self.model.predict_proba(Z)


def _tabular_cols(spec) -> list[str]:
    drop = set(spec.text_cols) | ({spec.image_col} if spec.image_col else set())
    return [c for c in spec.feature_cols if c not in drop]


def _logreg(C: float, penalty: str = "l2", class_weight: str | None = None, fit_intercept: bool = True,
            seed: int = 42, max_iter: int = 3000, binary: bool = True):
    """Logistic regression (lbfgs). l1 (sklearn >= 1.8 spells it l1_ratio=1): liblinear for binary targets,
    saga for multiclass (liblinear is one-vs-rest only; saga converges slowly, measured 60x slower on S8's
    practice set, so it is kept for the multiclass case only)."""
    from sklearn.linear_model import LogisticRegression
    kw = dict(C=C, max_iter=max_iter, fit_intercept=fit_intercept, random_state=seed,
              class_weight="balanced" if class_weight in ("weights", "balanced") else None)
    if penalty == "l1":
        kw.update(l1_ratio=1.0, solver="liblinear" if binary else "saga")
    elif penalty != "l2":
        raise ValueError(f"penalty must be l1 or l2, got {penalty!r}")
    return LogisticRegression(**kw)


def _scaler(scaling: str, n_rows: int):
    from sklearn.preprocessing import QuantileTransformer, StandardScaler
    if scaling == "standard":
        return StandardScaler()
    if scaling == "quantile":
        return QuantileTransformer(n_quantiles=max(2, min(1000, n_rows)), output_distribution="normal",
                                   subsample=100_000, random_state=0)
    if scaling == "none":
        return None
    raise ValueError(f"scaling must be standard, quantile or none, got {scaling!r}")


LINEAR_FLOAT32_ABOVE_BYTES = 1 << 30  # float64 size of the design matrix above which linear fits in float32


class _DenseNumPrep:
    """Linear's numeric preparation for large float32 design matrices, column by column into one preallocated
    array: numeric columns median-imputed (all-missing -> 0) and optionally standard-scaled (population SD, zero
    SD -> 1), then a missing indicator per numeric column with missing training values (scaled the same way, as
    the scaler after sklearn's imputer does), then the one-hot columns as they are. Same steps and layout as the SimpleImputer(add_indicator) + StandardScaler +
    passthrough ColumnTransformer used for smaller tasks, without its intermediate copies."""

    def __init__(self, num_idx: list[int], oh_idx: list[int], standard: bool):
        self.num_idx, self.oh_idx, self.standard = list(num_idx), list(oh_idx), standard

    def get_params(self, deep: bool = True) -> dict:
        return {"num_idx": self.num_idx, "oh_idx": self.oh_idx, "standard": self.standard}

    def set_params(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        return self

    def fit(self, A, y=None):
        self.med, self.mu, self.sd, self.ind, self.ind_mu, self.ind_sd = [], [], [], [], [], []

        def stats(v):
            if not self.standard:
                return 0.0, 1.0
            sd = float(v.std())
            return float(v.mean()), (sd if sd > 0 else 1.0)
        for i in self.num_idx:
            col = np.asarray(A[:, i], dtype=np.float64)
            nan = np.isnan(col)
            med = 0.0 if nan.all() else float(np.median(col[~nan]))
            if nan.any():
                col = np.where(nan, med, col)
            mu, sd = stats(col)
            self.med.append(med)
            self.mu.append(mu)
            self.sd.append(sd)
            if nan.any():
                mu, sd = stats(nan.astype(np.float64))
                self.ind.append(i)
                self.ind_mu.append(mu)
                self.ind_sd.append(sd)
        return self

    def transform(self, A):
        out = np.empty((A.shape[0], len(self.num_idx) + len(self.ind) + len(self.oh_idx)), np.float32, order="F")
        k = 0
        for i, med, mu, sd in zip(self.num_idx, self.med, self.mu, self.sd):
            col = A[:, i]
            out[:, k] = (np.where(np.isnan(col), med, col) - mu) / sd
            k += 1
        for i, mu, sd in zip(self.ind, self.ind_mu, self.ind_sd):
            out[:, k] = (np.isnan(A[:, i]) - mu) / sd
            k += 1
        for i in self.oh_idx:
            out[:, k] = A[:, i]
            k += 1
        return out

    def fit_transform(self, A, y=None):
        return self.fit(A).transform(A)


@register("linear")
class Linear:
    """Logistic regression on the tabular columns: categoricals one-hot (missing flag per column) or ordinal
    codes, numerics median-imputed with a missing indicator, then standard / quantile / no scaling.
    All of it is fitted inside the fold."""

    def __init__(self, spec, C: float = 1.0, penalty: str = "l2", scaling: str = "standard",
                 encoding: str = "onehot", class_weight: str | None = None, seed: int = 42):
        if encoding not in ("onehot", "ordinal"):
            raise ValueError(f"linear encoding must be onehot or ordinal, got {encoding!r}")
        _logreg(C, penalty)
        _scaler(scaling, 10)
        self.spec, self.C, self.penalty, self.scaling, self.encoding = spec, C, penalty, scaling, encoding
        self.cw, self.seed = class_weight, seed

    def fit(self, X, y):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        self.enc = _TabularEncoder(_tabular_cols(self.spec), encoding=self.encoding).fit(X)
        Z = self.enc.transform(X)
        onehot = {c for c in Z.columns if c not in self.enc.cols}       # one-hot dummies: 0/1, never scaled
        num_idx = [i for i, c in enumerate(Z.columns) if c not in onehot]
        oh_idx = [i for i, c in enumerate(Z.columns) if c in onehot]
        # large design matrices stay float32 end to end, imputed and scaled in place (fault case 2: 1.6M x 212
        # took +13.5 GB in float64 copies); smaller ones keep float64 (results unchanged)
        self.dtype = np.float32 if Z.shape[0] * Z.shape[1] * 8 > LINEAR_FLOAT32_ABOVE_BYTES else np.float64
        big = self.dtype == np.float32
        lr = _logreg(self.C, self.penalty, self.cw, seed=self.seed, binary=self.spec.n_classes == 2)
        if big and self.scaling in ("standard", "none"):
            # sklearn's median imputer + column slicing + indicator stack peaked at +6.8 GB for a 1.3 GB output
            self.model = make_pipeline(_DenseNumPrep(num_idx, oh_idx, self.scaling == "standard"), lr)
        else:
            sc = _scaler(self.scaling, len(X))
            num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                *([sc] if sc is not None else []))
            parts = (([("num", num, num_idx)] if num_idx else [])
                     + ([("onehot", "passthrough", oh_idx)] if oh_idx else []))
            self.model = make_pipeline(ColumnTransformer(parts), lr)
        Z = Z.to_numpy(dtype=self.dtype)
        self.model.fit(Z, y)
        return self

    def predict_proba(self, X):
        Z = self.enc.transform(X).to_numpy(dtype=getattr(self, "dtype", np.float64))  # pickles before S18: float64
        return _proba_full(self.model.classes_, self.model.predict_proba(Z), self.spec.n_classes)


# ----------------------------------------------------------------------------- text

def _join_text(X: pd.DataFrame, cols: list[str]) -> pd.Series:
    if len(cols) == 1:
        return X[cols[0]].fillna("").astype(str)
    return X[cols].fillna("").astype(str).agg(" [SEP] ".join, axis=1)


def _tfidf_union(word_ngrams=(1, 2), char_ngrams=(3, 5), max_features=200_000, min_df=2):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    if not word_ngrams and not char_ngrams:
        raise ValueError("TF-IDF needs word_ngrams or char_ngrams")
    parts = []
    if word_ngrams:
        parts.append(("word", TfidfVectorizer(ngram_range=tuple(word_ngrams), min_df=min_df, sublinear_tf=True,
                                              max_features=max_features, lowercase=True)))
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


TEXT_STATS = ["chars", "words", "mean_word_len", "max_word_len", "unique_word_share", "upper_share",
              "title_word_share", "caps_words", "digits", "number_tokens", "starts_with_digit", "non_ascii_share",
              "q_marks", "excl_marks", "colons", "quotes", "commas", "periods", "dashes", "parens"]


def text_stats(s: pd.Series) -> np.ndarray:
    """Language-agnostic surface statistics of a text column (one row per cell, columns TEXT_STATS)."""
    t = s.fillna("").astype(str)
    words = t.str.split()
    n_words = words.str.len().astype(float)
    wl = words.apply(lambda w: [len(x) for x in w])
    letters = t.str.count(r"[A-Za-z]").astype(float)
    safe = lambda a, b: np.where(b > 0, a / np.maximum(b, 1), 0.0)  # noqa: E731
    cols = [
        t.str.len().astype(float),
        n_words,
        wl.apply(lambda v: float(np.mean(v)) if v else 0.0),
        wl.apply(lambda v: float(max(v)) if v else 0.0),
        safe(words.apply(lambda w: len(set(x.lower() for x in w))).astype(float), n_words),
        safe(t.str.count(r"[A-Z]").astype(float), letters),
        safe(words.apply(lambda w: sum(1 for x in w if x[:1].isupper())).astype(float), n_words),
        words.apply(lambda w: sum(1 for x in w if len(x) > 1 and x.isupper())).astype(float),
        t.str.count(r"\d").astype(float),
        t.str.count(r"\b\d[\d,.]*\b").astype(float),
        t.str.match(r"^\s*\d").astype(float),
        safe(t.str.count(r"[^\x00-\x7f]").astype(float), t.str.len().astype(float)),
        t.str.count(r"\?").astype(float),
        t.str.count(r"!").astype(float),
        t.str.count(r":").astype(float),
        t.str.count(r"[\"“”']").astype(float),
        t.str.count(r",").astype(float),
        t.str.count(r"\.").astype(float),
        t.str.count(r"[-–—]").astype(float),
        t.str.count(r"[()\[\]]").astype(float),
    ]
    return np.column_stack([np.asarray(c, dtype=np.float64) for c in cols])


class _SideEncoder:
    """Encodes one side column into a sparse matrix. kind: text (TF-IDF union), stats (TEXT_STATS of a text
    column, scaled like a numeric), cat (one-hot over the categories seen at fit, or one ordinal-code column),
    num (median-imputed value, scaled, plus a missing flag), embed (frozen text encoder, encoders.py; each
    dimension divided by its standard deviation, never centred, so f(a) - f(b) stays antisymmetric).
    For difference/siamese one encoder is fitted on both sides stacked, so f(a) and f(b) share it."""

    def __init__(self, kind: str, tfidf_args: dict | None = None, onehot: bool = True, scaling: str = "standard",
                 embed_args: dict | None = None):
        self.kind, self.tfidf_args, self.onehot, self.scaling = kind, tfidf_args or {}, onehot, scaling
        self.embed_args = embed_args or {}
        self.encoder_id = self.embed_args.get("model") if kind == "embed" else None

    def _embed(self, s: pd.Series) -> np.ndarray:
        from ..encoders import embed_texts
        a = self.embed_args
        return embed_texts(a["model"], s.fillna("").astype(str).tolist(), a.get("max_len", 256),
                           a.get("batch_size", 64), a.get("device", "auto"))

    def fit(self, s: pd.Series):
        if self.kind == "embed":
            sd = self._embed(s).std(axis=0)
            self.inv_sd = np.where(sd > 1e-8, 1.0 / np.maximum(sd, 1e-8), 0.0)
        elif self.kind == "text":
            self.vec = _tfidf_union(**self.tfidf_args).fit(s.fillna("").astype(str))
        elif self.kind == "stats":
            self.sc = _scaler(self.scaling, len(s))
            if self.sc is not None:
                self.sc.fit(text_stats(s))
        elif self.kind == "cat":
            self.cats = sorted(s.dropna().astype(str).unique().tolist())
            self.index = {v: i for i, v in enumerate(self.cats)}
        else:
            v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
            self.median = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            self.sc = _scaler(self.scaling, len(v))
            if self.sc is not None:
                self.sc.fit(np.where(np.isfinite(v), v, self.median).reshape(-1, 1))
        return self

    def transform(self, s: pd.Series):
        from scipy import sparse
        if self.kind == "embed":
            return sparse.csr_matrix(self._embed(s) * self.inv_sd)
        if self.kind == "text":
            return self.vec.transform(s.fillna("").astype(str)).tocsr()
        if self.kind == "stats":
            x = text_stats(s)
            return sparse.csr_matrix(self.sc.transform(x) if self.sc is not None else x)
        if self.kind == "cat":
            codes = np.array([-1 if pd.isna(v) else self.index.get(str(v), -1) for v in s.astype(object)],
                             dtype=np.int64)
            if not self.onehot:
                return sparse.csr_matrix(codes.astype(np.float64).reshape(-1, 1))
            rows = np.flatnonzero(codes >= 0)
            return sparse.csr_matrix((np.ones(len(rows)), (rows, codes[rows])), shape=(len(codes), len(self.cats)))
        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
        miss = ~np.isfinite(v)
        x = np.where(miss, self.median, v).reshape(-1, 1)
        if self.sc is not None:
            x = self.sc.transform(x)
        return sparse.csr_matrix(np.column_stack([x[:, 0], miss.astype(np.float64)]))


@register("pairwise")
class Pairwise:
    """Two parallel inputs a, b through a base family (tfidf_linear, embed_linear, linear or gbdt). Uses only a, b.
      difference: shared encoder f, features f(a) - f(b); trained on both orders with the label flipped and
                  predicted as (p(a,b) + 1 - p(b,a)) / 2, so p(a,b) = 1 - p(b,a) exactly (binary tasks only).
                  Linear heads have no intercept. Categorical sides are always one-hot here.
      siamese:    shared encoder f, features [f(a), f(b), |f(a) - f(b)|].
      cross:      one input: text sides joined as 'a [SEP] b' through one vectorizer; tabular sides each get
                  their own encoder, side by side.
    Text sides need base tfidf_linear or embed_linear (a frozen text encoder shared by both sides; cross embeds
    'a [SEP] b'); linear/gbdt bases take tabular sides (categorical or numeric), or text
    sides when text_repr="stats" (each side encoded as TEXT_STATS surface statistics: the hand-feature model)."""

    MODES = ("difference", "siamese", "cross")

    def __init__(self, spec, a: str, b: str, base: dict, mode: str = "difference", class_weight: str | None = None,
                 seed: int = 42, text_repr: str = "tfidf"):
        if text_repr not in ("tfidf", "stats"):
            raise ValueError(f"text_repr must be tfidf or stats, got {text_repr!r}")
        if mode not in self.MODES:
            raise ValueError(f"pairwise mode must be one of {self.MODES}, got {mode!r}")
        if a == b:
            raise ValueError("pairwise needs two different columns")
        base = dict(base)
        fam = base.pop("family", None)
        for k in ("name", "hypothesis", "threshold", "seed"):
            base.pop(k, None)
        cw = base.pop("class_weight", None)
        if fam not in ("tfidf_linear", "embed_linear", "linear", "gbdt"):
            raise ValueError(f"pairwise base must be tfidf_linear, embed_linear, linear or gbdt, got {fam!r}")
        text = set(spec.text_cols)
        text_fams = ("tfidf_linear", "embed_linear")
        if text_repr == "stats":
            if fam in text_fams:
                raise ValueError("text_repr stats needs base linear or gbdt")
            if not (a in text and b in text):
                raise ValueError("text_repr stats needs two text columns")
        elif fam in text_fams and not (a in text and b in text):
            raise ValueError(f"pairwise over {fam} needs two text columns")
        elif fam not in text_fams and (a in text or b in text):
            raise ValueError(f"pairwise over {fam} needs tabular columns (text sides need base tfidf_linear "
                             "or text_repr stats)")
        if mode == "difference" and spec.n_classes != 2:
            raise ValueError("pairwise difference mode needs a binary target (swapping sides flips the label)")
        self.spec, self.a, self.b, self.mode, self.fam, self.seed = spec, a, b, mode, fam, seed
        self.text_repr = text_repr
        self.cw = class_weight if class_weight not in (None, "none") else cw
        self.embed_args = {}
        if fam == "embed_linear":
            from ..encoders import info
            self.C = base.pop("C", 1.0)
            self.embed_args = {k: base.pop(k) for k in ("model", "max_len", "batch_size", "device") if k in base}
            if "model" not in self.embed_args or info(self.embed_args["model"])["kind"] != "text":
                raise ValueError("pairwise over embed_linear needs a text encoder `model`")
            self.penalty, self.scaling, self.onehot, self.tfidf_args = "l2", "standard", True, {}
        elif fam == "tfidf_linear":
            self.C = base.pop("C", 4.0)
            self.tfidf_args = {k: base.pop(k) for k in ("word_ngrams", "char_ngrams", "max_features") if k in base}
            self.penalty, self.scaling, self.onehot = "l2", "none", True
        elif fam == "linear":
            self.C, self.penalty = base.pop("C", 1.0), base.pop("penalty", "l2")
            self.scaling = base.pop("scaling", "standard")
            self.onehot = base.pop("encoding", "onehot") == "onehot" or mode == "difference"
            self.tfidf_args = {}
        else:
            if base.pop("drop_cols", None):
                raise ValueError("drop_cols has no meaning inside pairwise (it uses only a and b)")
            enc = base.pop("encoding", "native")
            self.onehot = enc == "onehot" or mode == "difference"
            self.scaling, self.tfidf_args = "none", {}
            self.core_args = {k: base.pop(k) for k in ("backend", "device", "n_estimators", "learning_rate",
                                                       "num_leaves", "min_child_samples", "subsample",
                                                       "colsample_bytree", "reg_lambda") if k in base}
        if base:
            raise ValueError(f"unknown base keys for pairwise over {fam}: {sorted(base)}")
        self._head(True)  # validate head parameters now

    def _head(self, intercept: bool):
        if self.fam == "gbdt":
            return GBDTCore(self.spec.n_classes, seed=self.seed, **self.core_args)
        return _logreg(self.C, self.penalty, fit_intercept=intercept, seed=self.seed,
                       binary=self.spec.n_classes == 2)

    def _kind(self, X, col) -> str:
        if col in self.spec.text_cols:
            if getattr(self, "text_repr", "tfidf") == "stats":
                return "stats"
            return "embed" if self.fam == "embed_linear" else "text"
        return "num" if pd.api.types.is_numeric_dtype(X[col]) else "cat"

    def _new_enc(self, kind):
        return _SideEncoder(kind, self.tfidf_args, self.onehot, self.scaling, getattr(self, "embed_args", None))

    def _features(self, X, fit: bool = False, swap: bool = False):
        from scipy import sparse
        sa, sb = (X[self.b], X[self.a]) if swap else (X[self.a], X[self.b])
        if self.mode == "cross" and self.kind in ("text", "embed"):
            joined = sa.fillna("").astype(str) + " [SEP] " + sb.fillna("").astype(str)
            if fit:
                self.enc = self._new_enc(self.kind).fit(joined)
            return self.enc.transform(joined)
        if self.mode == "cross":
            if fit:
                self.enc = (self._new_enc(self._kind(X, self.a)).fit(sa), self._new_enc(self._kind(X, self.b)).fit(sb))
            return sparse.hstack([self.enc[0].transform(sa), self.enc[1].transform(sb)]).tocsr()
        if fit:
            both = pd.concat([sa, sb], ignore_index=True)
            self.enc = self._new_enc(self.kind).fit(both)
        fa, fb = self.enc.transform(sa), self.enc.transform(sb)
        if self.mode == "difference":
            return (fa - fb).tocsr()
        return sparse.hstack([fa, fb, abs(fa - fb)]).tocsr()

    def fit(self, X, y):
        from scipy import sparse
        y = np.asarray(y)
        ka, kb = self._kind(X, self.a), self._kind(X, self.b)
        if self.mode != "cross" and ka != kb:
            raise ValueError(f"pairwise {self.mode} needs sides of one kind, got {self.a}={ka}, {self.b}={kb}")
        self.kind = ka
        Z = self._features(X, fit=True)
        w = class_weights(y, self.cw)
        if self.mode == "difference":
            Z = sparse.vstack([Z, -Z]).tocsr()
            y = np.concatenate([y, 1 - y])
            w = None if w is None else np.concatenate([w, w])
        self.model = self._head(intercept=self.mode != "difference")
        self.model.fit(Z.astype(np.float32) if self.fam == "gbdt" else Z, y, sample_weight=w)
        return self

    def _proba(self, Z):
        if self.fam == "gbdt":
            return self.model.predict_proba(Z.astype(np.float32))
        return _proba_full(self.model.classes_, self.model.predict_proba(Z), self.spec.n_classes)

    def predict_proba(self, X):
        Z = self._features(X)
        if self.mode != "difference":
            return self._proba(Z)
        p1, p2 = self._proba(Z)[:, 1], self._proba(-Z)[:, 1]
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
    from ..imgread import open_rgb
    try:
        return np.asarray(open_rgb(path).resize((size, size)), dtype=np.float32) / 255.0, True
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


# ----------------------------------------------------------------------------- frozen pretrained encoders (P4)

class _EmbedHead:
    """Standardised frozen-encoder features -> logistic regression (fitted in the fold). The encoder is not
    pickled: only its id and settings; encoders.py loads the weights (solution copy or local cache) on use."""

    def _head_fit(self, Z, y):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.model = make_pipeline(StandardScaler(), _logreg(self.C, class_weight=self.cw, seed=self.seed,
                                                             binary=self.spec.n_classes == 2))
        self.model.fit(Z, y)
        return self

    def _head_proba(self, Z):
        return _proba_full(self.model.classes_, self.model.predict_proba(Z), self.spec.n_classes)


@register("embed_linear")
class EmbedLinear(_EmbedHead):
    """Frozen text encoder over all text columns joined ('a [SEP] b'), pooled and L2-normalised per the
    encoder's registry entry, then standardised logistic regression."""

    def __init__(self, spec, model: str, max_len: int = 256, batch_size: int = 64, C: float = 1.0,
                 class_weight: str | None = None, seed: int = 42, device: str = "auto"):
        from ..encoders import info
        if info(model)["kind"] != "text":
            raise ValueError(f"embed_linear needs a text encoder; {model} is {info(model)['kind']}")
        if not spec.text_cols:
            raise ValueError("embed_linear needs at least one text column")
        self.spec, self.encoder_id, self.max_len, self.batch_size = spec, model, max_len, batch_size
        self.C, self.cw, self.seed, self.device = C, class_weight, seed, device

    def _feats(self, X):
        from ..encoders import embed_texts
        return embed_texts(self.encoder_id, _join_text(X, self.spec.text_cols).tolist(), self.max_len,
                           self.batch_size, self.device)

    def fit(self, X, y):
        return self._head_fit(self._feats(X), y)

    def predict_proba(self, X):
        return self._head_proba(self._feats(X))


@register("embed_image")
class EmbedImage(_EmbedHead):
    """Frozen image encoder (DINOv2: CLS + mean patch token; CLIP: projected image embedding; timm: pooled
    features) on shorter-side-resized, centre-cropped images, then standardised logistic regression.
    The image floor (1.8) is this family with DINOv2-S."""

    def __init__(self, spec, model: str, size: int = 224, batch_size: int = 64, C: float = 1.0,
                 class_weight: str | None = None, seed: int = 42, device: str = "auto"):
        from ..encoders import info
        if info(model)["kind"] != "image":
            raise ValueError(f"embed_image needs an image encoder; {model} is {info(model)['kind']}")
        if not spec.image_col:
            raise ValueError("embed_image needs an image column")
        self.spec, self.encoder_id, self.size, self.batch_size = spec, model, size, batch_size
        self.C, self.cw, self.seed, self.device = C, class_weight, seed, device

    def _feats(self, X):
        from ..encoders import embed_images
        return embed_images(self.encoder_id, X[self.spec.image_col].astype(str).tolist(), self.size,
                            self.batch_size, self.device)

    def fit(self, X, y):
        return self._head_fit(self._feats(X), y)

    def predict_proba(self, X):
        return self._head_proba(self._feats(X))


# ----------------------------------------------------------------------------- fine-tuned pretrained encoders (P4)

from .finetune import FinetuneImage, FinetuneText  # noqa: E402

register("finetune_text")(FinetuneText)
register("finetune_image")(FinetuneImage)
