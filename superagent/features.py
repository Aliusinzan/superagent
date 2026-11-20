"""Typed feature operations (module 2.6). Every op is fitted inside the training fold.

Ops (schemas in menu.py; the planner / schema engineer proposes them, nothing here chooses them):
    cross(cols)                      categorical: the joined values of 2-3 columns
    ordinal_map(col, order)          numeric: position of the value in `order` (unknown / missing -> NaN)
    entity_key(cols)                 categorical entity id from 1-16 columns (entities seen once in the
                                     training fold -> missing) plus the entity's training-fold count
    entity_rate(cols, smoothing)     smoothed target rate per entity (binary: P(class 1); multiclass: one
                                     column per class). Training rows get inner out-of-fold rates, so a
                                     row never sees its own label; prediction uses the whole training fold
    match_lookup(key, table, order)  for each row, the value of the column that `table` assigns to the row's
                                     `key` value (e.g. an offer type -> the matching "how often" column);
                                     categorical, plus its position in `order` when given
    rubric(file, cols, attrs)        numeric: the LLM rubric scores (module 4.5, rubric.py) of the row's text,
                                     looked up by a hash of its text columns in a scores file written before
                                     the experiment ran. Label-free, so the whole table can be read in any
                                     fold. Rows the table lacks (test rows during the search) are missing;
                                     after the model lock the packaged predictor adds the test rows' scores
                                     from `solution/model/rubric_scores.parquet` (`set_rubric_scores`).
                                     Not on the planner's menu: only the rubric stage writes it.

`FeaturedModel` wraps any tabular pipeline: fit = fit the ops on the training rows, append their columns,
fit the inner pipeline on the widened frame. Because the executor fits one model per fold, every rate,
key set and count comes from that fold's training rows only.

Entity ops are only admitted when the validation split shares entities with train (`entity_overlap`,
checked by menu.admit); otherwise their values would be missing at test time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NA = "<NA>"
RUBRIC_TEXT_CHARS = 600  # characters per text column in one rubric item
_RUBRIC_EXTERNAL: dict | None = None  # {"index": {key: row}, "scores": (n, attrs)} set by the packaged predictor
ENTITY_MIN_SEEN = 0.5   # share of val rows whose entity appears in train, below which entity ops are refused
INNER_FOLDS = 5


def _norm_value(v) -> str:
    """One string per value; 1, 1.0 and "1" agree; missing -> NA."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA or v is pd.NaT:
        return NA
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    if isinstance(v, (bool, np.bool_)):
        return str(int(v))
    return str(v)


def _norm(s: pd.Series) -> pd.Series:
    return s.astype(object).map(_norm_value)


def _key(X: pd.DataFrame, cols: list[str]) -> pd.Series:
    if len(cols) == 1:
        return _norm(X[cols[0]])
    parts = [_norm(X[c]) for c in cols]
    out = parts[0]
    for p in parts[1:]:
        out = out + "|" + p
    return out


def _op_name(op: dict) -> str:
    kind = op["op"]
    if kind in ("cross", "entity_key", "entity_rate"):
        return f"{kind}({'+'.join(op['cols'])})"
    if kind == "ordinal_map":
        return f"ordinal_map({op['col']})"
    if kind == "match_lookup":
        return f"match_lookup({op['key']})"
    if kind == "rubric":
        return "rubric"
    raise ValueError(f"unknown feature op {kind!r}")


def rubric_items(X: pd.DataFrame, cols: list[str]) -> list[str]:
    """One annotation item per row: the text column alone, or `name: text` lines for several text columns."""
    def cell(v) -> str:
        return "" if _norm_value(v) == NA else str(v)[:RUBRIC_TEXT_CHARS]
    if len(cols) == 1:
        return [cell(v) for v in X[cols[0]].tolist()]
    parts = [[f"{c}: {cell(v)}" for v in X[c].tolist()] for c in cols]
    return ["\n".join(t) for t in zip(*parts)]


def rubric_key(item: str) -> str:
    import hashlib
    return hashlib.sha1(item.encode("utf-8")).hexdigest()[:20]


def rubric_keys(X: pd.DataFrame, cols: list[str]) -> list[str]:
    return [rubric_key(t) for t in rubric_items(X, cols)]


def load_rubric_table(path) -> dict:
    """{"index": {key: row}, "scores": float32 (n, attrs)} from a scores parquet (column `key` + a1..aK)."""
    df = pd.read_parquet(path)
    cols = [c for c in df.columns if c != "key"]
    return {"index": {k: i for i, k in enumerate(df["key"].astype(str))},
            "scores": df[cols].to_numpy(dtype="float32")}


def set_rubric_scores(path=None) -> None:
    """The packaged predictor's test-row scores (None clears them)."""
    global _RUBRIC_EXTERNAL
    _RUBRIC_EXTERNAL = load_rubric_table(path) if path is not None else None


def _rubric_lookup(keys: list[str], table: dict, attrs: int) -> np.ndarray:
    """Scores per key: the op's own table first, then the predictor's test-row table; missing -> NaN."""
    out = np.full((len(keys), attrs), np.nan, dtype="float32")
    for src in (table, _RUBRIC_EXTERNAL):
        if not src:
            continue
        idx, sc = src["index"], src["scores"]
        for i, k in enumerate(keys):
            j = idx.get(k)
            if j is not None and np.isnan(out[i]).all():
                out[i] = sc[j][:attrs]
    return out


def entity_overlap(train: pd.DataFrame, other: pd.DataFrame, cols: list[str]) -> float:
    """Share of `other` rows whose entity key (all of `cols`) appears in `train`."""
    seen = set(_key(train, cols))
    return float(_key(other, cols).isin(seen).mean()) if len(other) else 0.0


class FeatureOps:
    """Fit a list of op dicts on training rows; transform any frame into the new columns only."""

    def __init__(self, ops: list[dict], n_classes: int, seed: int = 42):
        self.ops = [dict(o) for o in ops]
        self.k, self.seed = n_classes, seed
        for o in self.ops:
            _op_name(o)  # unknown op -> raises now
            if o["op"] == "match_lookup" and not o.get("table"):
                raise ValueError("match_lookup needs a non-empty table {key value: column}")
            if o["op"] == "rubric" and not (o.get("file") and o.get("cols") and int(o.get("attrs", 0)) > 0):
                raise ValueError("rubric needs a scores file, text columns and attrs > 0")
        self.state: list[dict] = []
        self.kinds: dict[str, str] = {}   # new column -> "categorical" | "numeric"

    @property
    def columns(self) -> list[str]:
        return list(self.kinds)

    # ------------------------------------------------------------------ fit
    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        self.state, self.kinds, out = [], {}, {}
        y = np.asarray(y, dtype=int)
        for o in self.ops:
            st: dict = {}
            name = _op_name(o)
            kind = o["op"]
            if kind == "cross":
                out[name] = _key(X, o["cols"])
                self.kinds[name] = "categorical"
            elif kind == "ordinal_map":
                st["pos"] = {_norm_value(v): i for i, v in enumerate(o["order"])}
                out[name] = self._ordinal(X[o["col"]], st["pos"])
                self.kinds[name] = "numeric"
            elif kind == "entity_key":
                key = _key(X, o["cols"])
                counts = key.value_counts()
                st["counts"] = counts.to_dict()
                st["known"] = set(counts.index[counts >= 2])
                out[name] = key.where(key.isin(st["known"]), None)
                out[f"{name}#n"] = key.map(st["counts"]).astype("float32")
                self.kinds[name], self.kinds[f"{name}#n"] = "categorical", "numeric"
            elif kind == "entity_rate":
                key = _key(X, o["cols"])
                sm = float(o.get("smoothing", 10.0))
                st["prior"] = np.bincount(y, minlength=self.k) / max(1, len(y))
                st["table"] = self._rate_table(key, y, st["prior"], sm)
                oof = self._inner_oof(key, y, st["prior"], sm)
                for j, c in enumerate(self._rate_cols(name)):
                    out[c] = oof[:, j].astype("float32")
                    self.kinds[c] = "numeric"
            elif kind == "match_lookup":
                st["table"] = {_norm_value(k): v for k, v in o["table"].items()}
                vals = self._lookup(X, o["key"], st["table"])
                out[name] = vals
                self.kinds[name] = "categorical"
                if o.get("order"):
                    st["pos"] = {_norm_value(v): i for i, v in enumerate(o["order"])}
                    out[f"{name}#ord"] = self._ordinal(vals, st["pos"])
                    self.kinds[f"{name}#ord"] = "numeric"
            elif kind == "rubric":
                st["table"] = load_rubric_table(o["file"])
                R = _rubric_lookup(rubric_keys(X, o["cols"]), st["table"], int(o["attrs"]))
                for j in range(int(o["attrs"])):
                    out[f"rubric#a{j + 1}"] = R[:, j]
                    self.kinds[f"rubric#a{j + 1}"] = "numeric"
            self.state.append(st)
        return self._frame(out, X.index)

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    # ------------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for o, st in zip(self.ops, self.state):
            name = _op_name(o)
            kind = o["op"]
            if kind == "cross":
                out[name] = _key(X, o["cols"])
            elif kind == "ordinal_map":
                out[name] = self._ordinal(X[o["col"]], st["pos"])
            elif kind == "entity_key":
                key = _key(X, o["cols"])
                out[name] = key.where(key.isin(st["known"]), None)
                out[f"{name}#n"] = key.map(st["counts"]).fillna(0).astype("float32")
            elif kind == "entity_rate":
                key = _key(X, o["cols"])
                R = self._apply_rates(key, st["table"], st["prior"])
                for j, c in enumerate(self._rate_cols(name)):
                    out[c] = R[:, j].astype("float32")
            elif kind == "match_lookup":
                vals = self._lookup(X, o["key"], st["table"])
                out[name] = vals
                if "pos" in st:
                    out[f"{name}#ord"] = self._ordinal(vals, st["pos"])
            elif kind == "rubric":
                R = _rubric_lookup(rubric_keys(X, o["cols"]), st["table"], int(o["attrs"]))
                for j in range(int(o["attrs"])):
                    out[f"rubric#a{j + 1}"] = R[:, j]
        return self._frame(out, X.index)

    # ------------------------------------------------------------------ helpers
    def _frame(self, out: dict, index) -> pd.DataFrame:
        df = pd.DataFrame(out, index=index)
        for c, kind in self.kinds.items():
            if kind == "categorical":
                df[c] = df[c].astype(object).where(df[c].notna() & (df[c] != NA), None)
        return df[list(self.kinds)]

    @staticmethod
    def _ordinal(s: pd.Series, pos: dict) -> pd.Series:
        return _norm(s).map(pos).astype("float32")

    @staticmethod
    def _lookup(X: pd.DataFrame, key_col: str, table: dict) -> pd.Series:
        key = _norm(X[key_col])
        vals = pd.Series([None] * len(X), index=X.index, dtype=object)
        for kv, col in table.items():
            m = (key == kv).to_numpy()
            if m.any():
                vals[m] = _norm(X.loc[m, col]).to_numpy()
        return vals

    def _rate_cols(self, name: str) -> list[str]:
        return [f"{name}#p1"] if self.k == 2 else [f"{name}#p{j}" for j in range(self.k)]

    def _rate_table(self, key: pd.Series, y: np.ndarray, prior: np.ndarray, sm: float) -> dict:
        onehot = np.eye(self.k)[y]
        df = pd.DataFrame(onehot, index=key.index).groupby(key.to_numpy()).agg(["sum", "count"])
        sums = np.stack([df[(j, "sum")].to_numpy() for j in range(self.k)], axis=1)
        n = df[(0, "count")].to_numpy()[:, None]
        rates = (sums + sm * prior) / (n + sm) if sm > 0 else sums / np.maximum(n, 1)
        return dict(zip(df.index, rates))

    def _apply_rates(self, key: pd.Series, table: dict, prior: np.ndarray) -> np.ndarray:
        R = np.array([table.get(v, prior) for v in key.to_numpy()]) if len(key) else np.zeros((0, self.k))
        return R[:, 1:2] if self.k == 2 else R

    def _inner_oof(self, key: pd.Series, y: np.ndarray, prior: np.ndarray, sm: float) -> np.ndarray:
        from sklearn.model_selection import KFold, StratifiedKFold
        width = 1 if self.k == 2 else self.k
        out = np.zeros((len(y), width))
        n_splits = min(INNER_FOLDS, len(y))
        if n_splits < 2:
            return self._apply_rates(key, {}, prior)
        counts = np.bincount(y, minlength=self.k)
        strat = counts[counts > 0].min() >= n_splits
        cv = (StratifiedKFold if strat else KFold)(n_splits, shuffle=True, random_state=self.seed)
        for tr, va in cv.split(np.zeros(len(y)), y):
            p = np.bincount(y[tr], minlength=self.k) / len(tr)
            table = self._rate_table(key.iloc[tr], y[tr], p, sm)
            out[va] = self._apply_rates(key.iloc[va], table, p)
        return out


class _OpsSpecView:
    """A spec whose feature list includes the op columns (text and image columns unchanged)."""

    def __init__(self, spec, extra: list[str]):
        self._s, self.extra = spec, list(extra)

    def __getattr__(self, k):
        if k in ("_s", "extra"):
            raise AttributeError(k)
        return getattr(self._s, k)

    @property
    def feature_cols(self):
        return list(self._s.feature_cols) + self.extra

    def __getstate__(self):
        return {"_s": self._s, "extra": self.extra}

    def __setstate__(self, d):
        self.__dict__.update(d)


TABULAR_FAMILIES = ("gbdt", "mixed_gbdt", "linear")


class FeaturedModel:
    """Any tabular pipeline behind a set of feature ops fitted in the same fold."""

    def __init__(self, spec, feature_ops: list[dict], inner: dict):
        from .pipelines import build
        if inner.get("family") not in TABULAR_FAMILIES:
            raise ValueError(f"feature_ops need a tabular family {TABULAR_FAMILIES}, got {inner.get('family')!r}")
        self.spec, self.inner = spec, dict(inner)
        self.ops = FeatureOps(feature_ops, spec.n_classes, seed=int(inner.get("seed", 42)))
        build(self.inner, spec)  # validate the inner config now

    def fit(self, X, y):
        from .pipelines import build
        T = self.ops.fit_transform(X, y)
        self.model = build(self.inner, _OpsSpecView(self.spec, self.ops.columns))
        self.model.fit(pd.concat([X, T], axis=1), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(pd.concat([X, self.ops.transform(X)], axis=1))
