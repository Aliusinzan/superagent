"""Structure detectors (module 1.6, first five). Pure statistics, no task identity.

1. parallel inputs      - two columns of the same kind with similar distributions (a pair task)
2. antisymmetry         - for a pair with a binary, balanced target: swapping A/B should flip the label
3. recurring entities   - values reused across rows; connected components give groups; overlap with val
4. constants/complements- constant columns, and binary columns that are exact complements
5. missing-as-signal    - missingness whose target rate differs significantly from the rest

Output is a JSON-able dict written to run/structure.json.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .task import TARGET_COL, LoadedTask


def _norm_text(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def _vocab(s: pd.Series, n: int = 3000) -> set[str]:
    words = Counter()
    for t in s.head(n):
        words.update(re.findall(r"[a-z0-9']+", t))
    return {w for w, _ in words.most_common(2000)}


def detect_parallel(lt: LoadedTask) -> list[dict]:
    tr = lt.train
    out = []
    text = lt.spec.text_cols
    for i in range(len(text)):
        for j in range(i + 1, len(text)):
            a, b = _norm_text(tr[text[i]]), _norm_text(tr[text[j]])
            la, lb = a.str.len(), b.str.len()
            ks = stats.ks_2samp(la, lb).statistic
            va, vb = _vocab(a), _vocab(b)
            jac = len(va & vb) / max(1, len(va | vb))
            if ks < 0.1 and jac > 0.5:
                out.append({"a": text[i], "b": text[j], "kind": "text", "length_ks": round(float(ks), 4),
                            "vocab_jaccard": round(jac, 3)})
    # numeric/categorical twins: same dtype family and same value set
    others = [c for c in lt.spec.feature_cols if c not in text and c != lt.spec.image_col]
    for i in range(len(others)):
        for j in range(i + 1, len(others)):
            x, y = tr[others[i]], tr[others[j]]
            if x.nunique() < 3 or y.nunique() < 3:
                continue
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                ks = stats.ks_2samp(x.dropna(), y.dropna()).statistic
                if ks < 0.05 and not np.allclose(x.fillna(0).to_numpy(), y.fillna(0).to_numpy()):
                    out.append({"a": others[i], "b": others[j], "kind": "numeric", "ks": round(float(ks), 4)})
            elif not pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_numeric_dtype(y):
                sx, sy = set(x.dropna().unique()), set(y.dropna().unique())
                if len(sx & sy) / max(1, len(sx | sy)) > 0.9 and len(sx) > 5:
                    out.append({"a": others[i], "b": others[j], "kind": "categorical"})
    return out


def detect_antisymmetry(lt: LoadedTask, pairs: list[dict]) -> dict | None:
    if not pairs or lt.spec.n_classes != 2:
        return None
    share = float(lt.train[TARGET_COL].mean())
    p = pairs[0]
    # exact swapped duplicates are direct evidence: (A,B,y) and (B,A,1-y)
    tr = lt.train
    a, b = _norm_text(tr[p["a"]]) if p["kind"] == "text" else tr[p["a"]].astype(str), \
        _norm_text(tr[p["b"]]) if p["kind"] == "text" else tr[p["b"]].astype(str)
    key = dict(zip(zip(a, b), tr[TARGET_COL]))
    swapped = [(k, v) for k, v in key.items() if k[0] != k[1] and (k[1], k[0]) in key]  # self-pairs cannot flip
    flips = sum(1 for k, v in swapped if key[(k[1], k[0])] != v)
    balanced = abs(share - 0.5) < 0.1
    return {"pair": [p["a"], p["b"]], "positive_share": round(share, 4), "balanced": balanced,
            "swapped_rows": len(swapped), "swapped_flip_rate": round(flips / len(swapped), 3) if swapped else None,
            "antisymmetric": bool(balanced and (not swapped or flips / len(swapped) >= 0.8))}


def _components(edges_a: np.ndarray, edges_b: np.ndarray) -> np.ndarray:
    """Union-find over entity ids; row i links entity a[i] and b[i]. Returns a component id per row."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for x, y in zip(edges_a, edges_b):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
    return np.array([find(x) for x in edges_a])


def _row_keys(df: pd.DataFrame) -> pd.Series:
    """One hashable key per row; missing values become a fixed token."""
    return pd.util.hash_pandas_object(df.astype(object).where(df.notna(), "<NA>").astype(str), index=False)


def _file_digest(path) -> str:
    try:
        return hashlib.blake2b(Path(path).read_bytes(), digest_size=16).hexdigest()
    except OSError:
        return f"<unreadable:{path}>"  # unreadable files never collide with each other


def _dedup_frame(df: pd.DataFrame, spec) -> pd.DataFrame:
    """Columns that define 'the same row': features, with an image path replaced by its file-content hash."""
    out = df[[c for c in spec.feature_cols if c != spec.image_col]].copy()
    if spec.image_col:
        out["__image_digest__"] = [_file_digest(p) for p in df[spec.image_col]]
    return out


def detect_entities(lt: LoadedTask, pairs: list[dict]) -> dict:
    """Recurring entities and how much val shares with train."""
    tr, va = lt.train, lt.val
    res: dict = {"candidates": []}
    # pair components: rows sharing any member belong to the same group
    if pairs and pairs[0]["kind"] == "text":
        ca, cb = pairs[0]["a"], pairs[0]["b"]
        ta, tb = _norm_text(tr[ca]).to_numpy(), _norm_text(tr[cb]).to_numpy()
        comp = _components(ta, tb)
        counts = Counter(np.concatenate([ta, tb]))
        recurring = sum(1 for v in counts.values() if v > 1)
        overlap = None
        if va is not None:
            seen = set(ta) | set(tb)
            vrows = [(x in seen) or (y in seen) for x, y in zip(_norm_text(va[ca]), _norm_text(va[cb]))]
            overlap = float(np.mean(vrows))
        _, comp_ids = np.unique(comp, return_inverse=True)
        res["candidates"].append({
            "kind": "pair_components", "columns": [ca, cb], "n_groups": int(comp_ids.max() + 1),
            "recurring_values": recurring, "largest_group": int(np.bincount(comp_ids).max()),
            "val_row_overlap": None if overlap is None else round(overlap, 4)})
        largest_share = float(np.bincount(comp_ids).max()) / len(comp_ids)
        if largest_share <= 0.2:
            res["groups"] = comp_ids.tolist()
            res["group_source"] = "pair_components"
        else:  # one giant component: group by the first member instead (partial leakage via the second)
            _, first_ids = np.unique(ta, return_inverse=True)
            res["groups"] = first_ids.tolist()
            res["group_source"] = "pair_first_member"
            res["note"] = (f"largest pair component holds {largest_share:.0%} of rows; grouped by first member, "
                           "second-member entities may still recur across folds")
    # single high-cardinality columns that repeat (ids, users, texts)
    for c in lt.spec.feature_cols:
        s = tr[c]
        if c == lt.spec.image_col:
            continue
        nun = s.nunique()
        if len(s) * 0.05 < nun < len(s) * 0.95:
            vc = s.value_counts()
            if (vc > 1).sum() > 0.05 * nun and not pd.api.types.is_float_dtype(s):
                overlap = None
                if va is not None and c in va:
                    overlap = float(va[c].isin(set(s.dropna())).mean())
                res["candidates"].append({"kind": "column", "columns": [c], "n_groups": int(nun),
                                          "val_row_overlap": None if overlap is None else round(overlap, 4)})
    # full-row duplicates (entities shared when the same profile reappears); an image counts by its file content
    key = _row_keys(_dedup_frame(tr, lt.spec))
    res["duplicate_feature_rows"] = int(key.duplicated().sum())
    if va is not None:
        vkey = _row_keys(_dedup_frame(va, lt.spec))
        res["val_rows_seen_in_train"] = round(float(vkey.isin(set(key)).mean()), 4)
        # conflicting duplicates: same features, different labels (a noise-floor estimate)
    g = pd.DataFrame({"k": key, "y": tr[TARGET_COL]}).groupby("k")["y"].nunique()
    res["conflicting_groups"] = int((g > 1).sum())
    return res


def detect_constants(lt: LoadedTask) -> dict:
    tr = lt.train
    feats = [c for c in lt.spec.feature_cols if c != lt.spec.image_col]
    const = [c for c in feats if tr[c].nunique(dropna=False) <= 1]
    binary = [c for c in feats if c not in const and tr[c].dropna().nunique() == 2 and pd.api.types.is_numeric_dtype(tr[c])]
    comp = []
    for i in range(len(binary)):
        for j in range(i + 1, len(binary)):
            x, y = tr[binary[i]], tr[binary[j]]
            if x.notna().all() and y.notna().all() and set(x.unique()) == set(y.unique()) == {0, 1} and (x + y == 1).all():
                comp.append([binary[i], binary[j]])
    # nested binaries: x=1 implies y=1 (e.g. at-least-5 / at-least-15 / at-least-25 minutes)
    nested = []
    for i in range(len(binary)):
        for j in range(len(binary)):
            if i != j:
                x, y = tr[binary[i]], tr[binary[j]]
                if set(x.dropna().unique()) == set(y.dropna().unique()) == {0, 1} and ((x == 1) <= (y == 1)).all() and (x != y).any():
                    nested.append([binary[i], binary[j]])
    return {"constant": const, "complementary": comp, "nested": nested}


def detect_missing_signal(lt: LoadedTask) -> list[dict]:
    tr = lt.train
    out = []
    for c in lt.spec.feature_cols:
        m = tr[c].isna()
        if 0 < m.sum() < len(tr):
            tab = pd.crosstab(m, tr[TARGET_COL])
            p = stats.chi2_contingency(tab)[1] if tab.shape[0] == 2 and tab.shape[1] > 1 else 1.0
            out.append({"column": c, "missing": int(m.sum()), "missing_frac": round(float(m.mean()), 4),
                        "p_value": float(p), "signal": bool(p < 0.05)})
    return out


def detect_structure(lt: LoadedTask) -> dict:
    pairs = detect_parallel(lt)
    return {
        "parallel": pairs,
        "antisymmetry": detect_antisymmetry(lt, pairs),
        "entities": detect_entities(lt, pairs),
        "constants": detect_constants(lt),
        "missing": detect_missing_signal(lt),
    }
