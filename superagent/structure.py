"""Structure detectors (module 1.6, first five). Pure statistics, no task identity.

1. parallel inputs      - two columns of the same kind with similar distributions (a pair task)
2. antisymmetry         - for a pair with a binary, balanced target: swapping A/B should flip the label
3. recurring entities   - values reused across rows; connected components give groups; overlap with val
4. constants/complements- constant columns, and binary columns that are exact complements
5. missing-as-signal    - missingness whose target rate differs significantly from the rest

Module 2.7 adds (each adds an option for the planner, none removes one):
6. ordinal categories   - text levels that each carry a number (ranges, "less1", "50plus", "7AM") -> an order
7. nested binaries      - 0/1 columns where x=1 implies y=1, merged into chains (an ordinal count)
8. conflicting dups     - identical features with different labels -> a noise-floor error estimate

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
    others = [c for c in lt.spec.feature_cols if c not in text and c != lt.spec.image_col]
    return out + _tabular_twins(tr, others)


TWIN_SAMPLE_ROWS = 50_000   # rows compared per column; smaller tasks use every row (results unchanged)
_KS_GRID = 257              # ECDF points of the cheap pre-check (a lower bound of the KS statistic)


def _tabular_twins(tr: pd.DataFrame, cols: list[str]) -> list[dict]:
    """Numeric / categorical twins: two columns with the same distribution (numeric, KS < 0.05, not identical)
    or the same value set (categorical, Jaccard > 0.9, > 5 values). Reported only as a MUTUAL UNIQUE match:
    a column with several look-alikes (e.g. many i.i.d. features of one wide table) is ambiguous, not one side of
    a pair. One row sample and one sort per column, a grid pre-check before the exact test: linear in columns
    for typical tables instead of a full-column test for every pair (fault case 2: 200 columns)."""
    if len(cols) < 2:
        return []
    sample = tr[cols] if len(tr) <= TWIN_SAMPLE_ROWS else tr[cols].sample(TWIN_SAMPLE_ROWS, random_state=0)
    num, cat = {}, {}
    for c in cols:
        s = sample[c]
        if s.nunique() < 3:
            continue
        if pd.api.types.is_numeric_dtype(s):
            v = np.sort(s.dropna().to_numpy(dtype=np.float64))
            if len(v):
                num[c] = v
        else:
            cat[c] = set(s.dropna().unique())
    cand: dict[tuple[str, str], dict] = {}
    names = list(num)
    if len(names) > 1:  # pre-check: ECDFs compared on a shared grid of each column's quantiles
        probs = np.linspace(0, 1, _KS_GRID)
        grid = {c: np.quantile(v, probs) for c, v in num.items()}
        twins: Counter = Counter()  # confirmed look-alikes; at 2 a column can no longer be one side of a pair
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if twins[a] >= 2 and twins[b] >= 2:  # outcome fixed either way: skip the test
                    continue
                z = np.concatenate([grid[a], grid[b]])
                fa = np.searchsorted(num[a], z, side="right") / len(num[a])
                fb = np.searchsorted(num[b], z, side="right") / len(num[b])
                if np.max(np.abs(fa - fb)) >= 0.05:  # a lower bound already too large
                    continue
                ks = stats.ks_2samp(num[a], num[b]).statistic
                if ks < 0.05 and not np.allclose(tr[a].fillna(0).to_numpy(), tr[b].fillna(0).to_numpy()):
                    cand[(a, b)] = {"a": a, "b": b, "kind": "numeric", "ks": round(float(ks), 4)}
                    twins.update((a, b))
    cnames = list(cat)
    for i, a in enumerate(cnames):
        for b in cnames[i + 1:]:
            sx, sy = cat[a], cat[b]
            if len(sx & sy) / max(1, len(sx | sy)) > 0.9 and len(sx) > 5:
                cand[(a, b)] = {"a": a, "b": b, "kind": "categorical"}
    degree = Counter(c for k in cand for c in k)
    return [p for (a, b), p in cand.items() if degree[a] == 1 and degree[b] == 1]


FLIP_ROWS = 6000         # rows the flip test fits on (sampled, seed 0)
FLIP_Z = 3.0             # swapped-input accuracy vs flipped labels must differ from 0.5 by this many binomial SEs


def flip_test(a: pd.Series, b: pd.Series, y: np.ndarray, seed: int = 0) -> dict:
    """Swap test for a text pair with no swapped duplicates (s81, review: balance alone is not evidence). Fit an
    order-aware model, [TF-IDF(a), TF-IDF(b)] -> logistic, on 75% of the rows, then score the held-out rows with the
    sides swapped. Antisymmetric data flip the prediction (accuracy against 1-y wins); symmetric data keep it
    (accuracy against y wins). The predictions are binary, so the two accuracies sum to 1: the verdict is a
    binomial z-test of the flipped-label accuracy against 0.5 (|z| > FLIP_Z), and the unswapped held-out accuracy
    must itself beat 0.5 by FLIP_Z (no learned signal = nothing to judge by = inconclusive)."""
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))[:FLIP_ROWS]
    a, b, y = a.to_numpy()[idx], b.to_numpy()[idx], np.asarray(y)[idx].astype(int)
    k = int(0.75 * len(y))
    if k < 50 or len(np.unique(y[:k])) < 2:
        return {"verdict": "inconclusive", "reason": "too few rows"}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
    vec.fit(np.concatenate([a[:k], b[:k]]))
    X = lambda u, v: hstack([vec.transform(u), vec.transform(v)]).tocsr()  # noqa: E731
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X(a[:k], b[:k]), y[:k])
    same_order = float((clf.predict(X(a[k:], b[k:])) == y[k:]).mean())
    p = clf.predict(X(b[k:], a[k:]))
    acc_flip, acc_keep = float((p == 1 - y[k:]).mean()), float((p == y[k:]).mean())
    se = 0.5 / np.sqrt(len(y) - k)
    z, z_signal = (acc_flip - 0.5) / se, (same_order - 0.5) / se
    if z_signal <= FLIP_Z:
        verdict = "inconclusive"
    elif z > FLIP_Z:
        verdict = "antisymmetric"
    elif z < -FLIP_Z:
        verdict = "symmetric"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "swapped_acc_vs_flipped_label": round(acc_flip, 4),
            "swapped_acc_vs_same_label": round(acc_keep, 4), "heldout_acc": round(same_order, 4),
            "z_flip": round(float(z), 2), "z_signal": round(float(z_signal), 2), "rows": int(len(y)), "z": FLIP_Z}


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
    rec = {"pair": [p["a"], p["b"]], "positive_share": round(share, 4), "balanced": balanced,
           "swapped_rows": len(swapped), "swapped_flip_rate": round(flips / len(swapped), 3) if swapped else None}
    if swapped:
        return {**rec, "evidence": "swapped_rows", "antisymmetric": bool(balanced and flips / len(swapped) >= 0.8)}
    if not balanced:
        return {**rec, "evidence": "unbalanced", "antisymmetric": False}
    # no swapped duplicates: balance alone is no evidence (s81). Text pairs get the swap test; an inconclusive test
    # (or a non-text pair) no longer assumes antisymmetry: the task takes the generic route (all columns as text)
    ft = None
    if p["kind"] == "text":
        try:
            ft = flip_test(a, b, tr[TARGET_COL].to_numpy())
        except Exception as e:  # noqa: BLE001 - a failed test must not stop the run
            ft = {"verdict": "inconclusive", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
    if ft and ft["verdict"] != "inconclusive":
        return {**rec, "evidence": "flip_test", "flip_test": ft, "antisymmetric": ft["verdict"] == "antisymmetric"}
    return {**rec, "evidence": "unverified (no swapped rows, flip test inconclusive or not applicable)",
            "flip_test": ft, "antisymmetric": False}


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
    """One 64-bit key per row from pandas' per-column hashing (missing values hash to a fixed value). No string
    per cell: on 2M x 200 the string form needed ~20 GB (fault case 2)."""
    return pd.util.hash_pandas_object(df, index=False)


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


def _pair_groups(ta: np.ndarray, comp_ids: np.ndarray) -> dict:
    """Fold groups from pair components; one giant component -> group by the first member instead."""
    largest_share = float(np.bincount(comp_ids).max()) / len(comp_ids)
    if largest_share <= 0.2:
        return {"groups": comp_ids.tolist(), "group_source": "pair_components"}
    # partial leakage via the second member
    _, first_ids = np.unique(ta, return_inverse=True)
    return {"groups": first_ids.tolist(), "group_source": "pair_first_member",
            "note": (f"largest pair component holds {largest_share:.0%} of rows; grouped by first member, "
                     "second-member entities may still recur across folds")}


def pooled_entity_groups(lt: LoadedTask, structure: dict) -> dict:
    """Entity groups over train + val rows (in that order), for pooled folds (P1, TA 2026-11-19). The grouped vs
    stratified decision itself stays the one made on the given split (val_row_overlap); only the group ids are
    recomputed so every pooled row has one. Empty when the split gave no groups."""
    ent = structure.get("entities") or {}
    pc = next((c for c in ent.get("candidates", []) if c["kind"] == "pair_components"), None)
    if ent.get("groups") is None or pc is None or lt.val is None:
        return {}
    ca, cb = pc["columns"]
    pooled = pd.concat([lt.train[[ca, cb]], lt.val[[ca, cb]]], ignore_index=True)
    ta, tb = _norm_text(pooled[ca]).to_numpy(), _norm_text(pooled[cb]).to_numpy()
    _, comp_ids = np.unique(_components(ta, tb), return_inverse=True)
    out = _pair_groups(ta, comp_ids)
    out.setdefault("note", None)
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
        res.update(_pair_groups(ta, comp_ids))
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
    res.update(conflicting_duplicates(key, tr[TARGET_COL]))
    return res


def conflicting_duplicates(key: pd.Series, y: pd.Series) -> dict:
    """Groups of identical feature rows with more than one label. Noise floor = the error even a perfect
    model makes on them (every row outside its group's majority label), as a share of all train rows."""
    df = pd.DataFrame({"k": key.to_numpy(), "y": y.to_numpy()})
    conflict = df.groupby("k")["y"].nunique() > 1
    bad = df[df["k"].isin(conflict.index[conflict])]  # vectorised: no Python call per group
    per_label = bad.groupby(["k", "y"]).size()
    sizes = per_label.groupby(level=0).sum()
    majority = per_label.groupby(level=0).max()
    forced = int((sizes - majority).sum())
    return {"conflicting_groups": int(conflict.sum()), "conflicting_rows": int(sizes.sum()),
            "noise_floor_errors": forced, "noise_floor_error_rate": round(forced / max(1, len(df)), 5)}


# ----------------------------------------------------------------------------- 2.7: ordinal categories

_ZERO_WORDS = {"never", "none", "no", "zero", "nothing"}
_LOW = re.compile(r"less|below|under|fewer|<|(?<![a-z])lt(?![a-z])")
_HIGH = re.compile(r"more|plus|over|above|greater|>|\+|(?<![a-z])gt(?![a-z])")
_CLOCK = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\.?$")


def level_anchor(v: str) -> float | None:
    """A number standing for a category level: ranges -> midpoint, 'less1' -> just below 1, '50plus' -> just
    above 50, '7PM' -> 19, 'never' -> 0. None when the level carries no number."""
    t = str(v).strip().lower().replace(",", "")
    if t in _ZERO_WORDS:
        return 0.0
    m = _CLOCK.match(t)
    if m:
        h = int(m.group(1)) % 12 + (12 if m.group(3) == "p" else 0)
        return h + int(m.group(2) or 0) / 60
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]
    if not nums or len(nums) > 2:
        return None
    base = sum(nums) / len(nums)
    eps = 0.5 if base >= 1 else 0.05
    if len(nums) == 1 and _LOW.search(t):
        return base - eps
    if len(nums) == 1 and _HIGH.search(t):
        return base + eps
    return base


def detect_ordinal(lt: LoadedTask, max_levels: int = 30) -> list[dict]:
    """Categorical text columns (3..max_levels levels) whose every level maps to a distinct number."""
    out = []
    for c in lt.spec.feature_cols:
        if c in lt.spec.text_cols or c == lt.spec.image_col:
            continue
        s = lt.train[c]
        if pd.api.types.is_numeric_dtype(s):
            continue  # numbers are ordered already
        levels = s.dropna().astype(str).unique().tolist()
        if not 3 <= len(levels) <= max_levels:
            continue
        anchors = {lv: level_anchor(lv) for lv in levels}
        vals = list(anchors.values())
        if any(a is None for a in vals) or len(set(vals)) < len(vals):
            continue
        order = sorted(levels, key=lambda lv: anchors[lv])
        out.append({"column": c, "order": order, "levels": len(order),
                    "anchors": {lv: round(anchors[lv], 3) for lv in order}})
    return out


# ----------------------------------------------------------------------------- 2.7: nested binaries -> chains

def nested_chains(constants: dict, train: pd.DataFrame) -> list[dict]:
    """Merge nested 0/1 columns (x=1 implies y=1) into maximal chains, smallest first. The second column of a
    complementary pair is left out (it repeats the first). Constant all-ones columns imply nothing and are
    implied by everything, so they are listed as the chain's top (`constant_members`). The merged value is
    the number of ones along the chain: an ordinal with len(chain) + 1 levels."""
    drop = {pair[1] for pair in constants.get("complementary", [])}
    edges = [(a, b) for a, b in constants.get("nested", []) if a not in drop and b not in drop]
    if not edges:
        return []
    succ: dict[str, list[str]] = {}
    for a, b in edges:
        succ.setdefault(a, []).append(b)
    has_pred = {b for _, b in edges}

    def longest(x: str) -> list[str]:
        best = [x]
        for y in succ.get(x, []):
            cand = [x] + longest(y)
            if len(cand) > len(best):
                best = cand
        return best

    ones = [c for c in constants.get("constant", [])
            if c in train and train[c].notna().all() and set(pd.unique(train[c])) <= {1, "1", True}]
    chains, used = [], set()
    for start in sorted(succ, key=lambda x: (x in has_pred, x)):
        if start in has_pred:
            continue
        ch = longest(start)
        if len(ch) >= 2 and not set(ch) <= used:
            used |= set(ch)
            merged = sum(pd.to_numeric(train[c], errors="coerce").fillna(0) for c in ch)
            chains.append({"chain": ch, "constant_members": ones, "n_columns": len(ch) + len(ones),
                           "merged_levels": {int(k): int(v) for k, v in merged.value_counts().sort_index().items()}})
    return chains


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
    constants = detect_constants(lt)
    return {
        "parallel": pairs,
        "antisymmetry": detect_antisymmetry(lt, pairs),
        "entities": detect_entities(lt, pairs),
        "constants": constants,
        "missing": detect_missing_signal(lt),
        "ordinal": detect_ordinal(lt),
        "nested_chains": nested_chains(constants, lt.train),
    }
