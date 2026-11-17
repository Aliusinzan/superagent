"""Profiler (module 1.5): a compact fact sheet (~2-4k tokens) the LLM can read. Never raw data,
except up to three short samples per class (truncated to 200 characters)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .task import TARGET_COL, LoadedTask


def _short(v, n=200) -> str:
    s = str(v)
    return s if len(s) <= n else s[:n] + "..."


def _col_profile(s: pd.Series, y: pd.Series, is_text: bool) -> dict:
    d: dict = {"dtype": str(s.dtype), "missing": int(s.isna().sum()), "n_unique": int(s.nunique())}
    if is_text:
        toks = s.fillna("").astype(str).str.split().str.len()
        d["kind"] = "text"
        d["tokens_p"] = {q: int(toks.quantile(q / 100)) for q in (5, 50, 95, 99)}
        d["chars_p50"] = int(s.fillna("").astype(str).str.len().median())
        d["dup_rate"] = round(1 - s.nunique() / max(1, s.notna().sum()), 4)
        sample = " ".join(s.dropna().astype(str).head(300))
        d["non_ascii_share"] = round(sum(ord(c) > 127 for c in sample) / max(1, len(sample)), 3)
    elif pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
        d["kind"] = "numeric"
        q = s.quantile([0, 0.05, 0.5, 0.95, 1.0])
        d["quantiles"] = {k: float(round(v, 4)) for k, v in zip(["min", "p5", "p50", "p95", "max"], q)}
    else:
        d["kind"] = "categorical"
        vc = s.astype(object).where(s.notna(), "<NA>").value_counts()
        top = vc.head(8)
        rate = y.groupby(s.astype(object).where(s.notna(), "<NA>")).mean()
        d["top_values"] = [{"value": _short(k, 40), "count": int(c),
                            "target_mean": round(float(rate.get(k, np.nan)), 3) if y.nunique() == 2 else None}
                           for k, c in top.items()]
        if len(vc) > 8:
            d["other_values"] = int(len(vc) - 8)
    return d


SUBWORDS_PER_WORD = 1.3            # typical WordPiece / BPE expansion of English whitespace words
MAX_LEN_STEPS = (256, 512, 1024, 2048, 4096, 8192)


def text_truncation(tr: pd.DataFrame, text_cols: list[str]) -> dict:
    """Encoder input length chosen from the data: the smallest step that holds the 95th-percentile row in
    subword tokens (one text column; a joined row for several), 256 at least, 8192 at most. An encoder with a
    shorter position limit clamps it further (encoders.max_tokens); longer rows keep their head."""
    words = sum(tr[c].fillna("").astype(str).str.split().str.len() for c in text_cols)
    side = max(float(tr[c].fillna("").astype(str).str.split().str.len().quantile(0.95)) for c in text_cols)
    need = int(np.ceil(float(words.quantile(0.95)) * SUBWORDS_PER_WORD))
    need_side = int(np.ceil(side * SUBWORDS_PER_WORD))
    pick = lambda n: next((m for m in MAX_LEN_STEPS if m >= n), MAX_LEN_STEPS[-1])  # noqa: E731
    return {"tokens_p95": need, "max_len": pick(need), "tokens_p95_per_column": need_side,
            "max_len_per_column": pick(need_side), "basis": f"p95 words x {SUBWORDS_PER_WORD} subwords"}


PROFILE_ROWS = 200_000   # column profiles, text lengths and leak checks read at most this many training rows


def profile(lt: LoadedTask, structure: dict | None = None) -> dict:
    from .structure import _row_keys
    sp, full = lt.spec, lt.train
    counts = full[TARGET_COL].value_counts().sort_index()  # rows and class balance stay exact
    # large tables: per-column statistics from a seeded row sample (fault case 2: 2M x 200)
    tr = full if len(full) <= PROFILE_ROWS else full.sample(PROFILE_ROWS, random_state=0).sort_index()
    y = tr[TARGET_COL]
    out = {
        "modality": sp.modality, "metric": sp.metric, "n_classes": sp.n_classes,
        "rows": sp.n_rows, "n_features": len(sp.feature_cols),
        "class_balance": {str(sp.classes[i]): {"count": int(c), "share": round(c / len(full), 4)}
                          for i, c in counts.items()},
        "duplicate_train_rows": int(_row_keys(full[sp.feature_cols]).duplicated().sum()) if not sp.image_col else None,
        "columns": {c: _col_profile(tr[c], y, c in sp.text_cols) for c in sp.feature_cols if c != sp.image_col},
        "warnings": sp.warnings,
    }
    if tr is not full:
        out["profiled_rows"] = {"sampled": len(tr), "of": len(full), "seed": 0,
                                "covers": "columns, text_truncation, samples_per_class, leak_suspects"}
    if sp.text_cols:
        out["text_truncation"] = text_truncation(tr, sp.text_cols)
        samples = {}
        for i, cls in enumerate(sp.classes):
            rows = tr[y == i].head(3)
            samples[str(cls)] = [{c: _short(r[c]) for c in sp.text_cols} for _, r in rows.iterrows()]
        out["samples_per_class"] = samples
    if sp.image_col:
        out["images"] = _image_profile(tr[sp.image_col])
    out["leak_suspects"] = leak_suspects(lt, tr)
    if structure is not None:
        out["structure"] = _structure_digest(structure)
    return out


def _image_profile(paths: pd.Series, n: int = 300) -> dict:
    from PIL import Image
    sizes, modes, bad = [], {}, 0
    for p in paths.sample(min(n, len(paths)), random_state=0):
        try:
            with Image.open(p) as im:
                sizes.append(im.size)
                modes[im.mode] = modes.get(im.mode, 0) + 1
        except Exception:
            bad += 1
    w = np.array([s[0] for s in sizes]) if sizes else np.array([0])
    h = np.array([s[1] for s in sizes]) if sizes else np.array([0])
    return {"sampled": len(sizes) + bad, "corrupt": bad, "modes": modes,
            "width_p50": int(np.median(w)), "height_p50": int(np.median(h)),
            "width_range": [int(w.min()), int(w.max())], "height_range": [int(h.min()), int(h.max())]}


def leak_suspects(lt: LoadedTask, frame: pd.DataFrame | None = None) -> list[dict]:
    """ID-like columns that predict the target, or any column that nearly determines it. `frame`: the training
    rows to read (the profiler's row sample on large tables); default all of them."""
    from sklearn.metrics import mutual_info_score
    tr, sp = (lt.train if frame is None else frame), lt.spec
    y = tr[TARGET_COL]
    h_y = mutual_info_score(y, y)
    out = []
    for c in sp.feature_cols:
        if c in sp.text_cols or c == sp.image_col:
            continue
        s = tr[c]
        idlike = s.nunique() > 0.9 * len(s) or bool(re.search(r"(^|_)(id|idx|index|key)$", str(c).lower()))
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 50:
            # many distinct numbers: every value its own category would give MI = H(y) for any continuous column.
            # Strength = chance-corrected agreement of each row's label with its neighbour's in sorted order:
            # ~1 when the value orders the labels into a few pure runs (a leak), near 0 for an ordinary feature.
            strength = _neighbour_agreement(s, y)
            if strength > 0.95:
                out.append({"column": c, "neighbour_agreement": round(strength, 3), "strength": round(strength, 3),
                            "id_like": idlike})
            continue
        x = s.astype(object).where(s.notna(), "<NA>").astype(str)
        mi = mutual_info_score(y, x) / max(h_y, 1e-12)
        if mi > 0.95 or (idlike and mi > 0.5 and s.nunique() < 0.9 * len(s)):
            out.append({"column": c, "normalized_mi": round(float(mi), 3), "strength": round(float(mi), 3),
                        "id_like": idlike})
    return out


def _neighbour_agreement(s: pd.Series, y: pd.Series) -> float:
    ok = s.notna().to_numpy()
    if ok.sum() < 20:
        return 0.0
    order = np.argsort(s.to_numpy()[ok], kind="stable")
    ys = y.to_numpy()[ok][order]
    agree = float(np.mean(ys[1:] == ys[:-1]))
    p = np.bincount(ys) / len(ys)
    chance = float(np.sum(p ** 2))
    return max(0.0, (agree - chance) / max(1e-12, 1 - chance))


def _structure_digest(st: dict) -> dict:
    ent = st.get("entities", {}) or {}
    return {
        "parallel_inputs": [[p["a"], p["b"], p["kind"]] for p in st.get("parallel", [])],
        "antisymmetry": st.get("antisymmetry"),
        "entity_candidates": [{k: v for k, v in c.items()} for c in ent.get("candidates", [])][:5],
        "duplicate_feature_rows": ent.get("duplicate_feature_rows"),
        "val_rows_seen_in_train": ent.get("val_rows_seen_in_train"),
        "conflicting_duplicate_groups": ent.get("conflicting_groups"),
        "noise_floor_error_rate": ent.get("noise_floor_error_rate"),
        "ordinal_candidates": [{"column": o["column"], "order": o["order"]} for o in st.get("ordinal", [])],
        "nested_chains": [{"chain": c["chain"], "constant_members": c["constant_members"]}
                          for c in st.get("nested_chains", [])],
        "constants": st.get("constants"),
        "missing_signal": [m for m in st.get("missing", []) if m.get("signal")],
    }
