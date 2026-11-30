"""Default ladder: the no-LLM search path (module 3.6, used by `superagent run` when the LLM is unavailable).

When the API cannot be used (no models configured, no key, a revoked key, the API down), the run does not stop
at the floor: a fixed ladder of menu configs, chosen from the floor's route (structure and modality only, never
task identity), is fed through the same planner loop as the LLM's proposals. Each rung therefore passes
`menu.admit`, the duplicate check and the time check, is recorded in `hypotheses.jsonl`, and is judged by the
S7 paired gate against the incumbent. After the fixed rungs, one stack rung combines the best finished
experiments (stack gate inside the stacker, then the planner's gate). Then the proposer answers `stop`.

`LadderProposer` has the planner's LLM interface (`chat(...)` returning `.parsed` / `.skipped`), ignores the
messages and costs nothing. Its rungs carry a `name` (`ladder_<k>_<what>`); rungs whose name is already in an
experiment config, the planner queue or the failed list are skipped, so a resumed run continues the ladder.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .state import read_jsonl

STACK_MAX_MEMBERS = 6
SUBDIR = "planner_ladder"
EXP_PREFIX = "l"
HYP_PREFIX = "hl"


# frozen-encoder rungs (P4): same for every task of a route; a rung whose weights are missing is refused by the menu
TEXT_RUNG_ENCODER = "BAAI/bge-small-en-v1.5"
IMAGE_RUNG_ENCODERS = ["facebook/dinov2-base", "openai/clip-vit-base-patch16", "timm/convnext_tiny.fb_in22k_ft_in1k"]
# fine-tune rungs (P4 rest), last before the stack: the slowest rungs; the menu's time check refuses them when the
# budget left is too short. ConvNeXt-T is the spec's image fine-tuning default (2.5).
IMAGE_FINETUNE_ENCODER = "timm/convnext_tiny.fb_in22k_ft_in1k"


def _cached(model: str) -> bool:
    from .encoders import available
    return available(model)


def _text_encoder() -> str:
    """The text rungs' encoder: TEXT_RUNG_ENCODER when its weights are on this machine, else the smallest cached
    registered text encoder usable frozen (machine state, never task identity). With no text encoder cached it stays
    TEXT_RUNG_ENCODER: the menu refuses those rungs with the reason named, the TF-IDF rungs still run (s78j)."""
    from .encoders import REGISTRY
    if _cached(TEXT_RUNG_ENCODER):
        return TEXT_RUNG_ENCODER
    alts = sorted((i["params_m"], m) for m, i in REGISTRY.items()
                  if i["kind"] == "text" and not i.get("finetune_only") and _cached(m))
    return alts[0][1] if alts else TEXT_RUNG_ENCODER


def _text_len(profile: dict | None, per_column: bool, encoder: str = TEXT_RUNG_ENCODER) -> dict:
    """Encoder input length for the text rungs, from the profile (profile.text_truncation), clamped to the rung
    encoder's position limit. Nothing (the runner default, 256) when the profile's choice is not longer."""
    from .encoders import max_tokens
    tt = (profile or {}).get("text_truncation") or {}
    n = int(tt.get("max_len_per_column" if per_column else "max_len") or 0)
    return {"max_len": max_tokens(encoder, n)} if n > 256 else {}


def _short(model: str) -> str:
    return model.split("/")[-1].split(".")[0]


def _image_rungs(floor_model: str) -> list[tuple[str, dict]]:
    """Image ladder from the encoders whose weights are cached here. A machine without the rung encoders
    (fresh clone, a rented box that only got the floor's weights) used to get every rung refused `not_built`
    and a ladder with no experiments (s78j, 4090: fault case 10). Missing rungs are replaced by rungs on the
    floor's own encoder, which is cached by construction (route_floor picks embed_image only then)."""
    rungs = [(f"embed_{_short(m)}", {"family": "embed_image", "model": m})
             for m in IMAGE_RUNG_ENCODERS if _cached(m)]
    if not rungs:   # higher input resolution on the floor encoder (336 = 24 DINOv2 patches)
        rungs.append((f"embed_{_short(floor_model)}_336", {"family": "embed_image", "model": floor_model,
                                                            "size": 336}))
    ft = IMAGE_FINETUNE_ENCODER if _cached(IMAGE_FINETUNE_ENCODER) else floor_model
    rungs.append((f"finetune_{_short(ft)}", {"family": "finetune_image", "model": ft}))
    return rungs


# Heavy rungs (s79c, user 2026-11-28): large fine-tunes that won clearly in the probes (headlines: floor + DeBERTa-v3-
# large difference + cross stack, CV 76.95 over 3 seeds vs 73.69; unseen-val check s79v) but that the LLM planner
# never reached unaided (s76). They run in their own stage before the planner (`heavy_planner`), chosen by structure
# (pair-text route) and by what the menu admits on this machine (weights cached, VRAM guard with batch fit), never
# by task identity. The stage gets HEAVY_SHARE of the run budget; a rung whose estimate does not fit is skipped.
HEAVY_PAIR_ENCODER = "microsoft/deberta-v3-large"
HEAVY_PAIR_FALLBACK = "intfloat/e5-large-v2"   # used only when no DeBERTa rung is admitted here
HEAVY_IMAGE = [("facebook/dinov2-base", 2e-5), ("facebook/dinov2-large", 1e-5)]
# s81 (user 2026-11-29): the single-text route gets a heavy rung too: the pair route's encoder fine-tuned on the
# text as a classifier (e5-large only when no DeBERTa rung is admitted here). Tables get none (slow trees were tried
# and dropped: expected gain ~0 over the ladder's GBDTs; TabPFN is not built, TA Q1).
HEAVY_TEXT_ENCODER = HEAVY_PAIR_ENCODER
HEAVY_TEXT_FALLBACK = HEAVY_PAIR_FALLBACK

# Evidence gate (s81, review 2026-11-29: "the heavy stage is a fixed recipe run before the LLM"). The large rungs
# are no longer an unconditional opening move: a cheap probe of the same kind runs first (the route's frozen-encoder
# ladder rung, so the ladder never repeats it), and the stage escalates to the large fine-tunes only when the probe
# beats the floor on the run's own folds by more than GATE_SE paired standard errors. Otherwise the stage is
# skipped and the reason logged; the search starts with that time unspent.
# s81b (review 2026-11-29, "Problem D"; seen on p03: frozen probe -0.186 vs the floor, yet the ladder's small
# fine-tune then beat the floor by +5.6 points): a frozen encoder does not predict what fine-tuning gains. When the
# frozen probe fails, the route's small fine-tune ladder rung runs as a second probe (same name as in the ladder,
# so the ladder skips it later: no time is spent twice), and the stage escalates if that one passes the same gate.
GATE_SE = 1.0
PROBE_SUBDIR = "planner_probe"
PROBE_EXP_PREFIX = "g"
PROBE_HYP_PREFIX = "hg"
PROBE_FT_SUBDIR = "planner_probe_ft"
PROBE_FT_EXP_PREFIX = "f"
PROBE_FT_HYP_PREFIX = "hf"
HEAVY_SHARE = 0.5
HEAVY_SUBDIR = "planner_heavy"
HEAVY_EXP_PREFIX = "x"
HEAVY_HYP_PREFIX = "hx"
HEAVY_STACK = "heavy_stack"


def _pow2_len(tokens: int, lo: int = 32, hi: int = 256) -> int:
    """Smallest power of two >= 2 x the p95 token count, clamped to [lo, hi] (headlines: p95 26 -> 64)."""
    n = lo
    while n < 2 * max(int(tokens or 0), 1) and n < hi:
        n *= 2
    return min(n, hi)


def _heavy_text_cfg(model: str, max_len: int) -> dict:
    return {"family": "finetune_text", "model": model, "max_len": max_len, "batch_size": 16, "grad_accum": 1,
            "epochs": 3, "lr": 2e-5, "precision": "bf16", "max_steps": 3000}


def _heavy_pair_cfg(a: str, b: str, model: str, mode: str, max_len: int) -> dict:
    return {"family": "pairwise", "mode": mode, "a": a, "b": b,
            "base": {"family": "finetune_text", "model": model, "max_len": max_len, "batch_size": 16,
                     "grad_accum": 1, "epochs": 3, "lr": 2e-5, "precision": "bf16", "max_steps": 3000}}


def _model_ok(raw: dict) -> bool:
    """Weights check for a heavy rung: encoder rungs need their weights cached here; tree rungs need none."""
    m = raw.get("model") or (raw.get("base") or {}).get("model")
    return _cached(m) if m else True


def heavy_rungs(spec, structure: dict, floor_cfg: dict, profile: dict | None = None,
                admit_fn=None) -> list[dict]:
    """Heavy rungs for the floor's route, filtered by `admit_fn(raw) -> bool` (the menu on this machine).
    Pair text: DeBERTa-v3-large difference, then cross (joined pair at twice the length); if neither is admitted,
    e5-large-v2 difference. Image (floor embed_image): DINOv2-B then DINOv2-L full fine-tunes at a low backbone lr
    (s79: lr 1e-4 was the worst config on all four sets; B at 2e-5 beat the ladder by > 1 SE on 2 of 4 hard sets
    and helped in a stack on a third; L at 1e-5 was best on both sets it ran, at ~17 GB). Single text (floor
    tfidf_linear): DeBERTa-v3-large fine-tune (e5-large-v2 if not admitted), length from the token p95. Tables
    Other routes (tables, image_cnn): none. Whether they run at all is decided by the evidence gate (heavy_stage)."""
    ok = admit_fn or _model_ok
    fam = floor_cfg.get("family")
    if fam == "tfidf_linear":
        tt = (profile or {}).get("text_truncation") or {}
        n = _pow2_len(tt.get("tokens_p95") or 128, lo=64, hi=512)
        for what, model in (("ft_deberta_large", HEAVY_TEXT_ENCODER), ("ft_e5_large", HEAVY_TEXT_FALLBACK)):
            cfg = _heavy_text_cfg(model, n)
            if ok(cfg):
                return [{**cfg, "name": f"heavy_1_text_{what}"}]
        return []
    if floor_cfg.get("family") == "embed_image":
        cands = [(f"finetune_{_short(m)}_lr{lr:g}", {"family": "finetune_image", "model": m, "lr": lr,
                                                      "augment": "standard"}) for m, lr in HEAVY_IMAGE]
        return [{**cfg, "name": f"heavy_{k}_{what}"}
                for k, (what, cfg) in enumerate([(w, c) for w, c in cands if ok(c)], 1)]
    if floor_cfg.get("family") != "pair_tfidf":
        return []
    a, b = floor_cfg["a"], floor_cfg["b"]
    tt = (profile or {}).get("text_truncation") or {}
    side = _pow2_len(tt.get("tokens_p95_per_column") or 128)
    joined = _pow2_len(tt.get("tokens_p95") or side, lo=2 * side, hi=512)
    cands = [("pair_diff_ft_deberta_large", _heavy_pair_cfg(a, b, HEAVY_PAIR_ENCODER, "difference", side)),
             ("pair_cross_ft_deberta_large", _heavy_pair_cfg(a, b, HEAVY_PAIR_ENCODER, "cross", joined))]
    rungs = [(w, c) for w, c in cands if ok(c)]
    if not rungs:
        fb = ("pair_diff_ft_e5_large", _heavy_pair_cfg(a, b, HEAVY_PAIR_FALLBACK, "difference", side))
        rungs = [fb] if ok(fb[1]) else []
    return [{**cfg, "name": f"heavy_{k}_{what}"} for k, (what, cfg) in enumerate(rungs, 1)]


HEAVY_TEXT_OPTIONS = [HEAVY_PAIR_ENCODER, HEAVY_PAIR_FALLBACK, "BAAI/bge-large-en-v1.5"]


def heavy_options(spec, structure: dict, floor_cfg: dict, profile: dict | None = None,
                  estimate_fn=None) -> list[dict]:
    """Every large fine-tune the route allows, for the LLM's decision (s82): [{"id", "what", "cfg", "est_minutes",
    "est_vram_gb"}]. `estimate_fn(raw) -> estimate dict | None` is the menu on this machine (None = refused or
    weights missing). The ids are config descriptions (model + mode), never task names."""
    fam = floor_cfg.get("family")
    tt = (profile or {}).get("text_truncation") or {}
    cands: list[tuple[str, str, dict]] = []
    if fam == "tfidf_linear":
        n = _pow2_len(tt.get("tokens_p95") or 128, lo=64, hi=512)
        for m in HEAVY_TEXT_OPTIONS:
            cands.append((f"text_ft_{_short(m)}", f"full fine-tune of {m} on the text column, {n} tokens",
                          _heavy_text_cfg(m, n)))
    elif fam == "embed_image":
        for m, lr in HEAVY_IMAGE:
            cands.append((f"finetune_{_short(m)}_lr{lr:g}", f"full fine-tune of {m}, backbone lr {lr:g}",
                          {"family": "finetune_image", "model": m, "lr": lr, "augment": "standard"}))
    elif fam == "pair_tfidf":
        a, b = floor_cfg["a"], floor_cfg["b"]
        side = _pow2_len(tt.get("tokens_p95_per_column") or 128)
        joined = _pow2_len(tt.get("tokens_p95") or side, lo=2 * side, hi=512)
        for m in HEAVY_TEXT_OPTIONS:
            cands.append((f"pair_diff_ft_{_short(m)}", f"full fine-tune of {m}, each side encoded alone, the "
                          f"difference scored (swap-antisymmetric), {side} tokens per side",
                          _heavy_pair_cfg(a, b, m, "difference", side)))
        m = HEAVY_PAIR_ENCODER
        cands.append((f"pair_cross_ft_{_short(m)}", f"full fine-tune of {m}, both sides joined in one input "
                      f"(cross-encoder), {joined} tokens", _heavy_pair_cfg(a, b, m, "cross", joined)))
    out = []
    for cid, what, cfg in cands:
        est = estimate_fn(cfg) if estimate_fn else {}
        if est is None:
            continue
        out.append({"id": cid, "what": what, "cfg": cfg,
                    "est_minutes": None if est.get("minutes") is None else round(float(est["minutes"]), 1),
                    "est_vram_gb": None if est.get("vram_gb") is None else round(float(est["vram_gb"]), 1)})
    return out


def heavy_probe(spec, structure: dict, floor_cfg: dict, profile: dict | None = None) -> dict | None:
    """The cheap sibling of the route's heavy rungs: its frozen-encoder ladder rung (pair: difference over the frozen
    text encoder; single text: frozen text embeddings; image: the first frozen-encoder image rung). Same config and
    name as in the ladder, so the ladder skips it later. None for routes without heavy rungs."""
    fam = floor_cfg.get("family")
    for r in default_ladder(spec, structure, floor_cfg, profile):
        if fam == "pair_tfidf" and r.get("family") == "pairwise" and r["base"]["family"] == "embed_linear":
            return r
        if fam == "tfidf_linear" and r.get("family") == "embed_linear":
            return r
        if fam == "embed_image" and r.get("family") == "embed_image":
            return r
    return None


def heavy_probe_finetune(spec, structure: dict, floor_cfg: dict, profile: dict | None = None) -> dict | None:
    """The second probe (s81b): the route's small fine-tune ladder rung (pair: difference over the fine-tuned small
    text encoder; single text: its fine-tune; image: the image fine-tune rung). Same config and name as in the
    ladder. None for routes without heavy rungs."""
    fam = floor_cfg.get("family")
    for r in default_ladder(spec, structure, floor_cfg, profile):
        if fam == "pair_tfidf" and r.get("family") == "pairwise" and r["base"]["family"] == "finetune_text":
            return r
        if fam == "tfidf_linear" and r.get("family") == "finetune_text":
            return r
        if fam == "embed_image" and r.get("family") == "finetune_image":
            return r
    return None


def escalation_gate(run_dir: Path, probe_exp: str | None, base_exp: str = "floor", sign: float = 1.0,
                    n_se: float = GATE_SE) -> dict:
    """Escalate only when the probe beats the base on the same folds: paired fold differences (sign-adjusted so
    positive = better), pass when mean > n_se x their standard error. Missing or failed probe -> no escalation."""
    import numpy as np
    rec = {"probe": probe_exp, "base": base_exp, "n_se": n_se, "escalate": False}
    if not probe_exp:
        return {**rec, "reason": "no probe result (refused, failed or out of time)"}
    try:
        cv = {e: json.loads((Path(run_dir) / "exps" / e / "cv.json").read_text(encoding="utf-8"))
              for e in (probe_exp, base_exp)}
    except (OSError, json.JSONDecodeError) as e:
        return {**rec, "reason": f"cv missing: {type(e).__name__}"}
    a, b = (np.asarray(cv[e].get("fold_scores") or [], dtype=float) for e in (probe_exp, base_exp))
    if len(a) >= 2 and len(a) == len(b):
        d = sign * (a - b)
        gain, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        basis = "paired folds"
    else:
        gain = sign * (float(cv[probe_exp]["mean"]) - float(cv[base_exp]["mean"]))
        se = float(np.hypot(float(cv[probe_exp].get("se") or 0), float(cv[base_exp].get("se") or 0)))
        basis = "means (fold scores unavailable)"
    esc = bool(gain > 0 and gain > n_se * se)
    why = (f"probe {probe_exp} beats {base_exp} by {gain:+.4f} ({basis}, se {se:.4f}): "
           + ("escalate to the large fine-tunes" if esc else f"not > {n_se:g} se, large fine-tunes skipped"))
    return {**rec, "gain": round(gain, 6), "se": round(se, 6), "basis": basis, "escalate": esc, "reason": why}


def _exp_by_name(run_dir: Path, name: str) -> str | None:
    """Finished (status ok) experiment whose config carries `name`, if any (resume and probe lookup)."""
    for d in sorted((Path(run_dir) / "exps").glob("*")):
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if cfg.get("name") == name and res.get("status") == "ok" and (d / "cv.json").exists():
            return d.name
    return None


def default_ladder(spec, structure: dict, floor_cfg: dict, profile: dict | None = None) -> list[dict]:
    """Fixed rungs for the floor's route. Configs are raw menu configs (the planner admits them)."""
    fam = floor_cfg.get("family")
    tenc = _text_encoder() if fam in ("pair_tfidf", "tfidf_linear") else TEXT_RUNG_ENCODER
    rungs: list[tuple[str, dict]] = []
    if fam == "pair_tfidf":
        a, b = floor_cfg["a"], floor_cfg["b"]
        rungs = [
            ("pair_diff_tfidf", {"family": "pairwise", "mode": "difference", "a": a, "b": b,
                                 "base": {"family": "tfidf_linear"}}),
            ("pair_siamese_tfidf", {"family": "pairwise", "mode": "siamese", "a": a, "b": b,
                                    "base": {"family": "tfidf_linear"}}),
            ("pair_diff_stats_gbdt", {"family": "pairwise", "mode": "difference", "a": a, "b": b,
                                      "text_repr": "stats",
                                      "base": {"family": "gbdt", "n_estimators": 300, "learning_rate": 0.05}}),
            ("pair_diff_embed", {"family": "pairwise", "mode": "difference", "a": a, "b": b,
                                 "base": {"family": "embed_linear", "model": tenc,
                                          **_text_len(profile, True, tenc)}}),
            ("pair_diff_finetune", {"family": "pairwise", "mode": "difference", "a": a, "b": b,
                                    "base": {"family": "finetune_text", "model": tenc,
                                             **_text_len(profile, True, tenc)}}),
        ]
    elif fam == "tfidf_linear":
        rungs = [
            ("tfidf_word", {"family": "tfidf_linear", "word_ngrams": [1, 2], "char_ngrams": None}),
            ("tfidf_char", {"family": "tfidf_linear", "word_ngrams": None, "char_ngrams": [2, 5]}),
            ("tfidf_balanced", {"family": "tfidf_linear", "class_weight": "balanced"}),
            ("embed_text", {"family": "embed_linear", "model": tenc, **_text_len(profile, False, tenc)}),
            ("finetune_text", {"family": "finetune_text", "model": tenc, **_text_len(profile, False, tenc)}),
        ]
    elif fam == "gbdt":
        ords = [{"op": "ordinal_map", "col": o["column"], "order": o["order"]}
                for o in (structure.get("ordinal") or []) if o.get("column") in spec.feature_cols]
        base = {k: v for k, v in floor_cfg.items() if k != "name"}
        if ords:
            rungs.append(("floor_ordinals", {**base, "feature_ops": ords[:20]}))
        rungs += [
            ("lgbm_native", {"family": "gbdt", "encoding": "native", "n_estimators": 1000, "learning_rate": 0.03,
                             "colsample_bytree": 0.5, "subsample": 0.8}),
            ("xgboost", {"family": "gbdt", "backend": "xgboost", "n_estimators": 600, "learning_rate": 0.05,
                         "colsample_bytree": 0.5, "subsample": 0.8}),
            ("catboost", {"family": "gbdt", "backend": "catboost", "n_estimators": 800, "learning_rate": 0.05}),
            ("linear", {"family": "linear"}),
        ]
    elif fam == "mixed_gbdt":
        rungs = [
            ("mixed_slow", {"family": "mixed_gbdt", "n_estimators": 800, "learning_rate": 0.03,
                            "colsample_bytree": 0.5, "subsample": 0.8}),
            ("mixed_balanced", {"family": "mixed_gbdt", "class_weight": "balanced"}),
        ]
    elif fam == "embed_image":
        from .evaluate import IMAGE_FLOOR_ENCODER
        rungs = _image_rungs(floor_cfg.get("model") or IMAGE_FLOOR_ENCODER)
    elif fam == "image_cnn":
        # no image encoder cached (or embed_image switched off): one weight-free rung, a wider CNN at a higher
        # resolution, so the ladder still has an experiment to run
        rungs = [("cnn_wide", {"family": "image_cnn", "width": 64, "size": 128})]
    # anything else: no cheap rungs; the stack rung needs two finished experiments anyway
    out = []
    for k, (what, cfg) in enumerate(rungs, 1):
        out.append({**cfg, "name": f"ladder_{k}_{what}"})
    return out


@dataclass
class _Result:
    parsed: Any = None
    skipped: bool = False
    replay: bool = False
    error: str | None = None
    text: str | None = None
    call_ids: list = field(default_factory=list)


class LadderProposer:
    """Planner-compatible proposer that walks the ladder, then proposes one stack, then stops."""

    ledger = None  # no money is spent

    def __init__(self, run_dir: Path, rungs: list[dict], metric_sign: float, subdir: str = SUBDIR,
                 stack_name: str | None = "ladder_stack"):
        self.run_dir = Path(run_dir)
        self.rungs = list(rungs)
        self.sign = float(metric_sign)
        self.subdir = subdir
        self.stack_name = stack_name
        self.planner = None  # set by the caller so the stack rung can name the current incumbent
        self.used: set[str] = self._used_names()
        self.calls = 0

    def _used_names(self) -> set[str]:
        names: set[str] = set()
        for p in (self.run_dir / "exps").glob("*/config.json"):
            try:
                names.add(json.loads(p.read_text(encoding="utf-8")).get("name"))
            except (json.JSONDecodeError, OSError):
                continue
        q = self.run_dir / self.subdir / "queue.json"
        if q.exists():
            for item in json.loads(q.read_text(encoding="utf-8")):
                names.add((item.get("runner") or {}).get("name"))
        for r in read_jsonl(self.run_dir / self.subdir / "rounds.jsonl"):
            for f in r.get("failed", []):
                names.add((f.get("config") or {}).get("name"))
        names.discard(None)
        return names

    def _finished(self) -> list[tuple[str, float]]:
        out = []
        for d in (self.run_dir / "exps").glob("*"):
            try:
                res = json.loads((d / "result.json").read_text(encoding="utf-8"))
                cv = json.loads((d / "cv.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if res.get("status") == "ok" and (res.get("config") or {}).get("family") != "stack" \
                    and (d / "oof.npy").exists():
                out.append((d.name, float(cv["mean"])))
        out.sort(key=lambda t: (-self.sign * t[1], t[0]))
        return out

    def next_config(self) -> dict | None:
        for r in self.rungs:
            if r["name"] not in self.used:
                return r
        if self.stack_name and self.stack_name not in self.used:
            members = [e for e, _ in self._finished()][:STACK_MAX_MEMBERS]
            if len(members) >= 2:
                cfg = {"family": "stack", "members": members, "name": self.stack_name}
                inc = getattr(self.planner, "incumbent", None)
                if inc and inc in members:
                    cfg["incumbent"] = inc
                return cfg
        return None

    def chat(self, role: str, messages: list[dict], **kw) -> _Result:
        from .planner import Proposal
        self.calls += 1
        cfg = self.next_config()
        if cfg is None:
            return _Result(parsed=Proposal(action="stop", evidence="default ladder exhausted"))
        self.used.add(cfg["name"])
        return _Result(parsed=Proposal(action="experiment", config=cfg, predicted_gain=0.001,
                                       hypothesis=f"default ladder rung {cfg['name']}",
                                       evidence="no-LLM default ladder (fixed order per route)"))


def ladder_fallback(run_dir: Path, floor_cfg: dict, subdir: str = "planner") -> LadderProposer:
    """The default ladder as the LLM planner's empty-round fallback (Planner(fallback=...)): same rungs and stack
    rung, skipping rungs already run, queued or refused under `subdir`."""
    from .metrics import get_metric
    from .task import TaskSpec

    run_dir = Path(run_dir)
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    st_path = run_dir / "structure.json"
    structure = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}
    pr_path = run_dir / "profile.json"
    prof = json.loads(pr_path.read_text(encoding="utf-8")) if pr_path.exists() else {}
    return LadderProposer(run_dir, default_ladder(spec, structure, floor_cfg, prof), get_metric(spec.metric).sign,
                          subdir=subdir)


def ladder_planner(run_dir: Path, floor_cfg: dict, *, incumbent: str, t_budget_min: float, t_start: float,
                   timeout_s: float, **kw):
    """A Planner driven by the ladder: one slot, no diagnostics, no rejection limit, own folder and ids."""
    from .metrics import get_metric
    from .planner import Planner
    from .task import TaskSpec

    run_dir = Path(run_dir)
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    st_path = run_dir / "structure.json"
    structure = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}
    pr_path = run_dir / "profile.json"
    prof = json.loads(pr_path.read_text(encoding="utf-8")) if pr_path.exists() else {}
    rungs = default_ladder(spec, structure, floor_cfg, prof)
    prop = LadderProposer(run_dir, rungs, get_metric(spec.metric).sign)
    pl = Planner(run_dir, prop, incumbent=incumbent, t_budget_min=t_budget_min, t_start=t_start,
                 max_rounds=len(rungs) + 3, diagnostics=False, timeout_s=timeout_s, slots=("A",),
                 max_rejections=10_000, max_empty_rounds=10_000, subdir=SUBDIR, exp_prefix=EXP_PREFIX,
                 hyp_prefix=HYP_PREFIX, **kw)
    pl.source = "ladder"
    prop.planner = pl
    return pl


def heavy_planner(run_dir: Path, floor_cfg: dict, *, incumbent: str, t_budget_min: float, t_start: float,
                  timeout_s: float, rungs: list[dict] | None = None, **kw):
    """The heavy stage as a Planner (hybrid+ and ladder, before the search), or None when the route has no
    admitted heavy rung. Its time line is HEAVY_SHARE of the run budget (80% of that, as for every planner), so
    the search keeps at least half; the stage ends with one stack over the best finished experiments."""
    from .menu import MenuRejected, admit
    from .metrics import get_metric
    from .planner import Planner
    from .task import TaskSpec

    run_dir = Path(run_dir)
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    st_path = run_dir / "structure.json"
    structure = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}
    pr_path = run_dir / "profile.json"
    prof = json.loads(pr_path.read_text(encoding="utf-8")) if pr_path.exists() else {}

    def ok(raw: dict) -> bool:
        if not _model_ok(raw):
            return False
        try:
            admit(raw, spec, profile=prof)   # no run_dir: a dry check, the planner admits (and logs) for real
            return True
        except MenuRejected:
            return False

    if rungs is None:  # the fixed rule; an LLM decision (heavy_decision) passes its chosen rungs instead
        rungs = heavy_rungs(spec, structure, floor_cfg, prof, admit_fn=ok)
    if not rungs:
        return None
    prop = LadderProposer(run_dir, rungs, get_metric(spec.metric).sign, subdir=HEAVY_SUBDIR, stack_name=HEAVY_STACK)
    pl = Planner(run_dir, prop, incumbent=incumbent, t_budget_min=HEAVY_SHARE * t_budget_min, t_start=t_start,
                 max_rounds=len(rungs) + 3, diagnostics=False, timeout_s=timeout_s, slots=("A",),
                 max_rejections=10_000, max_empty_rounds=10_000, subdir=HEAVY_SUBDIR, exp_prefix=HEAVY_EXP_PREFIX,
                 hyp_prefix=HEAVY_HYP_PREFIX, **kw)
    pl.source = "heavy"
    prop.planner = pl
    return pl



# ----------------------------------------------------------------------------- backend stage (s84)
# Tables: the incumbent's own features (feature_ops, drop_cols, class_weight) on the other two GBDT backends, each
# with settings that suit it, then one stack of the incumbent and those runs. s83 coupon: 180 of 184
# experiments were LightGBM; CatBoost ran once with the menu default of 100 trees (0.719) and
# XGBoost and a stack never ran. Different backends make different errors, which is what a stack needs.
BACKEND_SUBDIR = "planner_backends"
BACKEND_EXP_PREFIX = "b"
BACKEND_HYP_PREFIX = "hb"
BACKEND_STACK = "backend_stack"
BACKEND_SETTINGS = {
    # native categoricals: CatBoost's ordered target statistics (its main strength) need them, one-hot loses them
    "catboost": {"encoding": "native", "n_estimators": 1500, "learning_rate": 0.05, "num_leaves": 64,
                 "reg_lambda": 3.0, "subsample": 0.8},
    "xgboost": {"encoding": "native", "n_estimators": 800, "learning_rate": 0.03, "num_leaves": 31,
                "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.5, "reg_lambda": 1.0},
    "lightgbm": {"encoding": "native", "n_estimators": 1000, "learning_rate": 0.03, "num_leaves": 31,
                 "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.5},
}
_KEEP = ("feature_ops", "drop_cols", "class_weight")
# s87: each backend rung's timeout is capped at this share of the run budget, split over the rungs. A CatBoost fit
# with categorical columns costs ~15-45 ms per tree whatever the row count (its CTR statistics; 1500 trees on 300
# rows = 22 s here, 65 s on a Ryzen 5 5500), so uncapped, 5 folds could take the whole budget of a short run.
BACKEND_SHARE = 0.25


def backend_rungs(inc_cfg: dict) -> list[dict]:
    """The other two backends over the incumbent's features; [] unless the incumbent is a plain gbdt."""
    if not isinstance(inc_cfg, dict) or inc_cfg.get("family") != "gbdt":
        return []
    cur = inc_cfg.get("backend") or "lightgbm"
    keep = {k: inc_cfg[k] for k in _KEEP if inc_cfg.get(k)}
    return [{"family": "gbdt", "backend": b, **s, **keep, "name": f"backend_{b}"}
            for b, s in BACKEND_SETTINGS.items() if b != cur]


class BackendProposer(LadderProposer):
    """The backend rungs, then one stack of the incumbent (when the stage started) and the rungs that ran."""

    def __init__(self, run_dir: Path, rungs: list[dict], metric_sign: float, base: str):
        super().__init__(run_dir, rungs, metric_sign, subdir=BACKEND_SUBDIR, stack_name=BACKEND_STACK)
        self.base = base

    def next_config(self) -> dict | None:
        for r in self.rungs:
            if r["name"] not in self.used:
                return r
        if self.stack_name in self.used:
            return None
        done = {e for e, _ in self._finished()}
        members = [self.base] + sorted(e for e in done if e.startswith(BACKEND_EXP_PREFIX))
        if len(members) < 2 or self.base not in done:
            return None
        inc = getattr(self.planner, "incumbent", None)
        return {"family": "stack", "members": members, "name": self.stack_name,
                **({"incumbent": inc} if inc in members else {})}


def backend_stage(run_dir: Path, *, incumbent: str, t_budget_min: float, t_start: float, timeout_s: float,
                  log=print) -> dict | None:
    """Run the backend rungs + stack through the planner loop (paired gate against the incumbent, so a rung
    only replaces it when it wins fold by fold). None when the incumbent is not a plain gbdt. Resumable: a
    finished stage returns its summary; a broken one is resumed from its rounds."""
    from .metrics import get_metric
    from .planner import Planner
    from .task import TaskSpec

    run_dir = Path(run_dir)
    summ = run_dir / BACKEND_SUBDIR / "summary.json"
    if summ.exists():
        return json.loads(summ.read_text(encoding="utf-8"))
    p = run_dir / "exps" / incumbent / "config.json"
    inc_cfg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    start = run_dir / BACKEND_SUBDIR / "start.json"   # the base must survive a resume (the incumbent may move)
    if start.exists():
        incumbent = json.loads(start.read_text(encoding="utf-8"))["base"]
        p = run_dir / "exps" / incumbent / "config.json"
        inc_cfg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    rungs = backend_rungs(inc_cfg)
    if not rungs:
        return None
    from .state import atomic_write_json
    start.parent.mkdir(parents=True, exist_ok=True)
    if not start.exists():
        atomic_write_json(start, {"base": incumbent})
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    prop = BackendProposer(run_dir, rungs, get_metric(spec.metric).sign, base=incumbent)
    rung_timeout_s = min(float(timeout_s), BACKEND_SHARE * t_budget_min * 60.0 / len(rungs))
    pl = Planner(run_dir, prop, incumbent=incumbent, t_budget_min=t_budget_min, t_start=t_start,
                 max_rounds=len(rungs) + 2, diagnostics=False, timeout_s=rung_timeout_s, slots=("A",),
                 max_rejections=10_000, max_empty_rounds=10_000, subdir=BACKEND_SUBDIR,
                 exp_prefix=BACKEND_EXP_PREFIX, hyp_prefix=BACKEND_HYP_PREFIX)
    pl.source = "backends"
    prop.planner = pl
    log(f"backends: {[r['backend'] for r in rungs]} over {incumbent}'s features, then a stack"
        f" (timeout {rung_timeout_s / 60:.1f} min per run)")
    s = pl.run()
    return {"base": incumbent, "incumbent": s["incumbent"], "rounds": s["rounds"], "stop_reason": s["stop_reason"],
            "minutes_used": s["minutes_used"]}


def heavy_stage(run_dir: Path, floor_cfg: dict, *, incumbent: str, t_budget_min: float, t_start: float,
                timeout_s: float, log=print, llm=None, **kw) -> dict | None:
    """The gated heavy stage (s81). None when the route has no admitted heavy rung. Otherwise: run the probe (its own
    one-slot planner, no stack), apply escalation_gate against the floor, and run the heavy planner only when the
    gate passes. Returns {"probe": brief, "gate": record, "heavy": summary or None, "incumbent": ...}; the gate record
    is also written to planner_heavy/gate.json (the evidence for the decision)."""
    from .metrics import get_metric
    from .planner import Planner
    from .task import TaskSpec

    run_dir = Path(run_dir)
    hp = heavy_planner(run_dir, floor_cfg, incumbent=incumbent, t_budget_min=t_budget_min, t_start=t_start,
                       timeout_s=timeout_s, **kw)
    if hp is None:
        return None
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))
    st_path, pr_path = run_dir / "structure.json", run_dir / "profile.json"
    structure = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}
    prof = json.loads(pr_path.read_text(encoding="utf-8")) if pr_path.exists() else {}
    sign = get_metric(spec.metric).sign
    out: dict = {"probe": None, "heavy": None, "incumbent": incumbent}
    tried: list[dict] = []
    gate: dict = escalation_gate(run_dir, None, "floor", sign)
    # frozen probe first; if it fails, the small fine-tune (a frozen encoder does not predict fine-tune gains)
    for kind, fn, subdir, ep, hp_ in (("frozen", heavy_probe, PROBE_SUBDIR, PROBE_EXP_PREFIX, PROBE_HYP_PREFIX),
                                      ("finetune", heavy_probe_finetune, PROBE_FT_SUBDIR, PROBE_FT_EXP_PREFIX,
                                       PROBE_FT_HYP_PREFIX)):
        probe = fn(spec, structure, floor_cfg, prof)
        if not probe:
            continue
        probe_exp = _exp_by_name(run_dir, probe["name"])
        if probe_exp is None:
            log(f"heavy: {kind} probe {probe['name']}"
                + (" first" if not tried else f" (the {tried[-1]['kind']} probe did not pass)")
                + f" (evidence gate, > {GATE_SE:g} paired se over the floor)")
            prop = LadderProposer(run_dir, [probe], sign, subdir=subdir, stack_name=None)
            pl = Planner(run_dir, prop, incumbent=out["incumbent"], t_budget_min=HEAVY_SHARE * t_budget_min,
                         t_start=t_start, max_rounds=3, diagnostics=False, timeout_s=timeout_s, slots=("A",),
                         max_rejections=10_000, max_empty_rounds=10_000, subdir=subdir, exp_prefix=ep,
                         hyp_prefix=hp_, **kw)
            pl.source = "probe"
            prop.planner = pl
            s = pl.run()
            out["probe"] = {"rounds": s["rounds"], "stop_reason": s["stop_reason"], "incumbent": s["incumbent"]}
            out["incumbent"] = s["incumbent"]
            probe_exp = _exp_by_name(run_dir, probe["name"])
        gate = escalation_gate(run_dir, probe_exp, "floor", sign)
        tried.append({"kind": kind, "name": probe["name"], **gate})
        if gate["escalate"]:
            break
        log(f"heavy: gate ({kind} probe): {gate['reason']}")
    gate = {**gate, "probes": tried}
    out["gate"] = gate
    (run_dir / HEAVY_SUBDIR).mkdir(parents=True, exist_ok=True)
    (run_dir / HEAVY_SUBDIR / "gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    log(f"heavy: gate: {gate['reason']}")
    if gate["escalate"] and llm is not None:
        # s82: the agent decides whether and what to escalate (proposer + devil's advocate); the rule is the fallback
        dec = llm_heavy_decision(run_dir, spec, structure, prof, floor_cfg, gate, llm, t_budget_min=t_budget_min,
                                 t_start=t_start, log=log)
        out["decision"] = {k: dec.get(k) for k in ("final", "overturned", "error")}
        if dec.get("final") is not None:
            fin = dec["final"]
            if not fin["escalate"]:
                log(f"heavy: the LLM decided not to escalate ({fin['reason'][:200]})")
                return out
            by_id = {o["id"]: o for o in dec["options"]}
            chosen = [{**by_id[c]["cfg"], "name": f"heavy_{k}_{c}", "hypothesis": f"{fin['by']}: {fin['reason']}"}
                      for k, c in enumerate(fin["choose"], 1)]
            hp = heavy_planner(run_dir, floor_cfg, incumbent=out["incumbent"], t_budget_min=t_budget_min,
                               t_start=t_start, timeout_s=timeout_s, rungs=chosen, **kw)
        else:
            log(f"heavy: LLM decision unavailable ({dec.get('error')}); the fixed rule runs")
    if gate["escalate"] and hp is not None:
        log(f"heavy: {len(hp.llm.rungs)} rung(s): {[r['name'] for r in hp.llm.rungs]}")
        hp.incumbent = out["incumbent"]
        s = hp.run()
        out["heavy"] = s
        out["incumbent"] = s["incumbent"]
    return out


def llm_heavy_decision(run_dir: Path, spec, structure: dict, prof: dict, floor_cfg: dict, gate: dict, llm, *,
                       t_budget_min: float, t_start: float, log=print) -> dict:
    """Build the facts (floor + probe scores, gate, time left, admitted options with estimates) and ask the LLM
    (heavy_decision.decide). Cached in planner_heavy/decision.json, so a resumed run never asks twice."""
    import time

    from . import heavy_decision as HD
    from .menu import MenuRejected, admit, load_hardware
    from .planner import TIME_FRACTION

    hdir = Path(run_dir) / HEAVY_SUBDIR
    old = HD.load(hdir)
    if old is not None and old.get("final") is not None:
        return old
    hw = load_hardware()

    def est(raw: dict):
        if not _model_ok(raw):
            return None
        try:
            return admit(raw, spec, hw=hw, profile=prof).estimate
        except MenuRejected:
            return None

    opts = heavy_options(spec, structure, floor_cfg, prof, estimate_fn=est)
    left = TIME_FRACTION * HEAVY_SHARE * t_budget_min - ((time.time() - t_start) / 60.0 if t_start else 0.0)

    def cv(e):
        try:
            c = json.loads((Path(run_dir) / "exps" / e / "cv.json").read_text(encoding="utf-8"))
            r = json.loads((Path(run_dir) / "exps" / e / "result.json").read_text(encoding="utf-8"))
            return {"cv": round(float(c["mean"]), 4), "se": round(float(c["se"]), 4),
                    "model": (r.get("config") or {}).get("family")}
        except (OSError, ValueError, KeyError):
            return None

    f = HD.facts(spec, gate, cv("floor"), cv(gate["probe"]) if gate.get("probe") else None, opts, left, hw)
    if not opts:
        rec = {"facts": f, "final": {"escalate": False, "choose": [], "reason": "no large fine-tune is admitted "
                                     "on this machine", "by": "menu"}, "options": [], "error": None}
    else:
        log(f"heavy: asking the LLM (proposer + devil's advocate) over {len(opts)} option(s): "
            f"{[o['id'] for o in opts]}")
        rec = HD.decide(llm, f, opts, left)
        rec["options"] = [{k: o[k] for k in ("id", "what", "cfg", "est_minutes", "est_vram_gb")} for o in opts]
    if rec.get("final") is not None:
        HD.save(hdir, rec)
        fin = rec["final"]
        log(f"heavy: decision by {fin['by']}: escalate={fin['escalate']} choose={fin['choose']}"
            + (" (the devil's advocate overturned the first call)" if rec.get("overturned") else ""))
    return rec
