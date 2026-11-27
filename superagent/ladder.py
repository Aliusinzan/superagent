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

    def __init__(self, run_dir: Path, rungs: list[dict], metric_sign: float, subdir: str = SUBDIR):
        self.run_dir = Path(run_dir)
        self.rungs = list(rungs)
        self.sign = float(metric_sign)
        self.subdir = subdir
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
        if "ladder_stack" not in self.used:
            members = [e for e, _ in self._finished()][:STACK_MAX_MEMBERS]
            if len(members) >= 2:
                cfg = {"family": "stack", "members": members, "name": "ladder_stack"}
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
