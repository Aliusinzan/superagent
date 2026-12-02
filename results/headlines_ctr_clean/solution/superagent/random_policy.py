"""Random policy mode (module 4.1, ablation arm): menu configs sampled uniformly, no LLM calls.

The arm answers "does the planner's judgement beat chance under the same budget?". It runs through the same
planner loop as the LLM, so every sample passes `menu.admit`, the duplicate and time checks, is recorded in
`hypotheses.jsonl` and judged by the S7 paired gate; final selection (selection.py) is unchanged.

Sampling, per round:
  1. family: uniform over the families eligible for this task. A family is eligible when a sample of it passes
     `menu.admit` (switches, data fit from the task's structure, built, hardware). `stack` joins once two
     non-stack experiments have finished. No task identity is involved anywhere.
  2. knobs: each knob uniform over a fixed grid per family (`GRIDS`), the same for every task. Pairwise sides come
     from `structure.json` `parallel` pairs. Tabular families add the detector's ordinal maps with probability 1/2.
  3. a sample that is refused, a duplicate of a run or queued config, or estimated over the minutes left is
     redrawn (up to `MAX_TRIES` per family); a family with no usable sample is skipped for the round.
The draw is seeded by (seed, round), so a resumed run proposes the same configs.

Budget: the planner's round limit (`planner.MAX_ROUNDS`) and the same time budget and 80% stop line. The planner's
"4 non-confirmed rounds in a row" stop is not applied: it encodes the planner's judgement that it has run out of
ideas, which a random policy does not have. One proposal (slot) per round, one experiment per round, as the planner.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .ladder import _Result  # same result shape as the LLM client's chat()

SUBDIR = "planner_random"
from .encoders import REGISTRY as ENCODERS

EXP_PREFIX = "r"
HYP_PREFIX = "hr"
MAX_TRIES = 12
STACK_MAX_MEMBERS = 6
ORDINAL_OPS_MAX = 20

_GBDT = {
    "backend": ["lightgbm", "xgboost", "catboost"],
    "n_estimators": [100, 300, 600, 1000],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "num_leaves": [15, 31, 63, 127],
    "min_child_samples": [5, 20, 50, 100],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 10.0],
    "encoding": ["native", "ordinal", "onehot"],
    "class_weight": ["none", "balanced"],
}
TEXT_ENCODERS = sorted(m for m, i in ENCODERS.items() if i["kind"] == "text" and not i.get("finetune_only"))
IMAGE_ENCODERS = sorted(m for m, i in ENCODERS.items() if i["kind"] == "image")
GRIDS: dict[str, dict[str, list]] = {
    "gbdt": _GBDT,
    "mixed_gbdt": {**_GBDT, "svd_dims": [32, 64, 128]},
    "linear": {"C": [0.01, 0.1, 1.0, 10.0, 100.0], "penalty": ["l2", "l1"],
               "scaling": ["standard", "quantile", "none"], "encoding": ["onehot", "ordinal"],
               "class_weight": ["none", "balanced"]},
    "tfidf_linear": {"C": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0], "word_ngrams": [None, [1, 1], [1, 2], [1, 3]],
                     "char_ngrams": [None, [2, 4], [3, 5], [2, 6]], "max_features": [50_000, 200_000, 500_000],
                     "class_weight": ["none", "balanced"]},
    "image_cnn": {"size": [64, 96, 128], "width": [16, 32, 64], "epochs": [15, 30, 60], "batch_size": [32, 64],
                  "lr": [1e-3, 2e-3, 5e-3], "dropout": [0.1, 0.3, 0.5]},
    "image_hist": {"size": [32, 64, 128], "C": [0.1, 1.0, 10.0]},
    "embed_linear": {"model": TEXT_ENCODERS, "max_len": [128, 256, 512], "C": [0.01, 0.1, 1.0, 10.0],
                     "class_weight": ["none", "balanced"]},
    "embed_image": {"model": IMAGE_ENCODERS, "size": [224, 288], "C": [0.01, 0.1, 1.0, 10.0],
                    "class_weight": ["none", "balanced"]},
    "finetune_text": {"model": TEXT_ENCODERS, "max_len": [128, 256, 512], "epochs": [2, 3, 4, 5],
                      "lr": [1e-5, 2e-5, 3e-5, 5e-5], "class_weight": ["none", "balanced"]},
    "finetune_image": {"model": IMAGE_ENCODERS, "epochs": [5, 10, 20], "lr": [3e-5, 1e-4, 3e-4],
                       "augment": ["light", "standard", "strong"], "class_weight": ["none", "balanced"]},
    "pairwise": {"mode": ["difference", "siamese", "cross"]},
    "stack": {"C": [0.1, 1.0, 10.0]},
}
FAMILIES = sorted(GRIDS)  # menu families with a built runner (tabpfn joins when built)
PAIR_BASES = {"text": [("tfidf_linear", "tfidf"), ("embed_linear", "tfidf"), ("finetune_text", "tfidf"),
                       ("linear", "stats"), ("gbdt", "stats")],
              "tabular": [("linear", "tfidf"), ("gbdt", "tfidf")]}


def _draw(rng: random.Random, grid: dict[str, list]) -> dict:
    return {k: rng.choice(v) for k, v in grid.items()}


class RandomProposer:
    """Planner-compatible proposer (the LLM client's `chat` interface) that samples menu configs uniformly."""

    ledger = None  # no money is spent

    def __init__(self, run_dir: Path, spec, structure: dict, profile: dict | None, seed: int = 42,
                 hw: dict | None = None, switches: dict | None = None):
        self.run_dir = Path(run_dir)
        self.spec, self.structure, self.profile = spec, structure or {}, profile or None
        self.seed = int(seed)
        self.hw, self.switches = hw, switches
        self.planner = None  # set by random_planner: round number, executed keys, minutes left
        self.calls = 0
        self.eligible = self._eligible()

    # ---- sampling ---------------------------------------------------------------------
    def _ordinal_ops(self) -> list[dict]:
        return [{"op": "ordinal_map", "col": o["column"], "order": o["order"]}
                for o in (self.structure.get("ordinal") or [])
                if o.get("column") in self.spec.feature_cols][:ORDINAL_OPS_MAX]

    def _pairs(self) -> list[dict]:
        feats = set(self.spec.feature_cols)
        return [p for p in (self.structure.get("parallel") or [])
                if p.get("a") in feats and p.get("b") in feats and p.get("kind") in PAIR_BASES]

    def _finished(self) -> list[str]:
        out = []
        for d in sorted((self.run_dir / "exps").glob("*")):
            try:
                res = json.loads((d / "result.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if res.get("status") == "ok" and (res.get("config") or {}).get("family") != "stack" \
                    and (d / "oof.npy").exists():
                out.append(d.name)
        return out

    def sample(self, family: str, rng: random.Random) -> dict | None:
        """One raw menu config of `family` (None when the family has nothing to sample from here)."""
        cfg = {"family": family, **_draw(rng, GRIDS[family])}  # GBDT device stays the default (cpu)
        if family == "tfidf_linear" and cfg["word_ngrams"] is None and cfg["char_ngrams"] is None:
            cfg["word_ngrams"] = [1, 2]
        if family in ("gbdt", "mixed_gbdt", "linear"):
            ops = self._ordinal_ops()
            if ops and rng.random() < 0.5:
                cfg["feature_ops"] = ops
        if family == "pairwise":
            pairs = self._pairs()
            if not pairs:
                return None
            p = rng.choice(pairs)
            base_fam, repr_ = rng.choice(PAIR_BASES[p["kind"]])
            base = {"family": base_fam, **{k: v for k, v in _draw(rng, GRIDS[base_fam]).items()
                                           if k != "class_weight"}}
            if base_fam == "tfidf_linear" and base["word_ngrams"] is None and base["char_ngrams"] is None:
                base["word_ngrams"] = [1, 2]
            cfg.update(a=p["a"], b=p["b"], base=base, text_repr=repr_)
        if family == "stack":
            fin = self._finished()
            if len(fin) < 2:
                return None
            k = rng.randint(2, min(STACK_MAX_MEMBERS, len(fin)))
            cfg["members"] = sorted(rng.sample(fin, k))
            inc = getattr(self.planner, "incumbent", None)
            if inc in cfg["members"]:
                cfg["incumbent"] = inc
        return cfg

    def _admit(self, raw: dict):
        from .menu import MenuRejected, admit
        try:
            return admit(raw, self.spec, hw=self.hw, switches=self.switches, profile=self.profile)
        except MenuRejected:
            return None

    def _eligible(self) -> list[str]:
        """Families with at least one admissible sample for this task (stack is checked per round)."""
        out = []
        rng = random.Random(f"random_policy:{self.seed}:eligible")
        for fam in FAMILIES:
            if fam == "stack":
                out.append(fam)
                continue
            for _ in range(MAX_TRIES):
                raw = self.sample(fam, rng)
                if raw is None:
                    break
                if self._admit(raw) is not None:
                    out.append(fam)
                    break
        return out

    def propose(self, round_no: int) -> dict | None:
        from .planner import config_key
        rng = random.Random(f"random_policy:{self.seed}:{round_no}")
        pl = self.planner
        seen = (pl._executed_keys() | {q["key"] for q in pl.queue}) if pl is not None else set()
        left = pl.minutes_left() if pl is not None else float("inf")
        fams = list(self.eligible)
        rng.shuffle(fams)  # uniform family; the next ones are the fallbacks when a family has no usable sample
        for fam in fams:
            for _ in range(MAX_TRIES):
                raw = self.sample(fam, rng)
                if raw is None:
                    break
                adm = self._admit(raw)
                if adm is None or config_key(adm.runner) in seen:
                    continue
                minutes = adm.estimate.get("minutes")
                if minutes is not None and minutes > left:
                    continue
                return {**raw, "name": f"random_{round_no:02d}_{fam}"}
        return None

    def chat(self, role: str, messages: list[dict], **kw) -> _Result:
        from .planner import Proposal
        self.calls += 1
        rno = (self.planner.round + 1) if self.planner is not None else self.calls
        cfg = self.propose(rno)
        if cfg is None:
            return _Result(parsed=Proposal(action="stop", evidence="random policy: no admissible new config"))
        return _Result(parsed=Proposal(action="experiment", config=cfg, predicted_gain=0.001,
                                       hypothesis=f"random policy sample {cfg['name']}",
                                       evidence="uniform sample from the menu (ablation arm 4.1)"))


def random_planner(run_dir: Path, *, incumbent: str, t_budget_min: float, t_start: float, timeout_s: float,
                   seed: int = 42, **kw):
    """A Planner driven by the random policy: one slot, no diagnostics, the planner's round limit."""
    from .planner import MAX_ROUNDS, Planner
    from .task import TaskSpec

    run_dir = Path(run_dir)
    spec = TaskSpec.from_json((run_dir / "spec.json").read_text(encoding="utf-8"))

    def rd(name):
        p = run_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    prop = RandomProposer(run_dir, spec, rd("structure.json"), rd("profile.json"), seed=seed,
                          hw=kw.get("hw"), switches=kw.get("switches"))
    pl = Planner(run_dir, prop, incumbent=incumbent, t_budget_min=t_budget_min, t_start=t_start,
                 max_rounds=MAX_ROUNDS, diagnostics=False, timeout_s=timeout_s, slots=("A",),
                 max_rejections=10_000, max_empty_rounds=10_000, subdir=SUBDIR, exp_prefix=EXP_PREFIX,
                 hyp_prefix=HYP_PREFIX, **kw)
    pl.source = "random"
    prop.planner = pl
    return pl
