"""Gate 2A fixes (s41): the s34 live runs confirmed nothing because (1) on an antisymmetric pair the planner
spent rounds on order-free TF-IDF configs (chance accuracy), (2) rounds with nothing run counted as refuted, and
(3) four misses in a row ended a 60-min search after ~13 min. Offline: menu checks + the stub LLM."""
import json

import pytest

from superagent import menu as M
from superagent import planner as PL
from superagent.task import TaskSpec
from test_menu import CONFIG_ON, HW, no_compute  # noqa: F401 - fixture
from test_planner import SWITCHES, _client, _reply, _run_dir, stub  # noqa: F401 - fixture

ANTI = {"structure": {"antisymmetry": {"pair": ["a", "b"], "positive_share": 0.5, "balanced": True,
                                       "swapped_rows": 0, "swapped_flip_rate": None, "antisymmetric": True}}}
NOT_ANTI = {"structure": {"antisymmetry": {**ANTI["structure"]["antisymmetry"], "antisymmetric": False}}}


def _pair_spec(text=("a", "b"), feats=("a", "b")):
    return TaskSpec(task_dir="synthetic", modality="text", target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=list(feats), text_cols=list(text), image_col=None, id_col=None, has_val=False,
                    n_rows={"train": 5000})


def _admit(raw, profile, spec=None):
    return M.admit(raw, spec or _pair_spec(), hw=HW, switches=CONFIG_ON, profile=profile)


ORDER_FREE = [
    {"family": "tfidf_linear"},
    {"family": "pairwise", "mode": "cross", "a": "a", "b": "b", "base": {"family": "tfidf_linear"}},
    {"family": "pairwise", "mode": "cross", "a": "b", "b": "a", "base": {"family": "tfidf_linear"}},
]
ORDER_AWARE = [
    {"family": "pairwise", "mode": "difference", "a": "a", "b": "b", "base": {"family": "tfidf_linear"}},
    {"family": "pairwise", "mode": "siamese", "a": "a", "b": "b", "base": {"family": "tfidf_linear"}},
]


@pytest.mark.parametrize("raw", ORDER_FREE)
def test_order_free_configs_refused_on_antisymmetric_pair(raw, no_compute):  # noqa: F811
    with pytest.raises(M.MenuRejected) as e:
        _admit(raw, ANTI)
    assert e.value.stage == "data" and "antisymmetric" in e.value.reason and "difference" in e.value.reason


@pytest.mark.parametrize("raw", ORDER_AWARE)
def test_order_aware_configs_pass_on_antisymmetric_pair(raw, no_compute):  # noqa: F811
    assert _admit(raw, ANTI).runner


@pytest.mark.parametrize("profile", [None, {}, NOT_ANTI])
def test_guard_needs_the_structure_flag(profile, no_compute):  # noqa: F811
    for raw in ORDER_FREE:
        assert _admit(raw, profile).runner


def test_tfidf_linear_passes_when_other_text_carries_signal(no_compute):  # noqa: F811
    spec = _pair_spec(text=("a", "b", "c"), feats=("a", "b", "c"))
    assert _admit({"family": "tfidf_linear"}, ANTI, spec).runner


def test_refusal_logged(tmp_path, no_compute):  # noqa: F811
    with pytest.raises(M.MenuRejected):
        M.admit({"family": "tfidf_linear"}, _pair_spec(), run_dir=tmp_path, hw=HW, switches=CONFIG_ON,
                profile=ANTI)
    rec = json.loads((tmp_path / "menu_refusals.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["decision"] == "rejected" and "antisymmetric" in rec["reason"]


# ---- planner stop rules ----------------------------------------------------------------------------------

def test_rejection_limit_scales_with_time_used(tmp_path, stub):  # noqa: F811
    run = _run_dir(tmp_path)
    now = [1000.0]
    pl = PL.Planner(run, _client(tmp_path, stub), t_budget_min=60, t_start=1000.0, clock=lambda: now[0],
                    switches=SWITCHES)
    now[0] += 13 * 60                                         # s34: ~13 of 60 minutes used
    assert pl.rejection_limit() == 2 * PL.MAX_REJECTIONS
    pl.rejections = PL.MAX_REJECTIONS
    assert pl.stop_reason() is None
    pl.rejections = 2 * PL.MAX_REJECTIONS
    assert "non-confirmed" in pl.stop_reason()
    now[0] = 1000.0 + PL.EARLY_SHARE * 60 * 60                # half the budget used: the plain limit
    pl.rejections = PL.MAX_REJECTIONS
    assert pl.rejection_limit() == PL.MAX_REJECTIONS and "non-confirmed" in pl.stop_reason()
    assert stub.requests == []


def test_rounds_with_nothing_run_are_not_refutations(tmp_path, stub):  # noqa: F811
    """Every proposal refused by the menu: no experiment runs, no hypothesis is written, the rejection count
    stays 0, and the loop stops after EMPTY_ROUNDS such rounds (not by the non-confirmed rule)."""
    run = _run_dir(tmp_path)
    bad = {"family": "tfidf_linear"}                          # the task has no text column -> menu refusal
    stub.script = [_reply(config=dict(bad, C=c), gain=0.01) for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES)
    out = pl.run()
    assert out["rounds"] == PL.EMPTY_ROUNDS and pl.rejections == 0
    assert out["stop_reason"].startswith(f"{PL.EMPTY_ROUNDS} rounds in a row with nothing run")
    assert not (run / "hypotheses.jsonl").exists() or not (run / "hypotheses.jsonl").read_text(encoding="utf-8")
    # resume restores the counter from rounds.jsonl
    pl2 = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES)
    assert pl2.empty_rounds == PL.EMPTY_ROUNDS and pl2.step() is None


def test_an_executed_round_resets_the_empty_count(tmp_path, stub):  # noqa: F811
    run = _run_dir(tmp_path)
    bad = {"family": "tfidf_linear"}
    gbdt = {"family": "gbdt", "n_estimators": 150, "num_leaves": 8, "learning_rate": 0.1}
    stub.script = [_reply(config=dict(bad, C=0.1)), _reply(config=dict(bad, C=0.2)),       # round 1: empty
                   _reply(config=gbdt, gain=0.2), _reply("stop")]                         # round 2: runs
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES)
    assert pl.step()["chosen"] is None and pl.empty_rounds == 1 and pl.rejections == 0
    rec = pl.step()
    assert rec["chosen"] is not None and pl.empty_rounds == 0 and rec["empty_rounds"] == 0
