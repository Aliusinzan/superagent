"""Gate 2A planner fixes, second pass (s43). The s42 headlines run confirmed nothing because (A) proposals the
menu rewrites (pairwise difference + tfidf -> pair_tfidf) were refused as bare "duplicate" without naming the
match, and every refusal was listed twice in the next prompt; (B) plain text encoders over both sides of an
antisymmetric pair ran (finetune_text joined: -12 pts); (C) the prompt listed families the data cannot feed and no
encoder names or structure hints; (D) three cheap empty rounds ended a 60-min search at 10 min. Offline."""
import json

import pytest

from superagent import menu as M
from superagent import planner as PL
from superagent.state import append_jsonl, read_jsonl
from superagent.task import TaskSpec
from test_menu import CONFIG_ON, HW, no_compute  # noqa: F401 - fixture
from test_planner import GBDT, SWITCHES, _client, _reply, _run_dir, stub  # noqa: F401 - fixture
from test_planner_gate2a import ANTI, NOT_ANTI, _admit, _pair_spec


# ---- B: plain text encoders over an antisymmetric pair ------------------------------------------------------

@pytest.mark.parametrize("fam", ["embed_linear", "finetune_text"])
def test_plain_encoder_over_antisymmetric_binary_pair_is_wrapped(fam, no_compute):  # noqa: F811
    """s77: rewritten into pairwise difference over the same base (shared knobs on the wrapper), not refused."""
    adm = _admit({"family": fam, "model": "BAAI/bge-small-en-v1.5", "seed": 7, "class_weight": "balanced",
                  "name": "x"}, ANTI)
    c = adm.config
    assert c.family == "pairwise" and c.mode == "difference" and (c.a, c.b) == ("a", "b")
    assert c.base.family == fam and c.base.model == "BAAI/bge-small-en-v1.5"
    assert (c.seed, c.class_weight, c.name) == (7, "balanced", "x") and c.base.seed == 42
    assert "rewritten to pairwise difference" in adm.estimate["pair_wrap"]


@pytest.mark.parametrize("fam", ["embed_linear", "finetune_text"])
def test_plain_encoder_over_antisymmetric_multiclass_pair_refused(fam, no_compute):  # noqa: F811
    import dataclasses
    spec = dataclasses.replace(_pair_spec(), classes=[0, 1, 2])
    assert spec.n_classes == 3
    with pytest.raises(M.MenuRejected) as e:
        _admit({"family": fam, "model": "BAAI/bge-small-en-v1.5"}, ANTI, spec)
    assert e.value.stage == "data" and "antisymmetric" in e.value.reason
    assert '"family": "pairwise"' in e.value.reason and fam in e.value.reason


@pytest.mark.parametrize("profile", [None, NOT_ANTI])
def test_plain_encoder_guard_needs_the_structure_flag(profile, no_compute):  # noqa: F811
    try:
        _admit({"family": "finetune_text", "model": "BAAI/bge-small-en-v1.5"}, profile)
    except M.MenuRejected as e:      # weights may be missing on a test machine; never the pair-order refusal
        assert "antisymmetric" not in e.reason


def test_plain_encoder_passes_when_other_text_carries_signal(no_compute):  # noqa: F811
    spec = _pair_spec(text=("a", "b", "c"), feats=("a", "b", "c"))
    try:
        _admit({"family": "embed_linear", "model": "BAAI/bge-small-en-v1.5"}, ANTI, spec)
    except M.MenuRejected as e:
        assert "antisymmetric" not in e.reason


def test_pairwise_cross_over_finetune_not_pair_refused(no_compute):  # noqa: F811
    raw = {"family": "pairwise", "mode": "cross", "a": "a", "b": "b",
           "base": {"family": "finetune_text", "model": "BAAI/bge-small-en-v1.5"}}
    try:
        _admit(raw, ANTI)
    except M.MenuRejected as e:
        assert "antisymmetric" not in e.reason


# ---- C: data-fitted menu, encoders, structure hints ----------------------------------------------------------

def test_family_fit_text_pair():
    fit = M.family_fit(_pair_spec(), {"structure": {"parallel_inputs": [["a", "b", "text"]]}})
    assert fit["embed_image"] == "hide" and fit["image_cnn"] == "hide"
    assert fit["gbdt"] == "pair_base" and fit["linear"] == "pair_base"
    assert fit["pairwise"] == "ok" and fit["stack"] == "ok" and fit["tfidf_linear"] == "ok"


def test_family_fit_tabular_without_pair():
    spec = TaskSpec(task_dir="synthetic", modality="tabular", target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=["x", "c"], text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": 100})
    fit = M.family_fit(spec, {"structure": {"parallel_inputs": []}})
    assert fit["gbdt"] == "ok" and fit["linear"] == "ok"
    assert fit["tfidf_linear"] == "hide" and fit["finetune_text"] == "hide" and fit["pairwise"] == "hide"
    assert fit["embed_image"] == "hide"


def test_menu_digest_fitted_to_the_task():
    s = PL.menu_digest(CONFIG_ON, _pair_spec(), {"structure": {"parallel_inputs": [["a", "b", "text"]]}})
    assert "family=embed_image" not in s and "family=image_cnn" not in s
    assert "family=gbdt (no tabular columns here" in s and "family=pairwise:" in s
    assert "ENCODERS for `model`" in s or not M.usable_encoders(_pair_spec())["text"]
    assert "family=embed_image" in PL.menu_digest(CONFIG_ON)            # no spec: unchanged


def test_admissible_hints_only_on_antisymmetric_text_pair():
    h = M.admissible_hints(_pair_spec(), ANTI)["antisymmetric_text_pair"]
    assert h["pair"] == ["a", "b"] and any("finetune_text" in x for x in h["admitted"])
    assert any("stack" in x for x in h["admitted"]) and h["refused"]
    assert M.admissible_hints(_pair_spec(), NOT_ANTI) == {} and M.admissible_hints(_pair_spec(), None) == {}


# ---- A: duplicate refusals name the match; refusals listed once -------------------------------------------

def test_duplicate_refusal_names_the_experiment(tmp_path, stub):  # noqa: F811
    run = _run_dir(tmp_path)                                  # floor = {"family": "linear"}
    stub.script = [_reply(config={"family": "linear"}, gain=0.01), _reply("stop")]
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES)
    rec = pl.step()
    reason = rec["proposals"][0]["reason"]
    assert reason.startswith("duplicate: same runner config as experiment floor (linear")
    assert "Change the family" in reason


def test_refusals_are_listed_once(tmp_path, stub):  # noqa: F811
    run = _run_dir(tmp_path)
    bad = {"family": "tfidf_linear"}                          # no text column -> menu refusal
    stub.script = [_reply(config=dict(bad, C=0.1)), _reply(config=dict(bad, C=0.2)),
                   _reply(config=dict(bad, C=0.3)), _reply(config=dict(bad, C=0.4))]
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES)
    pl.step()
    assert len(pl.failed) == 2
    pl.step()
    assert len(pl.failed) == 4
    assert [f["config"]["C"] for f in pl.failed] == [0.1, 0.2, 0.3, 0.4]
    assert len(PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES).failed) == 4   # resume: same list


def test_leaderboard_shows_the_config_as_proposed(tmp_path, stub):  # noqa: F811
    run = _run_dir(tmp_path)
    prop = {"family": "pairwise", "mode": "difference", "a": "x1", "b": "x2", "base": {"family": "linear"}}
    append_jsonl(run / "hypotheses.jsonl", {"id": "h00", "status": "open", "exp_id": "floor",
                                            "proposed_config": prop, "config": {"family": "linear"}})
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES)
    row = pl.leaderboard()[0]
    assert row["exp_id"] == "floor" and row["proposed_as"] == prop
    top = pl.compressed_state()["leaderboard_top5"][0]
    assert isinstance(top["proposed_as"], str) and "pairwise" in top["proposed_as"]


def test_bare_pair_tfidf_floor_matches_its_menu_form(no_compute):  # noqa: F811
    raw = {"family": "pairwise", "mode": "difference", "a": "a", "b": "b", "base": {"family": "tfidf_linear", "C": 1.0}}
    runner = _admit(raw, ANTI).runner
    assert runner["family"] == "pair_tfidf"
    floor_keys = PL.normalised_keys({"family": "pair_tfidf", "a": "a", "b": "b", "name": "floor_pair_tfidf"})
    assert PL.config_key({k: v for k, v in runner.items() if k != "hypothesis"}) in floor_keys


# ---- D: empty rounds fall back to the ladder ---------------------------------------------------------------

class _Fallback:
    def __init__(self, rungs):
        self.rungs, self.used, self.planner = list(rungs), set(), None

    def next_config(self):
        for r in self.rungs:
            if r["name"] not in self.used:
                return r
        return None


def test_empty_round_runs_the_fallback(tmp_path, stub):  # noqa: F811
    run = _run_dir(tmp_path)
    bad = {"family": "tfidf_linear"}
    stub.script = [_reply(config=dict(bad, C=c)) for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1)]
    fb = _Fallback([{**bad, "name": "ladder_1_bad"},              # refused by the menu: skipped quietly
                    {**GBDT, "name": "ladder_2_gbdt"}])
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES, fallback=fb)
    rec = pl.step()
    assert rec["chosen"] is not None and rec["proposals"][-1]["slot"] == "fallback"
    assert pl.empty_rounds == 0 and rec["attempt"]["family"] == "gbdt"
    assert [f["config"].get("C") for f in pl.failed] == [0.1, 0.2]      # only the LLM's refusals
    hyp = [h for h in read_jsonl(run / "hypotheses.jsonl") if h["status"] == "open"]
    assert hyp[0]["source"] == "ladder" and hyp[0]["config"]["name"] == "ladder_2_gbdt"
    out = pl.run()                                              # fallback used up: the empty-round stop fires
    assert out["stop_reason"].startswith(f"{PL.EMPTY_ROUNDS} rounds in a row with nothing run")
    assert out["rounds"] == 1 + PL.EMPTY_ROUNDS


def test_stop_answer_does_not_trigger_the_fallback(tmp_path, stub):  # noqa: F811
    run = _run_dir(tmp_path)
    stub.script = [_reply(config={"family": "tfidf_linear"}), _reply("stop")]     # refused + stop: no fallback
    fb = _Fallback([{**GBDT, "name": "ladder_1_gbdt"}])
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES, fallback=fb)
    rec = pl.step()
    assert rec["chosen"] is None and fb.used == set() and pl.empty_rounds == 1


def test_ladder_fallback_skips_run_rungs(tmp_path):
    from superagent.ladder import LadderProposer
    run = tmp_path / "run"
    (run / "exps" / "l01").mkdir(parents=True)
    (run / "exps" / "l01" / "config.json").write_text(json.dumps({"name": "r1"}), encoding="utf-8")
    fb = LadderProposer(run, [{"family": "linear", "name": "r1"}, {"family": "gbdt", "name": "r2"}], 1.0,
                        subdir="planner")
    assert fb.next_config()["name"] == "r2"
