"""s82: the LLM decides the heavy stage (proposer + devil's advocate); the fixed rule is the fallback."""
import json
from types import SimpleNamespace

from superagent import heavy_decision as HD
from superagent.llm import LLMError
from test_planner import _run_dir

OPTS = [{"id": "a_big", "what": "big", "cfg": {"family": "gbdt", "n_estimators": 150, "num_leaves": 8},
         "est_minutes": 20.0, "est_vram_gb": 16.0},
        {"id": "b_small", "what": "small", "cfg": {"family": "gbdt", "n_estimators": 80, "num_leaves": 4},
         "est_minutes": 5.0, "est_vram_gb": 6.0}]


class FakeLLM:
    """Scripted replies, one per call; an Exception instance is raised instead."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, role, messages, *, max_tokens=1024, temperature=0.0, purpose="other", schema=None):
        self.calls.append({"role": role, "purpose": purpose, "messages": messages})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(parsed=schema.model_validate(r), error=None)


def _facts():
    return {"floor": {"cv": 0.68}, "probe": {"cv": 0.705}, "evidence_gate": {"gain": 0.024, "se": 0.004},
            "options": [{k: o[k] for k in ("id", "what", "est_minutes", "est_vram_gb")} for o in OPTS]}


def test_clean_choice_drops_unknown_duplicates_and_what_does_not_fit():
    c = HD.clean_choice(True, ["a_big", "zzz", "a_big", "b_small"], OPTS, minutes_left=22.0)
    assert c["choose"] == ["a_big"] and c["escalate"]
    assert [d["id"] for d in c["dropped"]] == ["zzz", "a_big", "b_small"]
    assert not HD.clean_choice(True, ["a_big"], OPTS, minutes_left=10.0)["escalate"]   # nothing fits
    assert not HD.clean_choice(True, [], OPTS, minutes_left=99)["escalate"]


def test_devils_advocate_upholds_and_overturns_only_with_a_number():
    first = {"escalate": True, "choose": ["a_big", "b_small"], "reason": "probe +2.4 at se 0.4"}
    llm = FakeLLM(first, {"objection": "maybe noise", "verdict": "uphold"})
    r = HD.decide(llm, _facts(), OPTS, 60)
    assert r["final"]["choose"] == ["a_big", "b_small"] and r["final"]["by"] == "proposer" and not r["overturned"]
    assert [c["purpose"] for c in llm.calls] == ["heavy_decision", "heavy_critic"]
    assert "DECISION" in llm.calls[1]["messages"][-1]["content"]          # the critic sees the first call
    # revise citing a number -> overturned
    llm = FakeLLM(first, {"objection": "a_big takes 20 min for little", "evidence": "est_minutes 20.0",
                          "verdict": "revise", "choose": ["b_small"], "reason": "cheaper option suffices"})
    r = HD.decide(llm, _facts(), OPTS, 60)
    assert r["overturned"] and r["final"]["choose"] == ["b_small"] and r["final"]["by"] == "devil's advocate"
    # revise without a number -> ignored
    llm = FakeLLM(first, {"objection": "feels risky", "evidence": "", "verdict": "revise", "escalate": False})
    r = HD.decide(llm, _facts(), OPTS, 60)
    assert not r["overturned"] and r["final"]["escalate"] and "critic_ignored" in r
    # critic fails -> the proposer stands; proposer fails -> no decision (the caller runs the rule)
    r = HD.decide(FakeLLM(first, LLMError("down", transient=True)), _facts(), OPTS, 60)
    assert r["final"]["choose"] == ["a_big", "b_small"] and "critic_error" in r
    r = HD.decide(FakeLLM(LLMError("down", transient=True)), _facts(), OPTS, 60)
    assert r["final"] is None and r["error"]


def test_heavy_stage_runs_what_the_llm_chose_and_falls_back_to_the_rule(tmp_path, monkeypatch):
    import superagent.ladder as L
    seen = []

    class FakeHeavy:
        def __init__(self, rungs):
            self.llm = SimpleNamespace(rungs=rungs or [{"name": "heavy_1_rule"}])
            self.incumbent = "floor"

        def run(self):
            seen.append([r["name"] for r in self.llm.rungs])
            return {"rounds": 1, "stop_reason": "done", "incumbent": self.incumbent, "minutes_used": 0.1,
                    "hypotheses": []}

    def fake_planner(*a, rungs=None, **k):
        if rungs is not None:
            assert all(r["hypothesis"] for r in rungs)        # the LLM's reasoning travels with the rung
        return FakeHeavy(rungs)

    monkeypatch.setattr(L, "heavy_planner", fake_planner)
    monkeypatch.setattr(L, "heavy_options", lambda *a, **k: [dict(o) for o in OPTS])
    monkeypatch.setattr(L, "heavy_probe", lambda *a, **k: {"family": "gbdt", "n_estimators": 150, "num_leaves": 8,
                                                          "name": "probe_trees"})
    monkeypatch.setattr(L, "heavy_probe_finetune", lambda *a, **k: None)
    kw = dict(incumbent="floor", t_budget_min=600, t_start=None, timeout_s=300, log=lambda m: None)

    # 1) the LLM picks b_small only (the critic upholds) -> exactly that rung runs; decision.json written
    run = _run_dir(tmp_path / "pick", n=400)
    llm = FakeLLM({"escalate": True, "choose": ["b_small"], "reason": "probe +2 at 5 se; small is enough"},
                  {"objection": "could be noise", "verdict": "uphold"})
    out = L.heavy_stage(run, {"family": "linear"}, llm=llm, **kw)
    assert out["gate"]["escalate"] and seen[-1] == ["heavy_1_b_small"]
    dec = json.loads((run / "planner_heavy" / "decision.json").read_text(encoding="utf-8"))
    assert dec["final"]["choose"] == ["b_small"] and dec["first"] and dec["critic"]
    # resume: no further LLM call, the cached decision is reused
    calls = len(llm.calls)
    L.heavy_stage(run, {"family": "linear"}, llm=llm, **kw)
    assert len(llm.calls) == calls and seen[-1] == ["heavy_1_b_small"]

    # 2) the LLM declines -> no heavy rung runs
    run2 = _run_dir(tmp_path / "decline", n=400)
    n = len(seen)
    out2 = L.heavy_stage(run2, {"family": "linear"}, llm=FakeLLM({"escalate": False, "reason": "gain small"},
                                                                 {"objection": "x", "verdict": "uphold"}), **kw)
    assert out2["heavy"] is None and len(seen) == n and out2["decision"]["final"]["escalate"] is False

    # 3) LLM down -> the fixed rule runs
    run3 = _run_dir(tmp_path / "down", n=400)
    out3 = L.heavy_stage(run3, {"family": "linear"}, llm=FakeLLM(LLMError("down", transient=True)), **kw)
    assert seen[-1] == ["heavy_1_rule"] and out3["decision"]["error"]

    # 4) no LLM (ladder strategy) -> the fixed rule, no decision record
    run4 = _run_dir(tmp_path / "ladder", n=400)
    out4 = L.heavy_stage(run4, {"family": "linear"}, **kw)
    assert seen[-1] == ["heavy_1_rule"] and "decision" not in out4
    assert not (run4 / "planner_heavy" / "decision.json").exists()


def test_heavy_options_per_route_and_estimates():
    import superagent.ladder as L
    from test_search import _spec
    spec = _spec(["a", "b"], text=("a", "b"))
    floor = {"family": "pair_tfidf", "a": "a", "b": "b"}
    pair = L.heavy_options(spec, {}, floor, {}, estimate_fn=lambda raw: {"minutes": 30.0, "vram_gb": 13.0})
    ids = [o["id"] for o in pair]
    assert len(ids) == 4 and sum("cross" in i for i in ids) == 1 and all(o["est_minutes"] == 30.0 for o in pair)
    # the menu refuses one (None) -> it is not offered
    some = L.heavy_options(spec, {}, floor, {},
                           estimate_fn=lambda raw: None if raw.get("mode") == "cross" else {"minutes": 1})
    assert len(some) == 3 and not any("cross" in o["id"] for o in some)
    assert L.heavy_options(spec, {}, {"family": "gbdt"}, {}) == []                 # tables: none
    assert len(L.heavy_options(spec, {}, {"family": "embed_image"}, {})) == 2
    assert len(L.heavy_options(spec, {}, {"family": "tfidf_linear"}, {})) == 3


def test_gate_facts_state_the_measured_strength_not_the_threshold():
    g = HD._gate_facts({"gain": 0.0239, "se": 0.0041, "n_se": 1.0, "escalate": True, "basis": "paired folds"})
    assert g["gain_measured_in_standard_errors"] == 5.8 and g["threshold_to_pass_in_standard_errors"] == 1.0
    assert "n_se" not in g
