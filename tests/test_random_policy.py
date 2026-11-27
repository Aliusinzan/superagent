"""4.1 random policy mode + 4.2 planner without diagnostics."""
import json
from types import SimpleNamespace

import pytest

from superagent import cli
from superagent import random_policy as RP
from superagent.menu import admit
from superagent.planner import MAX_ROUNDS
from superagent.state import read_jsonl
from test_llm_ledger import MODELS, PRICES_YAML, Stub
from test_planner import GBDT, _reply, _run_dir
from test_search import _check_submission, _task


@pytest.fixture
def no_catboost(monkeypatch):
    """CatBoost fits cost ~17 s each even on a few hundred rows; the tests sample LightGBM and XGBoost only."""
    for fam in ("gbdt", "mixed_gbdt"):
        monkeypatch.setitem(RP.GRIDS, fam, {**RP.GRIDS[fam], "backend": ["lightgbm", "xgboost"]})


def test_eligible_families_follow_the_data_and_samples_are_admissible(tmp_path):
    run = _run_dir(tmp_path, n=300)
    prop = RP.RandomProposer(run, _spec(run),
                             json.loads((run / "structure.json").read_text(encoding="utf-8")), None)
    assert set(prop.eligible) == {"gbdt", "linear", "stack"}          # tabular task: no text/image/pair families
    a, b = prop.propose(1), prop.propose(1)
    assert a == b and a["name"].startswith("random_01_")                # seeded by (seed, round): resumable
    seen = {json.dumps(prop.propose(r), sort_keys=True) for r in range(1, 9)}
    assert len(seen) > 4                                                # different rounds, different samples
    for r in range(1, 9):
        cfg = prop.propose(r)
        assert cfg["family"] != "stack"                                 # only the floor has finished so far
        admit(cfg, prop.spec)                                           # never raises


def _spec(run):
    from superagent.task import TaskSpec
    return TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))


def test_pairwise_sides_come_from_structure_and_stack_from_finished_runs(tmp_path):
    prop = RP.RandomProposer.__new__(RP.RandomProposer)
    prop.spec = SimpleNamespace(feature_cols=["left", "right", "n"], text_cols=["left", "right"])
    prop.structure = {"parallel": [{"a": "left", "b": "right", "kind": "text"}]}
    prop.run_dir, prop.planner = tmp_path, None
    import random
    rng = random.Random(0)
    for _ in range(10):
        cfg = prop.sample("pairwise", rng)
        assert (cfg["a"], cfg["b"]) == ("left", "right")
        assert (cfg["base"]["family"] in ("tfidf_linear", "embed_linear", "finetune_text")) == (cfg["text_repr"] == "tfidf")
    assert prop.sample("stack", rng) is None                            # no finished experiments
    prop.structure = {}
    assert prop.sample("pairwise", rng) is None                         # no parallel columns: nothing to pair


def test_random_planner_gates_every_sample_without_llm(tmp_path, no_catboost):
    run = _run_dir(tmp_path, n=400)
    pl = RP.random_planner(run, incumbent="floor", t_budget_min=60, t_start=None, timeout_s=300)
    assert pl.max_rounds == MAX_ROUNDS and pl.max_rejections > MAX_ROUNDS and pl.slots == ("A",)
    pl.max_rounds = 4                                                   # keep the test short
    s = pl.run()
    assert s["rounds"] == 4 and s["stop_reason"] == "max_rounds 4" and s["llm_error"] is None
    closed = [h for h in read_jsonl(run / "hypotheses.jsonl") if h["status"] != "open"]
    assert [h["id"] for h in closed] == ["hr01", "hr02", "hr03", "hr04"]
    assert all(h["status"] in ("confirmed", "refuted", "inconclusive") for h in closed)
    names = [json.loads((run / "exps" / f"r{i:02d}" / "config.json").read_text(encoding="utf-8"))["name"]
             for i in range(1, 5)]
    assert all(n.startswith(f"random_{i:02d}_") for i, n in enumerate(names, 1))
    assert not (run / "planner_random" / "prompts").exists() or all(
        "incumbent_diagnostics" not in p.read_text(encoding="utf-8")
        for p in (run / "planner_random" / "prompts").glob("*.json"))


def test_cli_random_strategy_writes_a_valid_file_and_resumes(tmp_path, capsys, monkeypatch, no_catboost):
    """4.1 acceptance (synthetic): --strategy random runs to a verified submission with no LLM calls."""
    monkeypatch.delenv("SA_LLM_API_KEY", raising=False)
    import superagent.planner as P
    monkeypatch.setattr(P, "MAX_ROUNDS", 3)
    task, run = _task(tmp_path / "task", n_train=300), tmp_path / "run"
    assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "random"]) == 0
    st = _check_submission(run)
    res = st["stages"]["search"]["result"]
    assert res["strategy"] == "random" and res["llm"] is None and res["planner"] is None
    assert res["random"]["rounds"] == 3 and res["ladder"] is None
    assert not (tmp_path / "ledgers").exists()
    capsys.readouterr()
    assert cli.main(["run", str(task), "--out", str(run)]) == 0
    assert capsys.readouterr().out.count("done earlier, skipped") == 10


def _hybrid(tmp_path, monkeypatch, stub, extra):
    (tmp_path / "root").mkdir(exist_ok=True)
    (tmp_path / "root" / "prices.yaml").write_text(PRICES_YAML, encoding="utf-8")
    import superagent.menu as M
    monkeypatch.setattr(M, "ROOT", tmp_path / "root")
    cfg = cli.load_config()
    cfg["llm"]["models"] = dict(MODELS)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setenv("SA_LLM_BASE_URL", stub.url)
    monkeypatch.setenv("SA_LLM_API_KEY", "k")
    monkeypatch.setenv("SA_LEDGER_ROOT", str(tmp_path / "ledgers"))
    task, run = _task(tmp_path / "task", n_train=300), tmp_path / "run"
    assert cli.main(["run", str(task), "--out", str(run), "--timeout-min", "5"] + extra) == 0
    _check_submission(run)
    return run


@pytest.mark.parametrize("flag", [True, False])
def test_no_diagnostics_flag_removes_the_diagnostics_block(tmp_path, monkeypatch, flag):
    """4.2 acceptance: with --no-diagnostics no planner prompt carries a diagnostics block; without it they do."""
    stub = Stub()
    opening = (200, json.dumps({"hypotheses": []}), {"prompt_tokens": 100, "completion_tokens": 10})  # analyst
    schema = (200, json.dumps({"names_meaningful": True, "ops": []}), {"prompt_tokens": 100, "completion_tokens": 10})
    parse = (200, json.dumps({"metric": None}), {"prompt_tokens": 100, "completion_tokens": 10})   # 2.3
    stub.script = [parse, schema, opening, _reply(config=GBDT, gain=0.2), _reply("stop")]
    stub.default = _reply("stop")
    try:
        import superagent.ladder as L
        monkeypatch.setattr(L, "default_ladder", lambda *a, **k: [])   # stop answers end search; keep it short
        run = _hybrid(tmp_path, monkeypatch, stub, ["--no-diagnostics"] if flag else [])
        st = json.loads((run / "state.json").read_text(encoding="utf-8"))
        assert st["diagnostics"] is (not flag)
        assert st["stages"]["search"]["result"]["diagnostics"] is (not flag)
        prompts = sorted((run / "planner" / "prompts").glob("*.json"))
        assert prompts[0].name == "00_analyst.json" and len(prompts) >= 5  # analyst + two rounds x two slots
        has = ["incumbent_diagnostics" in p.read_text(encoding="utf-8") for p in prompts]
        assert has == [not flag] * len(prompts)
        assert all('leaderboard_top5' in p.read_text(encoding="utf-8") for p in prompts)
    finally:
        stub.close()
