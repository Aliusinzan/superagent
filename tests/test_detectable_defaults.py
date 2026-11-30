"""s85: per-backend GBDT defaults when a proposal omits tree count / learning rate (menu.BACKEND_DEFAULTS), and the
planner's minimum detectable gain rule (proposals predicting less than the paired gate can confirm are refused)."""
import json

import pytest
from scipy import stats

from superagent import ladder as L
from superagent import menu as M
from superagent import planner as PL
from superagent.evaluate import GATE_CONFIDENCE
from test_planner import GBDT, SWITCHES, _client, _reply, _run_dir, stub  # noqa: F401 - fixture


@pytest.mark.parametrize("backend,trees,lr", [("catboost", 1500, 0.05), ("xgboost", 800, 0.03),
                                              ("lightgbm", 100, 0.1)])
def test_omitted_trees_and_lr_come_from_the_backend(backend, trees, lr):
    c = M.parse({"family": "gbdt", "backend": backend})
    assert (c.n_estimators, c.learning_rate) == (trees, lr)
    r = c.to_runner()
    assert (r["n_estimators"], r["learning_rate"]) == (trees, lr)


def test_given_values_win_and_mixed_gbdt_gets_defaults_too():
    c = M.parse({"family": "gbdt", "backend": "catboost", "n_estimators": 300})
    assert (c.n_estimators, c.learning_rate) == (300, 0.05)               # only the missing one is filled
    m = M.parse({"family": "mixed_gbdt", "backend": "xgboost"})
    assert (m.n_estimators, m.learning_rate) == (800, 0.03)


def test_defaults_match_the_backend_stage_and_show_in_the_digest():
    for b, d in M.BACKEND_DEFAULTS.items():
        for k, v in d.items():
            assert L.BACKEND_SETTINGS[b][k] == v
    dig = PL.menu_digest(SWITCHES)
    assert "catboost 1500 trees, lr 0.05" in dig and "xgboost 800 trees, lr 0.03" in dig


def test_omitted_and_spelled_out_defaults_are_one_config_for_duplicates():
    a = PL.normalised_keys({"family": "gbdt", "backend": "catboost"})
    b = PL.normalised_keys({"family": "gbdt", "backend": "catboost", "n_estimators": 1500, "learning_rate": 0.05})
    assert a & b


def test_detectable_gain_from_recent_paired_se(tmp_path, stub):
    run = _run_dir(tmp_path)
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES, min_detectable=True)
    assert pl.detectable_gain() is None                                    # no gated runs yet
    pl.attempts = [{"gate_se": 0.002, "gate_n": 5}]
    assert pl.detectable_gain() is None                                    # needs DETECTABLE_MIN
    pl.attempts += [{"gate_se": 0.004, "gate_n": 5}, {"gate_se": 0.003, "gate_n": 5}, {"outcome": "skipped"}]
    assert pl.detectable_gain() == pytest.approx(stats.t.ppf(GATE_CONFIDENCE, 4) * 0.003)
    pl.attempts = [{"gate_se": 9.0, "gate_n": 5}] * 3 + [{"gate_se": 0.001, "gate_n": 5}] * 5
    assert pl.detectable_gain() == pytest.approx(stats.t.ppf(GATE_CONFIDENCE, 4) * 0.001)   # window = last 5
    pl.attempts = [{"gate_se": 0.0, "gate_n": 5}] * 3
    assert pl.detectable_gain() is None                                    # zero spread: no bound
    off = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES)      # default off
    off.attempts = [{"gate_se": 0.01, "gate_n": 5}] * 5
    assert off.detectable_gain() is None


def test_small_predicted_gain_is_refused_and_the_prompt_says_so(tmp_path, stub):
    run = _run_dir(tmp_path)
    stub.script = [_reply(config=dict(GBDT, num_leaves=12), gain=0.0002),
                   _reply(config=dict(GBDT, num_leaves=9), gain=0.05)]
    pl = PL.Planner(run, _client(tmp_path, stub), switches=SWITCHES, t_budget_min=120, timeout_s=300,
                    min_detectable=True)
    pl.attempts = [{"gate_se": 0.003, "gate_n": 5}] * 3
    rec = pl.step()
    out = {o["slot"]: o for o in rec["proposals"]}
    assert out["A"]["outcome"] == "refused" and out["A"]["reason"].startswith("detectable:")
    assert out["B"]["outcome"] == "admitted"
    assert any(f["stage"] == "detectable" for f in rec["failed"])
    state = json.loads(stub.requests[0]["messages"][1]["content"].split("STATE:\n", 1)[1])
    assert state["gate"]["detectable_gain"] == pytest.approx(stats.t.ppf(GATE_CONFIDENCE, 4) * 0.003, abs=1e-5)
    assert rec["attempt"].get("gate_se") is not None and rec["attempt"]["gate_n"] >= 2   # feeds later rounds


def test_repo_config_turns_the_rule_on():
    from pathlib import Path
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["planner"]["min_detectable"] is True
