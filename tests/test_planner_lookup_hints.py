"""Gate 2A pass 3: tabular hints. match_lookup candidates come from header/value structure only, and the menu
digest says what each feature op computes."""
from __future__ import annotations

from superagent import menu as M
from superagent import planner as PL
from superagent.task import TaskSpec
from test_menu import CONFIG_ON, HW, no_compute  # noqa: F401 - fixture
from test_planner_gate2a import NOT_ANTI, _pair_spec

FREQ = ["never", "rarely", "often"]


def _spec(cols):
    return TaskSpec(task_dir="synthetic", modality="tabular", target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=list(cols), text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": 2000})


def _cat(values, n_unique=None):
    return {"kind": "categorical", "n_unique": n_unique or len(values),
            "top_values": [{"value": v, "count": 10, "target_mean": 0.5} for v in values]}


def _profile(key_values, n_unique=None):
    cols = {"offer": _cat(key_values, n_unique), "weather": _cat(["Sunny", "Rainy"]),
            "GymPass": _cat(FREQ), "BookClub": _cat(FREQ), "SwimLessons": _cat(FREQ), "age": {"kind": "numeric"}}
    return {"columns": cols, "structure": {}}


COLS = ["offer", "weather", "GymPass", "BookClub", "SwimLessons", "age"]


def test_name_tokens_split_camel_case_digits_and_punctuation():
    assert M._name_tokens("SwimLessons") == {"swim", "lessons"}
    assert M._name_tokens("Swim lessons (kids)") == {"swim", "lessons", "kids"}
    assert M._name_tokens("Visits20To50") == {"visits", "20", "50"}
    assert M._name_tokens("LessThan20") == {"20"}                        # connectives dropped


def test_lookup_candidate_found_from_values_naming_columns():
    out = M.lookup_candidates(_spec(COLS), _profile(["Gym pass", "Book Club", "Swim lessons", "Cinema"]))
    assert out == [{"key": "offer", "value_to_columns": {"Gym pass": ["GymPass"], "Book Club": ["BookClub"],
                                                         "Swim lessons": ["SwimLessons"]}}]


def test_no_candidate_without_two_named_columns():
    assert M.lookup_candidates(_spec(COLS), _profile(["Cinema", "Theatre"])) == []
    assert M.lookup_candidates(_spec(COLS), _profile(["Gym pass", "Gym day"])) == []      # one column only


def test_no_candidate_when_levels_are_not_all_profiled():
    assert M.lookup_candidates(_spec(COLS), _profile(["Gym pass", "Book Club"], n_unique=80)) == []


def test_admissible_hints_carry_lookup_candidates():
    h = M.admissible_hints(_spec(COLS), _profile(["Gym pass", "Book Club"]))
    lk = h["lookup_candidates"]
    assert lk["candidates"][0]["key"] == "offer" and "match_lookup" in lk["note"]
    assert "antisymmetric_text_pair" not in h
    assert M.admissible_hints(_spec(COLS), None) == {}
    assert M.admissible_hints(_pair_spec(), NOT_ANTI) == {}                     # text pair: unchanged


def test_menu_digest_describes_each_feature_op():
    lines = {ln.split(":")[0]: ln for ln in PL.menu_digest(CONFIG_ON).splitlines()}
    for op in ("CrossOp", "OrdinalMapOp", "EntityKeyOp", "EntityRateOp", "MatchLookupOp"):
        assert "  -- " in lines[op], op
    assert "lookup_candidates" in lines["MatchLookupOp"]
    assert all("  -- " not in ln for k, ln in lines.items() if k.startswith("family="))


def test_lookup_config_built_from_the_hint_is_admitted(no_compute):  # noqa: F811
    cand = M.lookup_candidates(_spec(COLS), _profile(["Gym pass", "Book Club"]))[0]
    table = {v: cols[0] for v, cols in cand["value_to_columns"].items()}
    raw = {"family": "gbdt", "feature_ops": [{"op": "match_lookup", "key": cand["key"], "table": table,
                                              "order": FREQ}]}
    adm = M.admit(raw, _spec(COLS), hw=HW, switches=CONFIG_ON, profile=_profile(["Gym pass", "Book Club"]))
    assert adm.config.feature_ops[0].op == "match_lookup"
