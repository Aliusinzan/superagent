"""Module 3.2 codegen escape hatch: static gates, sandboxed dry run, output checks, repairs, planner action."""
import json
import pickle
import time

import numpy as np
import pandas as pd
import pytest

from superagent import codegen as CG
from superagent import planner as PL
from superagent.llm import LLMResult
from superagent.state import read_jsonl
from superagent.task import TARGET_COL
from test_llm_ledger import Stub
from test_planner import SWITCHES, _client, _run_dir

GOOD = '''import numpy as np
import pandas as pd


def make_features(df):
    out = pd.DataFrame(index=df.index)
    out["prod"] = df["x1"] * df["x2"]
    out["same_sign"] = (np.sign(df["x1"]) == np.sign(df["x2"])).astype(float)
    return out
'''
FRAME_WIDE = '''def make_features(df):
    import pandas as pd
    return pd.DataFrame({"centred": df["x1"] - df["x1"].mean()})
'''
FORBIDDEN_IMPORT = '''import os


def make_features(df):
    return df[["x1"]] * 2
'''
LOOP = '''def make_features(df):
    while True:
        pass
'''
AUGMENT = '''import numpy as np


def augment(X, y):
    Xf = X.copy()
    Xf["x1"] = -X["x1"]
    Xf["x2"] = -X["x2"]
    return pd_concat(X, Xf), np.concatenate([y, y])


def pd_concat(a, b):
    import pandas as pd
    return pd.concat([a, b], ignore_index=True)
'''
BASE = {"family": "linear", "C": 1.0}


class ScriptedLLM:
    """Answers chat() calls from a list of code strings (None = an unusable answer)."""

    def __init__(self, codes):
        self.codes, self.calls = list(codes), []

    def chat(self, role, messages, *, max_tokens, temperature, purpose, schema):
        self.calls.append({"role": role, "purpose": purpose, "messages": messages})
        code = self.codes.pop(0)
        if code is None:
            return LLMResult(text="x", skipped=True, error="validation failed twice")
        return LLMResult(text=code, parsed=schema(code=code, rationale="r"))


# ---------------------------------------------------------------------------- gates 1-2

@pytest.mark.parametrize("src,stage,needle", [
    (FORBIDDEN_IMPORT, "imports", "'os'"),
    ("from subprocess import run\ndef make_features(df):\n    return df\n", "imports", "subprocess"),
    ("def make_features(df):\n    return open('x').read()\n", "ast", "'open'"),
    ("def make_features(df):\n    return df.__class__\n", "ast", "__class__"),
    ("def make_features(df):\n    return df.to_csv('x')\n", "ast", "to_csv"),
    ("import pandas as pd\ndef make_features(df):\n    return pd.read_csv('x')\n", "ast", "read_csv"),
    ("def make_features(df):\n    return eval('1')\n", "ast", "'eval'"),
    ("def make_features(df):\n    return '{0.__class__}'.format(df)\n", "ast", "format"),
    ("def features(df):\n    return df\n", "ast", "no top-level function"),
    ("def make_features(df, y):\n    return df\n", "ast", "exactly 1"),
    ("def make_features(df):\n    return df\nprint('side effect')\n", "ast", "top level"),
    ("def make_features(df):\n    return df[\n", "ast", "syntax"),
])
def test_static_gates_reject_before_running(src, stage, needle):
    with pytest.raises(CG.CodegenRejected) as e:
        CG.static_check(src, "make_features")
    assert e.value.stage == stage and needle in e.value.message


def test_static_gate_accepts_and_runtime_import_hook_holds():
    CG.static_check(GOOD, "make_features")
    CG.static_check(AUGMENT, "augment")
    fn = CG.compile_function(GOOD, "make_features")
    out = CG.apply_features(fn, pd.DataFrame({"x1": [1.0, -2.0], "x2": [3.0, 4.0]}, index=[7, 9]))
    assert list(out.columns) == ["gen_prod", "gen_same_sign"] and list(out.index) == [7, 9]
    assert out["gen_prod"].tolist() == [3.0, -8.0]
    with pytest.raises(ImportError):  # the restricted import hook, in case a dynamic import slips through
        CG._guarded_import("os")


def test_output_checks():
    X = pd.DataFrame({"x1": [1.0, 2.0, 3.0]})
    with pytest.raises(CG.CodegenRejected, match="rows"):
        CG.check_features(pd.DataFrame({"a": [1.0]}), X)
    with pytest.raises(CG.CodegenRejected, match="infinite"):
        CG.check_features(pd.DataFrame({"a": [1.0, np.inf, 0.0]}), X)
    with pytest.raises(CG.CodegenRejected, match="missing on every row"):
        CG.check_features(pd.DataFrame({"a": [np.nan] * 3}), X)
    with pytest.raises(CG.CodegenRejected, match="DataFrame"):
        CG.check_features(np.zeros((3, 1)), X)
    y = np.array([0, 1, 0])
    with pytest.raises(CG.CodegenRejected, match="class indices"):
        CG.check_augment((X, np.array([0, 1, 5])), X, y, 2)
    with pytest.raises(CG.CodegenRejected, match="keep or grow"):
        CG.check_augment((X.iloc[:1], y[:1]), X, y, 2)


# ---------------------------------------------------------------------------- gate 3: dry run

def _attempt_dir(tmp_path, src, kind="make_features", n=200):
    d = tmp_path / "a0"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df[TARGET_COL] = (df["x1"] > 0).astype(int)
    df.to_parquet(d / "sample.parquet")
    (d / "request.json").write_text(json.dumps({"kind": kind, "feature_cols": ["x1", "x2"],
                                                "target_col": TARGET_COL, "n_classes": 2}), encoding="utf-8")
    (d / "code.py").write_text(src, encoding="utf-8")
    return d


def test_dry_run_kills_an_endless_loop_at_60_seconds(tmp_path):
    """3.2 acceptance / fault case 11: an infinite loop is killed at the 60-second dry run."""
    assert CG.DRY_RUN_S == 60
    t0 = time.time()
    res = CG.dry_run(_attempt_dir(tmp_path, LOOP))
    took = time.time() - t0
    assert not res["ok"] and res["stage"] == "dry_run" and "60 s" in res["error"]
    assert 59 < took < 90


def test_dry_run_checks_output_and_row_independence(tmp_path):
    ok = CG.dry_run(_attempt_dir(tmp_path / "g", GOOD), timeout_s=60)
    assert ok["ok"] and ok["columns"] == ["gen_prod", "gen_same_sign"] and ok["rows"] == 200
    bad = CG.dry_run(_attempt_dir(tmp_path / "f", FRAME_WIDE), timeout_s=60)
    assert not bad["ok"] and bad["stage"] == "shape" and "that row alone" in bad["error"]
    aug = CG.dry_run(_attempt_dir(tmp_path / "a", AUGMENT, kind="augment"), timeout_s=60)
    assert aug["ok"] and aug["rows_out"] == 400
    crash = CG.dry_run(_attempt_dir(tmp_path / "c", "def make_features(df):\n    return df['nope']\n"),
                       timeout_s=60)
    assert not crash["ok"] and crash["stage"] == "dry_run" and "KeyError" in crash["error"]
    assert "Traceback" in crash["traceback"]


def test_network_imports_are_rejected_inside_functions_too():
    """Gate 2 walks the whole tree: an import inside the function body is checked like a top-level one (the
    dry run itself runs in the 3.1 sandbox, whose network block test_sandbox covers)."""
    src = "def make_features(df):\n    import socket\n    return df\n"
    with pytest.raises(CG.CodegenRejected, match="socket"):
        CG.static_check(src, "make_features")


# ---------------------------------------------------------------------------- the attempt loop

def test_repairs_until_accepted_and_logged(tmp_path):
    """3.2 acceptance: forbidden import rejected before running, a frame-wide feature rejected by the dry run,
    the repaired function wins the paired gate and shows up in experiments.jsonl."""
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([FORBIDDEN_IMPORT, FRAME_WIDE, GOOD])
    out = CG.Codegen(run, llm, timeout_s=300).attempt("make_features", "product of x1 and x2", BASE,
                                                       exp_id="c01", incumbent="floor")
    cg, res = out["codegen"], out["result"]
    assert [c["role"] for c in llm.calls] == ["pro", "flash", "flash"]
    repair = llm.calls[1]["messages"][-1]["content"]
    assert "`imports` gate" in repair and "'os'" in repair
    assert "`shape` gate" in llm.calls[2]["messages"][-1]["content"]
    assert cg["accepted"] and cg["attempts"] == 3 and cg["repairs"] == 2 and cg["final_stage"] == "gate"
    assert res["status"] == "ok" and res["cv"]["mean"] > 0.75
    assert res["config"]["generated"]["source"] == GOOD

    att = read_jsonl(run / "codegen" / "attempts.jsonl")
    assert [(a["attempt"], a["stage"], a["outcome"]) for a in att] == [
        (0, "imports", "rejected"), (1, "shape", "rejected"), (2, "gate", "accepted")]
    assert "dry_run_rows" not in att[0]                     # rejected before anything ran
    assert att[1]["dry_run_rows"] == 100                    # 2% of 800 rows, floor of 100
    for n in range(3):
        assert (run / "codegen" / "c01" / f"a{n}" / "code.py").exists()
        assert (run / "codegen" / "c01" / f"a{n}" / "outcome.json").exists()
    ex = read_jsonl(run / "experiments.jsonl")
    assert len(ex) == 1 and ex[0]["exp_id"] == "c01" and ex[0]["outcome"] == "confirmed"
    assert ex[0]["codegen"]["accepted"] and ex[0]["codegen"]["kind"] == "make_features"

    # the fitted model pickles source, not the function, and predicts the same after a round trip
    with open(run / "exps" / "c01" / "model.pkl", "rb") as f:
        m = pickle.load(f)["model"]
    assert "fn" not in m.__getstate__()
    X = pd.read_parquet(run / "sealed" / "test_X.parquet")
    assert np.allclose(pickle.loads(pickle.dumps(m)).predict_proba(X), m.predict_proba(X))

    # resume: a finished attempt is not redone (no LLM calls)
    again = CG.Codegen(run, ScriptedLLM([]), timeout_s=300).attempt("make_features", "x", BASE, exp_id="c01",
                                                                     incumbent="floor")
    assert again["codegen"]["accepted"] and len(read_jsonl(run / "experiments.jsonl")) == 1


def test_three_repairs_then_failed_codegen(tmp_path):
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([FORBIDDEN_IMPORT, FORBIDDEN_IMPORT, None, None])
    out = CG.Codegen(run, llm, timeout_s=300).attempt("make_features", "x", BASE, exp_id="c02",
                                                       incumbent="floor")
    assert out["result"]["status"] == "failed:codegen" and not out["codegen"]["accepted"]
    assert [a["outcome"] for a in read_jsonl(run / "codegen" / "attempts.jsonl")] == [
        "rejected", "rejected", "no_code", "no_code"]                    # a no-code reply uses a repair slot
    assert len(llm.calls) == 4 and llm.calls[3]["purpose"] == "codegen_redraft"
    assert json.loads((run / "exps" / "c02" / "result.json").read_text(encoding="utf-8"))["status"] == \
        "failed:codegen"
    llm = ScriptedLLM([FORBIDDEN_IMPORT] * 4)
    out = CG.Codegen(run, llm, timeout_s=300).attempt("make_features", "x", BASE, exp_id="c03",
                                                       incumbent="floor")
    assert out["codegen"]["attempts"] == 4 and len(llm.calls) == 4          # first + MAX_REPAIRS repairs


# ---------------------------------------------------------------------------- K2 s50 crash patterns (s51 fixes)
# Shapes of the Flash drafts that crashed the live K2 check in s50 (runs/k2_s50): `object` as a dtype (3 ast
# rejections), str.extract with a group-less module pattern (1 dry_run rejection), and a reply cut at max_tokens
# twice (1 request with no code).

OBJECT_DTYPE = '''import numpy as np
import pandas as pd


def make_features(df):
    out = pd.DataFrame(index=df.index)
    c = df["c"]
    if c.dtype != object:
        c = c.astype(object)
    out["c_is_a"] = (c.where(c.notna(), "") == "a").astype(float)
    cats = df.select_dtypes(include=[object]).columns
    out["n_cat"] = float(len(cats))
    out["prod"] = df["x1"] * df["x2"]
    return out
'''
EXTRACT_NO_GROUP = r'''import re
import pandas as pd

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def make_features(df):
    s = df["x1"].round(2).astype(str) + " " + df["c"].astype(str)
    out = pd.DataFrame(index=df.index)
    out["num"] = pd.to_numeric(s.str.extract(_NUM, expand=False), errors="coerce")
    out["n_num"] = s.str.count(_NUM).astype(float)
    out["parts"] = s.str.split(_NUM).str.len().astype(float)
    out["prod"] = df["x1"] * df["x2"]
    return out
'''


def test_normalize_source_rewrites_only_safe_contexts():
    out, notes = CG.normalize_source(OBJECT_DTYPE)
    assert "object" not in out.replace('"object"', "") and len(notes) == 3
    assert all("`object` used as a dtype" in n for n in notes)
    CG.static_check(out, "make_features")                                  # passes gate 1 now
    with pytest.raises(CG.CodegenRejected, match="string \"object\""):    # the raw draft still fails, with a hint
        CG.static_check(OBJECT_DTYPE, "make_features")
    assert "object" not in CG._safe_builtins()                             # the builtin stays unavailable
    # left alone (the gate rejects them as before): identity / isinstance / calls / attribute use, a local binding
    for src in ("def make_features(df):\n    return isinstance(df, object)\n",
                "def make_features(df):\n    return df if df is object else df\n",
                "def make_features(df):\n    return object()\n",
                "def make_features(df):\n    return object.mro\n",
                "def make_features(df, object=1):\n    return df.astype(object)\n"):
        assert CG.normalize_source(src) == (src, [])

    out, notes = CG.normalize_source(EXTRACT_NO_GROUP)
    assert notes == ["line 10: str.extract pattern without a capture group -> wrapped in one group (the whole match)"]
    assert "str.extract('(-?\\\\d+(?:\\\\.\\\\d+)?)'" in out
    assert "str.count(_NUM)" in out and "str.split(_NUM)" in out          # the shared constant is not touched
    assert CG.normalize_source("def make_features(df):\n    return df['t'].str.extract(r'(\\d+)')\n")[1] == []
    flags, _ = CG.normalize_source("def make_features(df):\n    return df['t'].str.extract(r'(?i)ab+')\n")
    assert "'(?i)(ab+)'" in flags                                          # global flags stay in front
    assert CG.normalize_source("def make_features(df):\n    return df[\n") == ("def make_features(df):\n    return df[\n", [])


@pytest.mark.parametrize("draft,needle", [(OBJECT_DTYPE, "`object`"), (EXTRACT_NO_GROUP, "str.extract")])
def test_s50_crash_drafts_now_run_without_a_repair(tmp_path, draft, needle):
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([draft])
    out = CG.Codegen(run, llm, timeout_s=300, draft_role="flash").attempt(
        "make_features", "row-wise features", BASE, exp_id="c10", incumbent="floor")
    assert len(llm.calls) == 1 and out["codegen"]["attempts"] == 1 and out["codegen"]["final_stage"] == "gate"
    att = read_jsonl(run / "codegen" / "attempts.jsonl")
    assert att[0]["stage"] == "gate" and any(needle in n for n in att[0]["normalized"])
    a0 = run / "codegen" / "c10" / "a0"
    assert (a0 / "code_raw.py").read_text(encoding="utf-8") == draft     # the raw reply is kept for audit
    assert (a0 / "code.py").read_text(encoding="utf-8") != draft
    assert out["result"]["config"]["generated"]["source"] == (a0 / "code.py").read_text(encoding="utf-8")


def test_no_code_reply_gets_a_shorter_redraft(tmp_path):
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([None, GOOD])
    out = CG.Codegen(run, llm, timeout_s=300, draft_role="flash").attempt(
        "make_features", "x", BASE, exp_id="c11", incumbent="floor")
    assert [c["purpose"] for c in llm.calls] == ["codegen", "codegen_redraft"]
    assert llm.calls[1]["role"] == "flash"
    note = llm.calls[1]["messages"][-1]["content"]
    assert "SHORTER" in note and f"{CG.MAX_CODE_LINES} lines" in note and "validation failed twice" in note
    assert len(llm.calls[1]["messages"]) == 3                              # the lost reply is not resent
    assert [(a["stage"], a["outcome"]) for a in read_jsonl(run / "codegen" / "attempts.jsonl")] == [
        ("llm", "no_code"), ("gate", "accepted")]
    assert out["codegen"]["accepted"]


def test_prompt_states_the_restricted_names_regex_and_size_rules(tmp_path):
    run = _run_dir(tmp_path)
    system = CG.Codegen(run, ScriptedLLM([])).messages("make_features", "x", BASE)[0]["content"]
    for needle in ('STRING "object"', "capture group", f"at most {CG.MAX_CODE_LINES} lines", "str.format",
                   "cut off at the token limit"):
        assert needle in system


# ---------------------------------------------------------------------------- K2 s53 crash patterns (s54 fixes)
# Shapes of the Flash drafts that crashed the live K2 rerun in s53 (runs/k2_s53), all at the shape gate: a number
# parsed from text that holds no digits (p03 k02: `first_num` all-missing in the draft and all 3 repairs), and
# loops over input columns returning 75 / 107 columns (p04 k01 / k02, cap 50). The fixture's string column `c`
# holds only "a" / "b", so it has no digits, like p03's text.

NO_DIGITS = r'''import numpy as np
import pandas as pd


def make_features(df):
    s = df["c"].astype(str)
    out = pd.DataFrame(index=df.index)
    out["n_chars"] = s.str.len().astype(float)
    nums = s.str.findall(r"-?\d+(?:\.\d+)?")
    out["n_numbers"] = nums.map(len).astype(float)
    out["first_num"] = nums.map(lambda v: float(v[0]) if v else np.nan)
    out["max_num"] = nums.map(lambda v: max((float(x) for x in v), default=np.nan))
    out["prod"] = df["x1"] * df["x2"]
    return out.astype(float)
'''
MANY_COLUMNS = '''import numpy as np
import pandas as pd


def make_features(df):
    out = {}
    out["prod"] = df["x1"] * df["x2"]
    for c in ["x1", "x2"]:
        x = pd.to_numeric(df[c], errors="coerce")
        for k in range(1, 41):
            out[f"{c}__pow{k}"] = np.sign(x) * np.abs(x) ** (k / 10.0)
    s = df["c"].astype(str)
    out["c_len"] = s.str.len().astype(float)
    return pd.DataFrame(out, index=df.index)
'''
ALL_EMPTY = r'''import numpy as np
import pandas as pd


def make_features(df):
    nums = df["c"].astype(str).str.findall(r"\d+")
    return pd.DataFrame({"first_num": nums.map(lambda v: float(v[0]) if v else np.nan)}, index=df.index)
'''


def test_select_columns_and_check_features_select():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    assert CG.select_columns(pd.DataFrame({"a": [1.0, 2.0, 3.0]})) == (None, [])          # nothing to change
    keep, notes = CG.select_columns(pd.DataFrame({"a": [1.0, 2, 3], "e": [np.nan] * 3, "s": [None] * 3}))
    assert keep == ["a"] and len(notes) == 1 and "missing on every row" in notes[0] and "'e'" in notes[0]
    wide = pd.DataFrame({f"f{i}": [float(i)] * 3 for i in range(CG.MAX_NEW_COLS + 7)})
    keep, notes = CG.select_columns(wide)
    assert keep == [f"f{i}" for i in range(CG.MAX_NEW_COLS)] and "first 50 of 57" in notes[0]
    assert CG.select_columns(pd.DataFrame({"e": [np.nan] * 3})) == (None, [])              # nothing would be left
    dup = pd.DataFrame([[1.0, np.nan]] * 3, columns=["a", "a"])
    assert CG.select_columns(dup) == (None, [])                                           # check_features rejects
    # the gate itself is unchanged: an all-missing or >50-column output without a selection is still rejected
    with pytest.raises(CG.CodegenRejected, match="missing on every row"):
        CG.check_features(pd.DataFrame({"e": [np.nan] * 3}), X)
    with pytest.raises(CG.CodegenRejected, match="1 to 50 new columns, got 57"):
        CG.check_features(wide, X)
    out = CG.check_features(pd.DataFrame({"a": [1.0, 2, 3], "e": [np.nan] * 3}), X, select=["a"])
    assert list(out.columns) == ["gen_a"]
    with pytest.raises(CG.CodegenRejected, match="selected column"):
        CG.check_features(pd.DataFrame({"b": [1.0, 2, 3]}), X, select=["a"])
    # allow_all_missing (predict, half samples) skips only that one test; inf is still rejected
    assert CG.check_features(pd.DataFrame({"e": [np.nan] * 3}), X, allow_all_missing=True).shape == (3, 1)
    with pytest.raises(CG.CodegenRejected, match="infinite"):
        CG.check_features(pd.DataFrame({"a": [1.0, np.inf, 0]}), X, allow_all_missing=True)


@pytest.mark.parametrize("draft,dropped,n_kept", [
    (NO_DIGITS, ["first_num", "max_num"], 3),
    (MANY_COLUMNS, ["x2__pow10", "c_len"], CG.MAX_NEW_COLS),
])
def test_s53_shape_crash_drafts_now_pass_with_a_recorded_selection(tmp_path, draft, dropped, n_kept):
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([draft])
    out = CG.Codegen(run, llm, timeout_s=300, draft_role="flash").attempt(
        "make_features", "row-wise features", BASE, exp_id="c12", incumbent="floor")
    assert len(llm.calls) == 1 and out["codegen"]["attempts"] == 1 and out["codegen"]["final_stage"] == "gate"
    assert out["result"]["status"] == "ok"
    att = read_jsonl(run / "codegen" / "attempts.jsonl")
    assert att[0]["stage"] == "gate" and att[0]["column_rewrites"]                       # recorded in the log
    assert out["codegen"]["rewrites"] and out["codegen"]["rewrites"][0].startswith("a0: ")
    gen = out["result"]["config"]["generated"]
    assert gen["source"] == draft and len(gen["select"]) == n_kept                        # code itself unchanged
    assert not set(dropped) & set(gen["select"])
    assert att[0]["dry_run"]["columns"] == ["gen_" + c for c in gen["select"]]
    # the fitted model uses exactly the kept columns and survives a pickle round trip
    with open(run / "exps" / "c12" / "model.pkl", "rb") as f:
        m = pickle.load(f)["model"]
    assert m.columns == ["gen_" + c for c in gen["select"]]
    X = pd.read_parquet(run / "sealed" / "test_X.parquet")
    assert np.allclose(pickle.loads(pickle.dumps(m)).predict_proba(X), m.predict_proba(X))


def test_all_missing_output_is_still_rejected(tmp_path):
    """The selection never empties an output: a function with no informative column still fails the shape gate."""
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([ALL_EMPTY] * 4)
    out = CG.Codegen(run, llm, timeout_s=300, draft_role="flash").attempt(
        "make_features", "x", BASE, exp_id="c13", incumbent="floor")
    att = read_jsonl(run / "codegen" / "attempts.jsonl")
    assert [(a["stage"], a["outcome"]) for a in att] == [("shape", "rejected")] * 4
    assert "missing on every row" in att[0]["error"] and "default instead of NaN" in att[0]["error"]
    assert out["result"]["status"] == "failed:codegen" and not any(a.get("column_rewrites") for a in att)


def test_predict_tolerates_a_batch_where_a_kept_column_is_empty(tmp_path):
    """Missing values at predict time are the model's business (a test batch may hold no row with the value)."""
    run = _run_dir(tmp_path)
    from superagent.task import TaskSpec
    spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
    src = ("import pandas as pd\n\ndef make_features(df):\n"
           "    return pd.DataFrame({'pos': df['x1'].where(df['x1'] > 0), 'prod': df['x1'] * df['x2']})\n")
    m = CG.GeneratedModel(spec, {"kind": "make_features", "source": src}, {"family": "linear"})
    tr = pd.read_parquet(run / "data" / "train.parquet")
    m.fit(tr[spec.feature_cols], tr[TARGET_COL].to_numpy())
    neg = tr[spec.feature_cols][tr["x1"] < 0].head(5)
    assert m.predict_proba(neg).shape == (5, 2)
    state = m.__getstate__()
    state.pop("select")                                                  # a model pickled before s54
    old = CG.GeneratedModel.__new__(CG.GeneratedModel)
    old.__setstate__(state)
    assert old.select is None and old.predict_proba(neg).shape == (5, 2)


def test_repair_echoes_raw_code_so_the_path_scrubber_keeps_regexes(tmp_path):
    """s53 p03: the repair echoed json.dumps(code); the 2.14 scrubber read the doubled backslashes of `\\d+` as a
    UNC path and sent `<path>/d+`, and the third repair copied the corruption back."""
    from superagent.hygiene import scrub_messages
    bad = "import os\n" + NO_DIGITS
    run = _run_dir(tmp_path)
    llm = ScriptedLLM([bad, GOOD])
    CG.Codegen(run, llm, timeout_s=300, draft_role="flash").attempt("make_features", "x", BASE, exp_id="c14",
                                                                     incumbent="floor")
    repair = llm.calls[1]["messages"]
    assert repair[-2] == {"role": "assistant", "content": bad}
    sent = scrub_messages(repair)                                        # what llm.chat sends
    assert sent[-2]["content"] == bad and r'r"-?\d+(?:\.\d+)?"' in sent[-2]["content"]
    assert "<path>" not in sent[-2]["content"]
    assert "<path>" in scrub_messages([{"role": "assistant", "content": json.dumps({"code": bad})}])[0]["content"]


def test_prompt_states_the_column_budget_and_absent_value_rules(tmp_path):
    system = CG.Codegen(_run_dir(tmp_path), ScriptedLLM([])).messages("make_features", "x", BASE)[0]["content"]
    for needle in ("at most 50 output columns IN TOTAL", "loop over input columns multiplies",
                   "absent on every row", "counts and flags"):
        assert needle in system


def test_augment_runs_through_cv(tmp_path):
    run = _run_dir(tmp_path)
    out = CG.Codegen(run, ScriptedLLM([AUGMENT]), timeout_s=300).attempt(
        "augment", "sign-flip symmetry", {"family": "gbdt", "n_estimators": 50}, exp_id="c04", incumbent="floor")
    assert out["result"]["status"] == "ok" and out["codegen"]["final_stage"] == "gate"


def test_prompt_carries_columns_not_rows(tmp_path):
    run = _run_dir(tmp_path)
    msgs = CG.Codegen(run, ScriptedLLM([])).messages("make_features", "b", BASE)
    user = json.loads(msgs[1]["content"])
    assert [c["name"] for c in user["columns"]] == ["x1", "x2", "c"]
    assert set(user["columns"][0]) == {"name", "dtype", "missing", "distinct", "kind"}
    assert "make_features(df: pd.DataFrame)" in msgs[0]["content"]


# ---------------------------------------------------------------------------- the planner action

@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.close()


def _say(obj):
    return (200, json.dumps(obj), {"prompt_tokens": 2000, "completion_tokens": 300})


def test_planner_codegen_round(tmp_path, stub):
    run = _run_dir(tmp_path)
    cg_prop = {"action": "codegen", "config": BASE, "hypothesis": "the label is the sign of x1*x2",
               "evidence": "linear floor near chance", "predicted_gain": 0.3,
               "codegen": {"kind": "make_features", "brief": "product and same-sign flag of x1, x2"}}
    stub.script = [
        _say(cg_prop),                                                     # round 1 slot A: codegen
        _say({**cg_prop, "config": {"family": "tfidf_linear"}}),           # slot B: not a tabular base
        _say({"code": FORBIDDEN_IMPORT, "rationale": "r"}),                # codegen, pro
        _say({"code": GOOD, "rationale": "fixed"}),                        # repair, flash
        _say({"action": "stop", "evidence": "done"}), _say({"action": "stop", "evidence": "done"}),
    ]
    cli = _client(tmp_path, stub)
    pl = PL.Planner(run, cli, t_budget_min=120, max_rounds=5, switches=SWITCHES, timeout_s=300, codegen=True)
    assert "Codegen (restricted, at most 3 more" in pl.messages(pl.compressed_state(), "A")[0]["content"]
    out = pl.run()
    assert out["incumbent"] == "p01" and out["rounds"] == 2
    r1 = read_jsonl(run / "planner" / "rounds.jsonl")[0]
    assert [o["outcome"] for o in r1["proposals"]] == ["admitted", "refused"]
    assert "tabular base" in r1["proposals"][1]["reason"]
    assert r1["attempt"]["codegen"] == {"kind": "make_features", "attempts": 2, "final_stage": "gate",
                                        "accepted": True}
    assert [r["model"] for r in stub.requests][2:4] == [cli.models["pro"], cli.models["flash"]]
    ex = read_jsonl(run / "experiments.jsonl")
    assert len(ex) == 1 and ex[0]["codegen"]["accepted"] and ex[0]["hypothesis"] == "h01"
    assert ex[0]["attempt"] == "a1"                                       # written through the ledger
    hyps = {h["id"]: h for h in PL.hypotheses(run)}
    assert hyps["h01"]["status"] == "confirmed"
    # resume restores the codegen count
    assert PL.Planner(run, cli, switches=SWITCHES, codegen=True).codegen_left() == 2


def test_planner_codegen_off_or_used_up(tmp_path, stub):
    run = _run_dir(tmp_path)
    pl = PL.Planner(run, None, switches=SWITCHES, codegen=False)
    assert "Codegen" not in pl.messages({}, "A")[0]["content"]
    prop = PL.Proposal(action="codegen", config=BASE, hypothesis="h", evidence="e",
                       codegen={"kind": "make_features", "brief": "b"})
    assert pl._admit(prop, 1, "A", set()) == "codegen: codegen is switched off"
    pl2 = PL.Planner(run, None, switches=SWITCHES, codegen=True, codegen_max=0)
    assert "limit reached" in pl2._admit(prop, 1, "A", set())
    with pytest.raises(ValueError):
        PL.Proposal(action="codegen", config=BASE, hypothesis="h", evidence="e")
    # the menu still refuses a `generated` key smuggled into an ordinary experiment
    smuggled = PL.Proposal(action="experiment", config={**BASE, "generated": {"kind": "make_features",
                                                                            "source": GOOD}},
                           hypothesis="h", evidence="e")
    assert pl._admit(smuggled, 1, "A", set()).startswith("menu schema")


# ---------------------------------------------------------------------------- packaging

def test_packaged_generated_model_predicts_standalone(tmp_path):
    """The solution carries the function's source inside model.pkl: standalone predict.py (isolated, vendored
    code only) is byte-identical, with no plugin file."""
    from superagent.executor import run_experiment
    from superagent.package import check_hashes, package
    from test_executor import _run_dir as exec_run_dir
    run, _ = exec_run_dir(tmp_path)
    (run / "manifest.json").write_text(json.dumps({"test_rows": 50}), encoding="utf-8")
    assert run_experiment(run, "floor", {"family": "linear"}, timeout_s=300)["status"] == "ok"
    src = ("import numpy as np\n\ndef make_features(df):\n    import pandas as pd\n"
           "    return pd.DataFrame({'ax': np.abs(df['x']), 'cx': df['c'].astype(str) + '_'})\n")
    out = CG.Codegen(run, ScriptedLLM([src]), timeout_s=300).attempt("make_features", "b", {"family": "gbdt"},
                                                                      exp_id="c01", incumbent="floor")
    assert out["result"]["status"] == "ok"
    info = package(run, "c01")
    assert info["standalone_identical"] and info["rows"] == 50 and check_hashes(run) == []
    sol = run / "final" / "solution"
    assert (sol / "superagent" / "codegen.py").exists() and not list(sol.glob("*.py"))[1:]
