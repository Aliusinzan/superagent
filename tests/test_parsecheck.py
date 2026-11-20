"""Module 2.3 task parser cross-check: the LLM reads the README; the rule parse wins on any disagreement."""
import json

import numpy as np
import pandas as pd
import pytest

from superagent import parsecheck as PC
from superagent.llm import LLMResult
from superagent.task import TARGET_COL, LoadedTask, TaskSpec, load_task

NAMES = [f"feat_{i}" for i in range(21)]


class Fake:
    """A client whose chat returns one parsed reply (or raises)."""
    ledger = None

    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def chat(self, role, messages, **kw):
        self.calls.append((role, messages, kw))
        if self.exc:
            raise self.exc
        res = LLMResult(text=json.dumps(self.reply), role=role)
        res.parsed = PC.ParseReply.model_validate(self.reply)
        return res


def _factory(client):
    return lambda: (client, None)


def _generic_task(tmp_path, readme):
    """Header-less arrays: the rule reader names the columns c0..c20 unless the README lists them in backticks."""
    root = tmp_path / "task"
    root.mkdir()
    rng = np.random.default_rng(0)
    np.save(root / "X_train.npy", rng.normal(size=(60, 21)))
    np.save(root / "y_train.npy", rng.integers(0, 2, 60))
    np.save(root / "X_test.npy", rng.normal(size=(10, 21)))
    (root / "README.md").write_text(readme, encoding="utf-8")
    return root


def _named(metric="accuracy", target="y", sources=None):
    spec = TaskSpec(task_dir="x", modality="tabular", target=target, classes=[0, 1], metric=metric,
                    feature_cols=list(NAMES), text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": 3}, readme="some readme", sources=dict(sources or {}))
    tr = pd.DataFrame({c: [1, 2, 3] for c in NAMES})
    tr[TARGET_COL] = [0, 1, 0]
    return LoadedTask(spec=spec, train=tr, val=None, test=tr.drop(columns=[TARGET_COL]))


def test_all_21_names_recovered_and_agreed(tmp_path):
    lt = PC.check(_named(), tmp_path, _factory(Fake({"metric": "Accuracy", "target": "y", "column_names": NAMES})))
    rec = json.loads((tmp_path / PC.RECORD).read_text(encoding="utf-8"))
    assert rec["warnings"] == [] and rec["rename"] is None
    assert "metric" in rec["agree"] and "target" in rec["agree"] and "column_names: all 21 recovered" in rec["agree"]
    assert lt.spec.warnings == [] and lt.spec.feature_cols == NAMES


def test_contradictory_readme_logs_warnings_and_rules_win(tmp_path):
    reply = {"metric": "macro F1", "target": "feat_3", "column_names": NAMES[:20] + ["other"]}
    lt = PC.check(_named(), tmp_path, _factory(Fake(reply)))
    w = lt.spec.warnings
    assert len(w) == 3 and all(x.startswith("parse check:") for x in w)
    assert "'macro_f1'" in w[0] or "macro" in w[0]
    assert "feat_3" in w[1] and "input column" in w[1]
    assert "only in it: ['other']" in w[2]
    assert lt.spec.metric == "accuracy" and lt.spec.target == "y" and lt.spec.feature_cols == NAMES


def test_unknown_metric_and_other_target_name(tmp_path):
    lt = PC.check(_named(target="clicked"), tmp_path, _factory(Fake({"metric": "vibes", "target": "outcome"})))
    assert "not a known metric" in lt.spec.warnings[0] and "rule target kept" in lt.spec.warnings[1]


def test_generic_label_target_is_not_a_contradiction(tmp_path):
    lt = PC.check(_named(target="label"), tmp_path, _factory(Fake({"target": "accepted"})))
    assert lt.spec.warnings == []


def test_generic_arrays_take_llm_names_only_when_the_count_matches(tmp_path):
    readme = "Twenty-one numeric sensor features; predict the binary label. Metric: accuracy."
    root = _generic_task(tmp_path, readme)
    lt = load_task(root, work_dir=tmp_path / "w1")
    assert lt.spec.sources["column_names"] == "generic"
    run = tmp_path / "run"
    run.mkdir()
    fake = Fake({"metric": "accuracy", "target": None, "column_names": NAMES})
    lt = PC.check(lt, run, _factory(fake))
    assert lt.spec.feature_cols == NAMES and list(lt.test.columns) == NAMES
    assert [c for c in lt.train.columns if c != TARGET_COL] == NAMES
    assert lt.spec.sources["column_names"] == "readme_llm"
    assert fake.calls[0][0] == "flash" and fake.calls[0][2]["purpose"] == "parse_check"
    assert "Twenty-one numeric sensor" in fake.calls[0][1][1]["content"]
    # a reload (resume) re-applies the record without a call
    lt2 = PC.check(load_task(root, work_dir=tmp_path / "w2"), run, _factory(Fake(exc=AssertionError("no call"))))
    assert lt2.spec.feature_cols == NAMES and lt2.spec.warnings == lt.spec.warnings


def test_generic_arrays_keep_generic_names_on_a_count_mismatch(tmp_path):
    root = _generic_task(tmp_path, "Predict the label. Metric: accuracy.")
    run = tmp_path / "run"
    run.mkdir()
    lt = PC.check(load_task(root, work_dir=tmp_path / "w"), run, _factory(Fake({"column_names": NAMES[:20]})))
    assert lt.spec.feature_cols[0] == "c0"
    assert any("listed 20 column names for 21 columns" in w for w in lt.spec.warnings)


@pytest.mark.parametrize("factory,expect", [(None, "no LLM"), (lambda: (None, "no key"), "LLM unavailable: no key")])
def test_no_llm_leaves_the_rule_parse(tmp_path, factory, expect):
    lt = PC.check(_named(), tmp_path, factory)
    assert json.loads((tmp_path / PC.RECORD).read_text(encoding="utf-8"))["skipped"] == expect
    assert lt.spec.warnings == []


def test_failed_call_is_recorded_and_harmless(tmp_path):
    from superagent.llm import LLMError
    lt = PC.check(_named(), tmp_path, _factory(Fake(exc=LLMError("AuthenticationError: 401", transient=False))))
    rec = json.loads((tmp_path / PC.RECORD).read_text(encoding="utf-8"))
    assert rec["error"] and rec["refused"] is True and lt.spec.warnings == [] and lt.spec.feature_cols == NAMES
