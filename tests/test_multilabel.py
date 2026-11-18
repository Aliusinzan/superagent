"""4.6 multilabel guard: detection, one-vs-rest wrapper, and a synthetic multilabel task end to end."""
import json

import numpy as np
import pandas as pd

from superagent.cli import main
from superagent.pipelines import OneVsRest, build
from superagent.predict_core import render_labels
from superagent.task import (TARGET_COL, detect_multilabel, indicator_labels, load_task, multilabel_combos,
                             multilabel_matrix)


def _frame(rng, n):
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame({"row_id": np.arange(n) + 500, "x1": x1, "x2": x2, "cat": rng.choice(["p", "q", "z"], n)})
    a, b = x1 > 0, x2 > 0
    c = (df["cat"] == "z").to_numpy() | ~(a | b)  # every row has at least one label
    return df, np.column_stack([a, b, c]).astype(int)


def _delimited_task(root, n_train=400, n_test=80, seed=3):
    rng = np.random.default_rng(seed)
    root.mkdir()
    tr, Z = _frame(rng, n_train)
    tr["tags"] = [",".join(t for t, z in zip("abc", row) if z) for row in Z]
    tr.to_csv(root / "train.csv", index=False)
    _frame(rng, n_test)[0].to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text("Predict the target `tags` (one or more of a, b, c). Report accuracy.",
                                    encoding="utf-8")
    return root


def _indicator_task(root, n_train=400, n_test=80, seed=4):
    rng = np.random.default_rng(seed)
    root.mkdir()
    tr, Z = _frame(rng, n_train)
    for j, name in enumerate(["is_a", "is_b", "is_c"]):
        tr[name] = Z[:, j]
    tr.to_csv(root / "train.csv", index=False)
    _frame(rng, n_test)[0].to_csv(root / "test.csv", index=False)
    (root / "README.md").write_text("Several 0/1 label columns. Report accuracy.", encoding="utf-8")
    return root


def test_detect_formats():
    d = detect_multilabel(pd.Series(["a", "a,b", "b", "c", "b,c", "a"] * 5))
    assert d == {"format": "delimited", "sep": ",", "labels": ["a", "b", "c"]}
    d = detect_multilabel(pd.Series(["x | y", "x", "y", "z", "y|z"] * 4))
    assert d["sep"] == "|" and d["labels"] == ["x", "y", "z"]
    lst = detect_multilabel(pd.Series([["a"], ["a", "b"], ["b"], ["c"]] * 5))
    assert lst["format"] == "list" and lst["labels"] == ["a", "b", "c"]
    txt = detect_multilabel(pd.Series(["['a']", "['a', 'b']", "['b']", "['c']"] * 5))
    assert txt["format"] == "list"
    combos = multilabel_combos(pd.Series(["b,a", "a", np.nan]), d | {"sep": ",", "format": "delimited"})
    assert combos.iloc[0] == "a,b" and combos.iloc[1] == "a" and pd.isna(combos.iloc[2])


def test_single_label_not_detected():
    assert detect_multilabel(pd.Series(["yes", "no"] * 20)) is None
    assert detect_multilabel(pd.Series([0, 1, 2] * 20)) is None
    # free text with commas: tokens never recombine (more distinct tokens than cells)
    names = pd.Series([f"Smith{i}, John{i}" for i in range(30)])
    assert detect_multilabel(names) is None
    # a rare comma (< 5% of rows) is a single label that happens to contain one
    assert detect_multilabel(pd.Series(["a"] * 50 + ["b"] * 49 + ["a,b"])) is None
    # one-hot single label: not multilabel
    assert indicator_labels(pd.DataFrame({"id": [1, 2, 3], "u": [1, 0, 0], "v": [0, 1, 1]})) is None


def test_indicator_labels():
    df = pd.DataFrame({"id": [7, 8, 9, 10], "u": [1, 0, 1, 0], "v": [1, 1, 0, 0]})
    combos, info = indicator_labels(df)
    assert info["columns"] == ["u", "v"] and list(combos) == ["u,v", "v", "u", ""]


def test_one_vs_rest_wrapper():
    rng = np.random.default_rng(0)
    X, Z = _frame(rng, 300)
    ml = {"format": "delimited", "sep": ",", "labels": ["a", "b", "c"]}
    raw = pd.Series([",".join(t for t, z in zip("abc", r) if z) for r in Z])
    classes = sorted(pd.unique(raw))
    labels, M = multilabel_matrix(classes, ml)
    assert labels == ["a", "b", "c"] and M.shape == (len(classes), 3)
    y = raw.map({c: i for i, c in enumerate(classes)}).to_numpy()

    class Spec:  # minimal stand-in is refused: one-vs-rest needs the dataclass
        multilabel, classes_ = ml, classes
    try:
        OneVsRest({"family": "linear"}, Spec())
        raise AssertionError("expected TypeError")
    except (TypeError, AttributeError):
        pass

    from superagent.task import TaskSpec
    spec = TaskSpec(task_dir=".", modality="tabular", target="tags", classes=classes, metric="accuracy",
                    feature_cols=["x1", "x2", "cat"], text_cols=[], image_col=None, id_col="row_id",
                    has_val=False, n_rows={"train": 300}, multilabel=ml)
    for cfg in ({"family": "linear"}, {"family": "gbdt", "n_estimators": 30}):
        m = build(cfg, spec)
        assert isinstance(m, OneVsRest)
        m.fit(X[spec.feature_cols], y)
        P = m.predict_proba(X[spec.feature_cols])
        assert P.shape == (300, len(classes)) and np.allclose(P.sum(1), 1)
        assert (P.argmax(1) == y).mean() > 0.6  # learnable: far above chance over the label sets
    # a label constant in the fold keeps its constant
    m = build({"family": "linear"}, spec).fit(X[spec.feature_cols].iloc[:50], np.full(50, y[0]))
    assert all(isinstance(x, float) for x in m.models)


def test_render_labels():
    meta = {"target": "tags", "multilabel": {"format": "indicator", "columns": ["u", "v"], "sep": ","}}
    out = render_labels(meta, np.array(["u,v", "", "v"], dtype=object))
    assert list(out) == ["u", "v"] and out["u"].tolist() == [1, 0, 0] and out["v"].tolist() == [1, 0, 1]
    meta = {"target": "tags", "multilabel": {"format": "list", "sep": ",", "labels": ["a", "b"]}}
    assert render_labels(meta, np.array(["a,b"], dtype=object))["tags"][0] == '["a", "b"]'


def test_load_delimited_and_indicator(tmp_path):
    lt = load_task(_delimited_task(tmp_path / "d"))
    assert lt.spec.multilabel["format"] == "delimited" and lt.spec.multilabel["labels"] == ["a", "b", "c"]
    assert any(w.startswith("MULTILABEL") for w in lt.spec.warnings)
    assert set(lt.spec.classes) <= {"a", "b", "c", "a,b", "a,c", "b,c", "a,b,c"}
    assert lt.train[TARGET_COL].dtype.kind == "i"
    lt2 = load_task(_indicator_task(tmp_path / "i"))
    assert lt2.spec.multilabel["columns"] == ["is_a", "is_b", "is_c"]
    assert not {"is_a", "is_b", "is_c"} & set(lt2.spec.feature_cols)
    assert not {"is_a", "is_b", "is_c"} & set(lt2.test.columns)


def test_synthetic_multilabel_end_to_end(tmp_path, capsys):
    """Acceptance (spec 4.6): a synthetic multilabel task produces a valid file and a warning."""
    task, run = _delimited_task(tmp_path / "task"), tmp_path / "run"
    assert main(["run", str(task), "--out", str(run), "--timeout-min", "5", "--strategy", "floor"]) == 0
    spec = json.loads((run / "spec.json").read_text(encoding="utf-8"))
    assert any(w.startswith("MULTILABEL") for w in spec["warnings"])
    assert "load: MULTILABEL target" in capsys.readouterr().out
    pred = pd.read_csv(run / "final" / "predictions.csv")
    assert list(pred.columns) == ["row_id", "tags"] and len(pred) == 80
    assert all(set(s.split(",")) <= {"a", "b", "c"} for s in pred["tags"])
    assert main(["verify", str(run)]) == 0

    task2, run2 = _indicator_task(tmp_path / "task2"), tmp_path / "run2"
    assert main(["run", str(task2), "--out", str(run2), "--timeout-min", "5", "--strategy", "floor"]) == 0
    pred = pd.read_csv(run2 / "final" / "predictions.csv")
    assert list(pred.columns) == ["row_id", "is_a", "is_b", "is_c"] and len(pred) == 80
    assert set(np.unique(pred[["is_a", "is_b", "is_c"]].to_numpy())) <= {0, 1}
    assert main(["verify", str(run2)]) == 0
