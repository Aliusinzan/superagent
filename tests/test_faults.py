"""S18 fault suite (quick mode) + unit checks of the pieces it added: transient LLM errors, the OOM retry config,
the README unknown-metric rule, the watchdog's fatal status."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conftest import calibrated  # noqa: E402
from faults import suite as S  # noqa: E402
from superagent.executor import _halved, family_param  # noqa: E402
from superagent.metrics import UnknownMetricError  # noqa: E402
from superagent.task import _metric_from_text, _named_metric  # noqa: E402


# quick cases whose planner decisions read the measured rates: without bench/hardware.json the estimate
# falls back to 1.0 min (planner.py:491-493) and the remaining-time line flips:
#   case 3  - the ladder's embed_text rung is refused for time (evidence s59: rounds.jsonl "estimate 1.0 min
#             > 0.7 min left"), but the case asserts the encoder rung ran;
#   case 9  - kill + watchdog-resume timings (repro s58: dies without the rates, runs with them).
_QUICK_NEEDS_RATES = {3: ("embed_text",), 9: ("gbdt_lightgbm",)}


def _embed_image_floor_selectable() -> bool:
    """Case 10's prerequisite (S65 evidence, not a rate): the image floor is embed_image only when the switch is on
    and the DINOv2-S weights are cached (evaluate.py floor choice). Otherwise the floor is image_cnn, which has no
    ladder rungs (ladder.py), so the halved-retry / failed:oom rungs never run. Colab clean clone S65: fails with
    AND without the embed_image rate (floor image_cnn, ladder results []); gpu2 (weights cached) passes."""
    from superagent.encoders import available
    from superagent.evaluate import IMAGE_FLOOR_ENCODER
    from superagent.menu import load_switches
    return bool(load_switches().get("embed_image", False)) and available(IMAGE_FLOOR_ENCODER)


_QUICK_NEEDS_GPU = {3, 10}  # case 3: the encoder rung; case 10: the ladder rungs after the floor OOM (all GPU-only)


def _gpu_machine() -> bool:
    """Mirrors menu._guard: GPU-only families are refused when hardware says cuda is False ('needs a GPU; none on
    this machine'). S67 evidence: on the CPU-only main device quick[3]/[10] fail because every rung they assert on is
    refused; on GPU machines (gpu2, Colab L4) both pass."""
    from superagent.menu import load_hardware
    return bool(load_hardware().get("cuda"))


@pytest.mark.parametrize("case", sorted(S.CASES))
def test_fault_case_quick(case, tmp_path):
    if case in _QUICK_NEEDS_GPU and not _gpu_machine():
        pytest.skip(f"case {case} exercises GPU-only rungs; this machine has no CUDA GPU (menu refuses them)")
    if case in _QUICK_NEEDS_RATES and not calibrated(*_QUICK_NEEDS_RATES[case]):
        pytest.skip(f"case {case} needs bench/hardware.json rates (minutes=None on a clean clone)")
    if case == 10 and not _embed_image_floor_selectable():
        pytest.skip("case 10 needs the embed_image floor (DINOv2-S weights cached: scripts/setup_weights.py); "
                    "the image_cnn fallback floor has no ladder rungs to exercise the OOM retry")
    r = S.CASES[case](tmp_path, "quick")
    assert r["passed"], json.dumps({k: r.get(k) for k in ("checks", "notes", "log_tail")}, indent=1)[-4000:]
    assert json.loads((tmp_path / f"case{case:02d}" / "result.json").read_text(encoding="utf-8"))["passed"]


def test_named_unknown_metric_stops_but_plain_readmes_do_not():
    assert _named_metric("Evaluation metric: Zorblax coefficient.") == "Zorblax coefficient"
    assert _named_metric("Submissions are evaluated using the Zorblax score.") == "Zorblax score"
    for ok in ("The model is evaluated on the test set.", "Predict `label`. Report accuracy.",
               "Submissions are evaluated by the macro F1 score.", "Metric: **accuracy**"):
        assert _named_metric(ok) is None, ok
    with pytest.raises(UnknownMetricError, match="minute 0"):
        _metric_from_text("Evaluation metric: Zorblax coefficient.", {}, [])
    w = []
    assert _metric_from_text("Predict the target.", {}, w) == "accuracy" and "defaulting" in w[0]


def test_oom_retry_config_uses_family_defaults_and_only_known_params():
    assert family_param("embed_image", "batch_size") == 64
    assert family_param("embed_image", "grad_accum") is None
    assert _halved({"family": "embed_image", "model": "m"}) == {"family": "embed_image", "model": "m", "batch_size": 32}
    assert _halved({"family": "image_cnn", "batch_size": 64})["grad_accum"] == 2
    assert family_param("linear", "batch_size") is None          # no batch: no OOM retry


def test_llm_error_transient_flag():
    from superagent.llm import LLMError
    assert LLMError("x").transient is False and LLMError("x", transient=True).transient is True


def test_csv_repairs_trailing_delimiters_and_bom(tmp_path):
    from superagent.task import _read_table
    p = tmp_path / "train.csv"
    p.write_text("﻿id,x,label\n1,0.5,pos,\n2,0.25,neg,\n3,0.75,pos,\n", encoding="utf-8")
    w = []
    df = _read_table(p, warnings=w)
    assert list(df.columns) == ["id", "x", "label"] and df["label"].tolist() == ["pos", "neg", "pos"]
    assert "trailing delimiter on the data rows ignored" in w[0]
    q = tmp_path / "val.tsv"
    q.write_text("id\tx\tlabel\t\n1\t0.5\tpos\t\n", encoding="utf-8")
    w = []
    assert list(_read_table(q, warnings=w).columns) == ["id", "x", "label"] and "empty column" in w[0]
    clean = tmp_path / "clean.csv"
    clean.write_text("id,x\n1,2\n", encoding="utf-8")
    w = []
    _read_table(clean, warnings=w)
    assert w == []


def test_leak_strength_flags_a_label_coded_number_not_a_continuous_feature():
    import numpy as np
    import pandas as pd
    from superagent.profile import _neighbour_agreement
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 400))
    x = pd.Series(rng.normal(size=400) + 0.8 * y)
    leak = pd.Series(y * 10**6 + rng.permutation(400))
    assert _neighbour_agreement(leak, y) > 0.95
    assert _neighbour_agreement(x, y) < 0.5


def test_macro_f1_score_phrase_is_macro():
    from superagent.metrics import find_metric_in_text
    assert find_metric_in_text("evaluated by the macro F1 score")[0] == "f1_macro"
    assert find_metric_in_text("weighted F1-score")[0] == "f1_weighted"
    assert find_metric_in_text("report the F1 score") == ["f1"]


def test_imgread_forces_three_channels_and_flags_undecodable_files(tmp_path):
    import numpy as np
    from PIL import Image
    from superagent.imgread import open_rgb, readable, scan
    g = np.tile(np.arange(0, 256, 16, dtype=np.uint8), (8, 1))
    files = {"l.png": Image.fromarray(g), "rgba.png": Image.fromarray(np.dstack([g, g, g, g])),
             "p.png": Image.fromarray(np.dstack([g, g, g])).convert("P"),
             "i16.png": Image.fromarray(g.astype(np.uint16) * 257), "rgb.jpg": Image.fromarray(np.dstack([g, g, g]))}
    for name, im in files.items():
        im.save(tmp_path / name)
    for name in files:
        im = open_rgb(tmp_path / name)
        assert im.mode == "RGB" and im.size == (16, 8), name
    a = np.asarray(open_rgb(tmp_path / "i16.png"))
    assert a[0, 0, 0] == 0 and a[0, -1, 0] == 255   # 16-bit rescaled by its range, not clipped to white
    b = (tmp_path / "rgb.jpg").read_bytes()
    (tmp_path / "cut.jpg").write_bytes(b[: len(b) // 2])
    (tmp_path / "empty.png").write_bytes(b"")
    paths = [tmp_path / n for n in [*files, "cut.jpg", "empty.png", "missing.png"]]
    assert readable(paths).tolist() == [True] * 5 + [False] * 3
    assert scan([tmp_path / "l.png"])[0] == {"mode": "L", "w": 16, "h": 8}


def test_text_truncation_from_profile_clamped_by_the_rung_encoder():
    import pandas as pd
    from superagent.encoders import max_tokens
    from superagent.ladder import TEXT_RUNG_ENCODER, _text_len
    from superagent.profile import text_truncation
    short = pd.DataFrame({"t": ["a few words here"] * 50})
    assert text_truncation(short, ["t"])["max_len"] == 256
    long = pd.DataFrame({"t": [" ".join(["w"] * 600)] * 50, "u": [" ".join(["w"] * 100)] * 50})
    tt = text_truncation(long, ["t", "u"])
    assert tt["tokens_p95"] == 910 and tt["max_len"] == 1024 and tt["max_len_per_column"] == 1024
    assert _text_len({"text_truncation": tt}, False) == {"max_len": 512}       # bge-small's position limit
    assert _text_len({"text_truncation": text_truncation(short, ["t"])}, False) == {}  # runner default kept
    assert _text_len(None, True) == {}
    assert max_tokens(TEXT_RUNG_ENCODER, 4096) == 512 and max_tokens("BAAI/bge-m3", 4096) == 4096


def test_tabular_twins_need_a_mutual_unique_match():
    import numpy as np
    import pandas as pd
    from superagent.structure import _tabular_twins
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(12)})  # i.i.d. look-alikes: no pair
    df["a"], df["b"] = rng.gamma(2.0, 1.0, n), rng.gamma(2.0, 1.0, n)    # one real pair
    df["copy"] = df["f0"]                                                # identical column: never a pair
    df["h"] = rng.choice(list("abcdefgh"), n)
    df["g"] = rng.choice(list("abcdefgh"), n)                            # categorical pair (same value set)
    pairs = [(p["a"], p["b"], p["kind"]) for p in _tabular_twins(df, list(df.columns))]
    assert pairs == [("a", "b", "numeric"), ("h", "g", "categorical")]


def test_row_keys_and_conflicts_match_the_string_form():
    import numpy as np
    import pandas as pd
    from superagent.structure import _row_keys, conflicting_duplicates
    df = pd.DataFrame({"x": [1.0, 1.0, np.nan, np.nan, 2.5, 2.5, 3.0],
                       "c": ["u", "u", None, None, "v", "w", "u"],
                       "k": [1, 1, 2, 2, 3, 3, 4]})
    y = pd.Series([0, 1, 1, 1, 0, 1, 0])
    old = pd.util.hash_pandas_object(df.astype(object).where(df.notna(), "<NA>").astype(str), index=False)
    new = _row_keys(df)
    assert (new.duplicated().to_numpy() == old.duplicated().to_numpy()).all()
    assert pd.factorize(new)[0].tolist() == pd.factorize(old)[0].tolist()
    res = conflicting_duplicates(new, y)
    assert (res["conflicting_groups"], res["conflicting_rows"], res["noise_floor_errors"]) == (1, 2, 1)


def test_large_float_tables_become_float32_and_the_profile_samples(monkeypatch, tmp_path):
    import numpy as np
    import pandas as pd
    import superagent.profile as P
    import superagent.task as T
    rng = np.random.default_rng(1)
    n = 3000
    tr = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n), "k": rng.integers(0, 3, n)})
    tr["label"] = np.where(tr["x"] > 0, "p", "q")
    tr.to_csv(tmp_path / "train.csv", index=False)
    tr.drop(columns="label").head(50).to_csv(tmp_path / "test.csv", index=False)
    (tmp_path / "README.md").write_text("Predict `label`. Report accuracy.", encoding="utf-8")
    small = T.load_task(tmp_path)
    assert small.train["x"].dtype == np.float64 and "float32_columns" not in small.spec.sources
    assert "profiled_rows" not in P.profile(small)
    monkeypatch.setattr(T, "FLOAT32_ABOVE_BYTES", 1000)
    monkeypatch.setattr(P, "PROFILE_ROWS", 500)
    big = T.load_task(tmp_path)
    assert big.train["x"].dtype == np.float32 and big.test["z"].dtype == np.float32
    assert big.train["k"].dtype == np.int64 and big.spec.sources["float32_columns"] == 2
    assert any("stored as float32" in w for w in big.spec.warnings)
    prof = P.profile(big)
    assert prof["profiled_rows"]["sampled"] == 500 and prof["profiled_rows"]["of"] == n
    assert sum(v["count"] for v in prof["class_balance"].values()) == n


def test_linear_fits_large_design_matrices_in_float32(monkeypatch):
    import numpy as np
    import pandas as pd
    import superagent.pipelines as P
    from superagent.task import TaskSpec
    rng = np.random.default_rng(2)
    n = 2000
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.choice(["u", "v"], n)})
    X.loc[::17, "a"] = np.nan
    y = (X["b"].to_numpy() + (X["c"] == "u").to_numpy() + rng.normal(size=n) > 0.5).astype(int)
    spec = TaskSpec(task_dir=".", modality="tabular", target="y", classes=[0, 1], metric="accuracy",
                    feature_cols=["a", "b", "c"], text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": n, "val": 0, "test": 0}, positive_label=1, readme="", sources={}, warnings=[])
    small = P.build({"family": "linear", "C": 1.0}, spec).fit(X, y)
    assert small.dtype == np.float64 and small.model[-1].coef_.dtype == np.float64
    monkeypatch.setattr(P, "LINEAR_FLOAT32_ABOVE_BYTES", 1000)
    Xc = X.copy()
    big = P.build({"family": "linear", "C": 1.0}, spec).fit(Xc, y)
    assert big.dtype == np.float32 and big.model[-1].coef_.dtype == np.float32
    assert Xc.equals(X)  # in-place imputation/scaling never touches the caller's frame
    assert np.abs(big.predict_proba(X) - small.predict_proba(X)).max() < 1e-3
    # the large-matrix numeric prep = the sklearn imputer + indicator + scaler + passthrough it replaces
    Z = big.enc.transform(X).to_numpy(dtype=np.float64)
    ref = small.model[0].transform(Z)
    assert np.abs(big.model[0].transform(Z.astype(np.float32)) - ref).max() < 1e-5
