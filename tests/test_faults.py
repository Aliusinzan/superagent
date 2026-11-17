"""S18 fault suite (quick mode) + unit checks of the pieces it added: transient LLM errors, the OOM retry config,
the README unknown-metric rule, the watchdog's fatal status."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faults import suite as S  # noqa: E402
from superagent.executor import _halved, family_param  # noqa: E402
from superagent.metrics import UnknownMetricError  # noqa: E402
from superagent.task import _metric_from_text, _named_metric  # noqa: E402


@pytest.mark.parametrize("case", sorted(S.CASES))
def test_fault_case_quick(case, tmp_path):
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
