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
