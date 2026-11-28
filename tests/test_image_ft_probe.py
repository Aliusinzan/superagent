"""scripts/image_ft_probe.py: model-key parsing (the GPU path is exercised by the s79 smoke job on gpu2)."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def probe():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("image_ft_probe_under_test", ROOT / "scripts" / "image_ft_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_key_defaults_and_overrides(probe):
    assert probe.parse_key("facebook/dinov2-base", 1e-4, "standard") == ("facebook/dinov2-base", "standard", 1e-4)
    assert probe.parse_key("m@strong", 1e-4, "standard") == ("m", "strong", 1e-4)
    assert probe.parse_key("m@@2e-5", 1e-4, "light") == ("m", "light", 2e-5)
    with pytest.raises(ValueError):
        probe.parse_key("m@a@1e-4@x", 1e-4, "standard")
