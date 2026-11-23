"""S65 decision C evidence: run fault case 10 (quick) directly, bypassing the pytest skip guard, and report
whether the image ladder started (halved retry + terminal failed:oom), with or without bench/hardware.json rates.

Not part of the agent. Usage (repo root):  python scripts/case10_prereq.py <out_dir> <label>
Prints one JSON line: label, whether the embed_image rate is present, passed, every check, notes, minutes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))


def main() -> int:
    out, label = Path(sys.argv[1]), sys.argv[2]
    from conftest import calibrated
    from faults import suite as S
    from superagent.encoders import available
    from superagent.evaluate import IMAGE_FLOOR_ENCODER
    r = S.CASES[10](out, "quick")
    print(json.dumps({"label": label, "embed_image_rate": calibrated("embed_image"),
                      "floor_weights_cached": available(IMAGE_FLOOR_ENCODER), "passed": r["passed"],
                      "checks": r["checks"], "notes": r["notes"], "minutes": r["minutes"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
