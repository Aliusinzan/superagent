"""Cap this machine's VRAM in bench/hardware.json: usable <= CAP GB, guard = usable - 1.5 GB margin.
Run after every bench/day1_benchmark.py call (the bench rewrites hardware.json from its probe)."""
import json
import sys
from pathlib import Path

CAP = float(sys.argv[1]) if len(sys.argv) > 1 else 14.0
MARGIN = 1.5
p = Path(__file__).resolve().parents[1] / "bench" / "hardware.json"
hw = json.loads(p.read_text(encoding="utf-8"))
if not hw.get("cuda"):
    sys.exit("no CUDA in hardware.json")
before = (hw.get("vram_usable_gb"), hw.get("vram_guard_gb"))
hw["vram_usable_gb"] = round(min(float(hw.get("vram_usable_gb") or CAP), CAP), 2)
hw["vram_guard_gb"] = round(min(float(hw.get("vram_guard_gb") or CAP), hw["vram_usable_gb"] - MARGIN), 2)
hw["vram_cap_gb"] = CAP
p.write_text(json.dumps(hw, indent=2), encoding="utf-8")
print(f"VRAM clamp {CAP} GB: usable/guard {before} -> ({hw['vram_usable_gb']}, {hw['vram_guard_gb']})")
