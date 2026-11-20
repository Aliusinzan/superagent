"""K9 check for rubric annotation (4.5): run only the rubric stage on copies of finished runs' prepared state
(spec, profile, structure, folds, data, sealed test, manifest, floor) and report whether the rubric features
beat the floor under the paired gate. K9 (spec, kill criterion): no gain on Task A and two text practice sets ->
4.5 ships disabled (`config.yaml` rubric.enabled stays false). Generic: nothing here reads a task or dataset name.

    python scripts/k9_check.py --from-run runs/<run> [--from-run runs/<run2> ...] --out runs/k9_<tag>
        [--budget-min 120] [--dry]

Live mode makes paid calls: one `pro` rubric call per run, then `flash` batches of 20 items over every unique
labelled row (a fresh ledger and cache per run, so nothing is replayed). The stage's own cost projection stops it
before the bulk when the projection exceeds its share of the budget; the summary shows the projection.
Only the training side is annotated here (no package stage, so no test rows are scored and the test hold is
released at the end).
--dry answers with a local fake (a fixed rubric, constant scores, no network, a throwaway ledger at test prices)
to check the plumbing and time the stage; its gate result means nothing.
Writes <out>/summary.json and prints it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COPY = ["spec.json", "profile.json", "structure.json", "folds.json", "folds.npy", "groups.npy", "manifest.json",
        "data", "sealed", "exps/floor"]
DRY_PRICES = ("as_of: 2026-10-21\ncurrency: CNY\nmodels:\n  dry-pro: {input_per_m: 4, output_per_m: 16}\n"
              "  dry-flash: {input_per_m: 1, output_per_m: 4}\n")


def prepare(src: Path, dst: Path) -> None:
    if dst.exists():
        raise SystemExit(f"{dst} exists; pick a fresh --out")
    if not (src / "spec.json").exists() or not (src / "exps" / "floor" / "cv.json").exists():
        raise SystemExit(f"{src} is not a finished run (no spec.json or floor)")
    for rel in COPY:
        s = src / rel
        if not s.exists():
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if s.is_dir() else shutil.copy2)(s, dst / rel)


class FakeLLM:
    """Dry run: a fixed generic rubric and constant mid scores; a real Ledger at dry prices, never charged."""

    models = {"pro": "dry-pro", "flash": "dry-flash"}

    def __init__(self, ledger):
        self.ledger = ledger

    def chat(self, role, messages, *, schema=None, **kw):
        from superagent.llm import LLMResult
        from superagent.rubric import N_ATTR, ITEM_COUNT_RE
        if messages[0]["content"].startswith("You design"):
            data = {"attributes": [{"name": f"dry{i}", "question": "dry run", "low": "", "high": ""}
                                   for i in range(N_ATTR)]}
        else:
            m = ITEM_COUNT_RE.search(messages[1]["content"])
            data = {"scores": [[3] * N_ATTR for _ in range(int(m.group(1)) if m else 0)]}
        res = LLMResult(text=json.dumps(data), role=role)
        res.parsed = schema.model_validate(data) if schema is not None else None
        return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", required=True, type=Path, action="append")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--budget-min", type=float, default=120.0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)

    from superagent import cli
    from superagent.ledger import Caps, Ledger, ledger_total, load_prices
    from superagent.planner import Planner
    from superagent.rubric import run_rubric
    from superagent.task import TaskSpec

    cfg = cli.load_config()
    rcfg = cfg.get("rubric") or {}
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, src in enumerate(a.from_run, 1):
        run = a.out / f"run{i}"
        prepare(src, run)
        spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
        if a.dry:
            pp = a.out / "dry_prices.yaml"
            pp.write_text(DRY_PRICES, encoding="utf-8")
            client = FakeLLM(Ledger(a.out / f"ledgers{i}", f"k9dry_{i}", load_prices(pp), Caps.from_config(cfg),
                                    run_dir=run))
        else:
            os.environ["SA_LEDGER_ROOT"] = str(a.out / f"ledgers{i}")   # fresh ledger + cache: no replay
            client, reason = cli.build_llm(cfg, Path(spec.task_dir), run, f"k9_{i}")
            if client is None:
                raise SystemExit(f"LLM unavailable: {reason}")
        t0 = time.time()
        pl = Planner(run, client, t_budget_min=a.budget_min, timeout_s=1800)
        rec = run_rubric(pl, share=float(rcfg.get("time_share", 0.25)), cost_share=float(rcfg.get("cost_share", 0.4)))
        hold = rec.get("hold") or {}
        if hold.get("call_id") and not hold.get("released"):
            client.ledger.release(hold["call_id"])   # no package stage here: the test rows are never scored
        hyp = rec.get("hypothesis") or {}
        row = {"run": i, "from_run": str(src), "modality": spec.modality, "text_cols": len(spec.text_cols),
               "minutes": round((time.time() - t0) / 60, 2), "skipped": rec.get("skipped"), "stop": rec.get("stop"),
               "error": rec.get("error"), "labelled_items": rec.get("labelled_items"),
               "projection": rec.get("projection"), "experiments": rec.get("experiments"),
               "hypothesis": hyp.get("status"), "observed_gain": hyp.get("observed_gain"),
               "k9_gain": hyp.get("status") == "confirmed",
               "attributes": [x.get("name") for x in rec.get("attributes") or []]}
        row["cny_official"] = str(ledger_total(client.ledger.path))
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
    gains = sum(r["k9_gain"] for r in rows)
    summary = {"dry": a.dry, "runs": rows, "k9_gains": gains,
               "k9_note": "K9 passes when Task A and two text practice sets each show a confirmed gain"}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"K9: confirmed gain in {gains} of {len(rows)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
