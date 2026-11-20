"""K2 check for the codegen escape hatch (3.2): run the hatch on copies of finished runs' prepared state (spec,
profile, structure, folds, data, sealed, floor) with a fixed set of generic requests, and count crashes.

K2 (spec, kill criterion; Architecture & Build Plan "S4", Tiered Build Strategy "Kill criterion K2"): the
sandboxed **Flash** codegen crash rate is **below 15%** on the 8 practice sets -> codegen is promoted from a
restricted escape hatch to an equal planner action; otherwise it stays restricted (`planner.codegen_max`).

    python scripts/k2_check.py --from-run runs/<run> [--from-run ...] --out runs/k2_<tag>
        [--draft-role flash] [--max-cny 1.5] [--dry]

Definitions (computed from `<run>/codegen/attempts.jsonl`, one line per generated function):
    crash       an attempt rejected by gates 1-5 (ast, imports, dry_run, shape, cv): the generated code did not
                run cleanly through the sandbox and the cross-validation. A gate-6 loss (`not_better`) is an
                outcome, not a crash. An LLM call that returned no usable code (`llm` / `no_code`) is counted
                separately (no code reached the sandbox).
    crash_rate  crashes / generated functions (drafts and repairs) over all applicable sets: the K2 number.
    Also reported: the draft-only crash rate (first attempt of each request) and the unrecovered rate
    (requests still failing after the three flash repairs), and `normalized`: functions that went through the
    gates only after a recorded pre-gate rewrite (`codegen.normalize_source`, s51), so a reader can see how much
    of the crash rate the rewrites absorb (they are not crashes: the rewritten code passed every gate itself).
    `column_rewrites` likewise counts functions whose output went through the gate-4 column selection
    (`codegen.select_columns`, s54: all-missing columns dropped, more than 50 trimmed to the first 50); the kept
    columns passed every output check. Each request's rewrite notes are listed in its `request_log` entry.

Requests: the same three generic briefs on every set (two make_features, one augment; nothing names a task or
dataset). The base config is the set's floor config when it is a tabular family (gbdt, mixed_gbdt, linear),
else a plain gbdt on the generated columns (then only the make_features requests: `augment` keeps the input
columns, and a text-only base has none a gbdt can read). A set whose only input is an image column is not applicable: the
hatch's functions read table columns, never image files (reported as such, not counted).

Live mode makes paid calls: per request one draft call (`--draft-role`, default flash) and up to three flash
repairs; a fresh ledger + cache per set. `--max-cny` caps the official CNY of the whole check: a request starts
only when the spend so far plus its worst case (every call at max_tokens) fits under the cap.
--dry answers with a local fake (a fixed generic function, no network, no ledger) to check the plumbing and time
the sandbox + CV; it reports the projected worst-case cost of the live check at the official prices.
Writes <out>/summary.json and prints it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COPY = ["spec.json", "profile.json", "structure.json", "folds.json", "folds.npy", "groups.npy", "manifest.json",
        "data", "sealed", "exps/floor"]
K2_THRESHOLD = 0.15
CRASH_STAGES = ("ast", "imports", "dry_run", "shape", "cv")
DEFAULT_BASE = {"family": "gbdt", "name": "k2_gbdt_base"}
REQUESTS = [
    ("make_features", "Row-wise numeric features from the existing columns: ratios, differences or products of "
                      "numeric columns; length, word, digit, upper-case and punctuation counts of string columns; "
                      "missing-value flags."),
    ("make_features", "Row-wise features that parse structure inside string or categorical values: split codes "
                      "or delimited parts, extract numbers or keywords, map ordered categories to integers. "
                      "Return numbers only."),
    ("augment", "Oversample the rarer classes among the training rows to reduce class imbalance: copy rows of "
                "under-represented classes and add small Gaussian noise to numeric columns only; keep every column."),
]
REPAIR_EXTRA_TOKENS = 5000   # worst-case growth of a repair prompt: the previous code + the error + 40 trace lines

DRY_FEATURES = '''import pandas as pd


def make_features(df):
    out = pd.DataFrame(index=df.index)
    for i, c in enumerate(list(df.columns)[:20]):
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            out[f"f{i}_abs"] = s.astype(float).abs()
        else:
            out[f"f{i}_len"] = s.astype(str).str.len().astype(float)
    return out
'''
DRY_AUGMENT = '''import numpy as np
import pandas as pd


def augment(X, y):
    return pd.concat([X, X], ignore_index=True), np.concatenate([y, y])
'''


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


def base_config(run: Path, spec) -> tuple[dict | None, str | None]:
    """(base config, None) or (None, reason the set is not applicable)."""
    from superagent.codegen import TABULAR_FAMILIES
    readable = [c for c in spec.feature_cols if c != spec.image_col]
    if not readable:
        return None, "image-only input: codegen functions read table columns, not image files"
    p = run / "exps" / "floor" / "config.json"
    floor = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if floor.get("family") in TABULAR_FAMILIES:
        return dict(floor), None
    return dict(DEFAULT_BASE), None


class FakeLLM:
    """Dry run: a fixed generic function per kind; no network, no ledger."""
    ledger = None

    def chat(self, role, messages, *, schema=None, **kw):
        from superagent.llm import LLMResult
        kind = "augment" if '"kind": "augment"' in messages[1]["content"] else "make_features"
        code = DRY_AUGMENT if kind == "augment" else DRY_FEATURES
        res = LLMResult(text=json.dumps({"code": code}), role=role)
        res.parsed = schema(code=code, rationale="dry run") if schema is not None else None
        return res


def worst_case_cny(messages: list[dict], price, max_tokens: int, max_repairs: int) -> Decimal:
    """Every call at max_tokens: the draft, then max_repairs repairs (or redrafts) with the prompt grown by the
    code + trace; each of those asks may add one JSON-validation repair call inside `LLMClient.chat` (s50 p02
    showed it: `codegen:repair`), whose prompt carries at most the previous reply (max_tokens) more."""
    from superagent.ledger import estimate_prompt_tokens
    n = estimate_prompt_tokens(messages)

    def ask(m: int) -> Decimal:
        return price.cost(m, max_tokens) + price.cost(m + max_tokens, max_tokens)
    return ask(n) + max_repairs * ask(n + REPAIR_EXTRA_TOKENS)


def classify(attempts: list[dict]) -> dict:
    """Counts over one run's attempts.jsonl lines (see the module docstring)."""
    gen = [a for a in attempts if a.get("stage") != "llm"]
    crashes = [a for a in gen if a.get("outcome") == "rejected" and a.get("stage") in CRASH_STAGES]
    drafts = [a for a in gen if a.get("attempt") == 0]
    by_exp: dict[str, list[dict]] = {}
    for a in attempts:
        by_exp.setdefault(a["exp_id"], []).append(a)
    finals = [sorted(v, key=lambda a: a.get("attempt", 0))[-1] for v in by_exp.values()]
    stages: dict[str, int] = {}
    for a in crashes:
        stages[a["stage"]] = stages.get(a["stage"], 0) + 1
    return {"requests": len(by_exp), "functions": len(gen), "crashes": len(crashes),
            "draft_functions": len(drafts),
            "draft_crashes": sum(1 for a in drafts if a.get("outcome") == "rejected" and a.get("stage") in CRASH_STAGES),
            "no_code": sum(1 for a in attempts if a.get("stage") == "llm"),
            "unrecovered": sum(1 for a in finals if a.get("stage") != "gate"),
            "clean_runs": sum(1 for a in finals if a.get("stage") == "gate"),
            "accepted": sum(1 for a in finals if a.get("outcome") == "accepted"),
            "normalized": sum(1 for a in gen if a.get("normalized")),
            "column_rewrites": sum(1 for a in gen if a.get("column_rewrites")),
            "crash_stages": stages}


def requests_for(spec) -> list[tuple[str, str]]:
    """`augment` keeps the input columns, so a base model without table columns (text-only input, gbdt on the
    generated columns only) would train on no feature at all: augment applies only when table columns exist."""
    tab = [c for c in spec.feature_cols if c != spec.image_col and c not in set(spec.text_cols)]
    return [r for r in REQUESTS if r[0] != "augment" or tab]


def rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def check_run(run: Path, client, *, draft_role: str, base: dict, cap: Decimal | None, spent_before: Decimal,
              price, requests=REQUESTS, timeout_s: float = 1800.0) -> dict:
    """Run every request on one prepared run; stops early when the next request's worst case breaks the cap."""
    from superagent.codegen import MAX_REPAIRS, Codegen
    from superagent.ledger import ledger_total
    from superagent.state import read_jsonl
    cg = Codegen(run, client, timeout_s=timeout_s, draft_role=draft_role)
    worst_total = Decimal(0)
    stop = None
    done = []
    for j, (kind, brief) in enumerate(requests, 1):
        worst = worst_case_cny(cg.messages(kind, brief, base), price, cg.max_tokens, MAX_REPAIRS)
        worst_total += worst
        led = getattr(client, "ledger", None)
        spent = spent_before + (ledger_total(led.path) if led is not None and led.path.exists() else Decimal(0))
        if cap is not None and spent + worst > cap:
            stop = f"spend cap: CNY {spent:.4f} spent + worst case {worst:.4f} > {cap}"
            break
        t0 = time.time()
        out = cg.attempt(kind, brief, base, exp_id=f"k{j:02d}", incumbent="floor")
        done.append({"exp_id": f"k{j:02d}", "kind": kind, "minutes": round((time.time() - t0) / 60, 2),
                     "attempts": out["codegen"]["attempts"], "final_stage": out["codegen"]["final_stage"],
                     "final_outcome": out["codegen"]["final_outcome"], "accepted": out["codegen"]["accepted"],
                     "rewrites": out["codegen"].get("rewrites") or []})
    counts = classify(read_jsonl(run / "codegen" / "attempts.jsonl"))
    return {"request_log": done, "stop": stop, "worst_case_cny": str(worst_total.quantize(Decimal("1e-6"))), **counts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-run", required=True, type=Path, action="append")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--draft-role", default="flash", choices=["flash", "pro"])
    ap.add_argument("--max-cny", type=float, default=None, help="official CNY cap for the whole check")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)

    from superagent import cli
    from superagent.ledger import ledger_total, load_prices
    from superagent.llm import models_from_config
    from superagent.menu import ROOT as MROOT
    from superagent.task import TaskSpec

    cfg = cli.load_config()
    models = models_from_config(cfg)
    price = load_prices(MROOT / "prices.yaml")[models["flash"]]   # draft + repairs: flash (K2 is about flash)
    if a.draft_role != "flash":
        price = max(price, load_prices(MROOT / "prices.yaml")[models["pro"]],
                    key=lambda p: p.cost(1000, 1000))                  # conservative worst case
    cap = None if a.max_cny is None else Decimal(str(a.max_cny))
    a.out.mkdir(parents=True, exist_ok=True)
    rows, spent = [], Decimal(0)
    for i, src in enumerate(a.from_run, 1):
        run = a.out / f"run{i}"
        prepare(src, run)
        spec = TaskSpec.from_json((run / "spec.json").read_text(encoding="utf-8"))
        base, why = base_config(run, spec)
        row = {"run": i, "from_run": str(src), "modality": spec.modality, "base": base}
        if base is None:
            row["not_applicable"] = why
            rows.append(row)
            print(json.dumps(row, default=str), flush=True)
            continue
        if a.dry:
            client = FakeLLM()
        else:
            os.environ["SA_LEDGER_ROOT"] = str(a.out / f"ledgers{i}")   # fresh ledger + cache: no replay
            client, reason = cli.build_llm(cfg, Path(spec.task_dir), run, f"k2_{i}")
            if client is None:
                raise SystemExit(f"LLM unavailable: {reason}")
        t0 = time.time()
        row.update(check_run(run, client, draft_role=a.draft_role, base=base, cap=None if a.dry else cap,
                             spent_before=spent, price=price, requests=requests_for(spec)))
        row["minutes"] = round((time.time() - t0) / 60, 2)
        if not a.dry:
            row["cny_official"] = str(ledger_total(client.ledger.path))
            spent += Decimal(row["cny_official"])
        row["crash_rate"] = rate(row["crashes"], row["functions"])
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
        if row.get("stop"):
            break
    ran = [r for r in rows if "functions" in r]
    tot = {k: sum(r[k] for r in ran) for k in ("requests", "functions", "crashes", "draft_functions",
                                                 "draft_crashes", "no_code", "unrecovered", "clean_runs", "accepted",
                                                 "normalized", "column_rewrites")}
    crash_rate = rate(tot["crashes"], tot["functions"])
    summary = {"dry": a.dry, "draft_role": a.draft_role, "threshold": K2_THRESHOLD, "runs": rows, **tot,
               "applicable_sets": len(ran), "not_applicable_sets": sum(1 for r in rows if "not_applicable" in r),
               "crash_rate": crash_rate, "draft_crash_rate": rate(tot["draft_crashes"], tot["draft_functions"]),
               "unrecovered_rate": rate(tot["unrecovered"], tot["requests"]),
               "stopped": next((r["stop"] for r in rows if r.get("stop")), None),
               "projected_worst_case_cny": str(sum((Decimal(r["worst_case_cny"]) for r in ran), Decimal(0))),
               "cny_official_total": None if a.dry else str(spent),
               "k2_pass": None if (a.dry or crash_rate is None) else crash_rate < K2_THRESHOLD}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    verdict = "" if summary["k2_pass"] is None else (" -> PASS" if summary["k2_pass"] else " -> FAIL")
    print(f"K2: {tot['crashes']} crashes in {tot['functions']} generated functions on {len(ran)} sets "
          f"(crash rate {crash_rate}){verdict}; worst case CNY {summary['projected_worst_case_cny']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
