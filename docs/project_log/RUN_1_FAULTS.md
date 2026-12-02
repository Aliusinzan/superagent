# RUN_1_FAULTS.md — handoff to the next (fix) session

Generated 2026-11-19 at ~12:41 CST by the Hermes cron follow-up for the s32 GREEN branch.

Scope of this review: the s32 ablation evidence, the paid LLM smoke, the two bounded live
`hybrid+` runs on the sample tasks, `superagent verify` output, and the full offline pytest
suite. Every item below is backed by a file path under `C:/superagent/runs/` (allexceptions noted).

**Verdict of this run:** GREEN ablation; all paid calls and both live runs succeeded; full suite
green. **2 distinct faults found (3 observed instances).** Both are low severity — neither
blocks the model, the caps, or `verify`. There are no RED items, no API errors, no failed arms,
no verify failures, and no failing tests.

Open targets are unchanged and are NOT part of this fault list: coupon floor 74.63% vs the
75.8% ± 1 Gate 1 target; coupon hand-written ops 75.29% vs ~76.4%. Both wait on TA Q3.

---

## FAULT-1 — The "live" smoke reuses a stale cache and can silently make zero network calls

- **Where:** `scripts/llm_smoke.py` — `client_for()` (lines 102–107) and `cmd_live()` (lines
  110–149); tag is derived from `--profile` at line 176 (`tag = a.profile or "custom"`), so the
  ledger/cache directory `runs/llm_smoke/<tag>/` is persistent across smoke invocations.
- **Exact observed text** (`runs/nightly-2026-11-19-s32/llm_smoke.log`, first invocation,
  `python scripts/llm_smoke.py --profile deepseek`):
  - `pass 1 pro   DeepSeek-V4-Pro: replay=True usage={'prompt_tokens': 52, 'completion_tokens': 20, 'reasoning_tokens': 0} finish=stop official CNY 0.000000 json=ok answer=ok`
  - `pass 1 flash DeepSeek-V4.1-Flash: replay=True usage={'prompt_tokens': 53, 'completion_tokens': 20, 'reasoning_tokens': 0} finish=stop official CNY 0.000000 json=ok answer=ok`
  - `ledger total CNY 0.001274; OK; summary runs\llm_smoke\deepseek\summary.json`
  - The script reported `OK` and exit 0 even though pass 1 made **no** request (`replay=True`
    for both roles). The cache was left by the S13 smoke on 2026-11-18.
- **Impact:** a "live smoke" can pass without ever contacting the endpoint, so the connectivity
  check it is supposed to provide is void on every repeat run. No money was wrongly spent
  (the opposite: no call was made), but a genuine API outage would go undetected.
- **What to fix:** give each live smoke a unique run tag (e.g. timestamp, or a `--fresh-cache`
  flag that clears/ignores `runs/llm_smoke/<tag>/cache` before pass 1), and assert that pass 1
  has `replay=False` for both roles; only pass 2 may replay. Add an offline regression test
  that pre-seeds the cache and asserts the smoke either invalidates it or fails loudly.
- **Workaround used this session (not a fix):** re-ran with `--pro DeepSeek-V4-Pro --flash
  DeepSeek-V4.1-Flash` (no `--profile`), which selects tag `custom` and a fresh cache; pass 1
  then showed `replay=False` for both roles and the cached pass 2 cost CNY 0.
- **Evidence:** `runs/nightly-2026-11-19-s32/llm_smoke.log`; `runs/llm_smoke/deepseek/summary.json`;
  `runs/llm_smoke/custom/summary.json`.

---

## FAULT-2 — LLM-written run-report narrative understates the final task spend (2 instances)

The deterministic "## LLM cost (from the task ledger)" section is correct in both reports;
only the LLM narrative paragraph is stale. Root cause: `report/facts.json` snapshots the
ledger *before* the `report` flash call is issued and billed, so the number given to the LLM
excludes the report call's own cost.

### FAULT-2a — coupon

- **Exact text, narrative** (`runs/run2_live_coupon/final/run_report.md`, line 40):
  `... Task spend was 0.7058 CNY against an 18.0 cap, with 0.1764 CNY platform-billed.`
- **Exact text, deterministic section** (same file, lines 44–45):
  `- Platform bill (HKUST(GZ) prices, what is charged): CNY 0.178114750 this attempt, CNY 0.178114750 for the task.`
  `- Official prices (basis of the caps CNY 16.0 per attempt / CNY 18.0 per task): CNY 0.712459000 for the task.`
- **Facts snapshot:** `runs/run2_live_coupon/report/facts.json`, lines 156–163 —
  `"task_spent": 0.7058`, `"platform_task_billed": 0.1764`. The `report` call
  (`runs/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl`, lines 21–22) added
  `cost_cny 0.006676` / `platform_cost_cny 0.001669` afterwards, giving the final totals.
- **Ledger anomaly:** the same document reports two different "task spend" figures, 0.7058 and
  0.712459. No cap was breached (both far below ¥16/¥18); no double billing or duplicate lines
  (verify ok, 22 lines).
- **What to fix:** either label the snapshot explicitly as "spend before the report call" in
  `report/facts.json` and in the prompt, or exclude `llm_cost_cny` from the LLM narrative facts
  and let the deterministic section be the sole cost statement. Test: a run_report generated
  after a `report` call must contain no cost figure that disagrees with the final ledger.
- **Evidence:** `runs/run2_live_coupon/final/run_report.md` (lines 40, 44–45);
  `runs/run2_live_coupon/report/facts.json`; `runs/run2_live_coupon/report/summary.json`;
  `runs/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl`.

### FAULT-2b — headlines

- **Exact text, narrative** (`runs/run2_live_headlines/final/run_report.md`, line 40):
  `... Task spend was 0.5846 CNY against an 18.0 cap, with 0.1462 CNY platform-billed; the planner used 9.31 minutes.`
- **Exact text, deterministic section** (same file, lines 44–45):
  `- Platform bill (HKUST(GZ) prices, what is charged): CNY 0.147822000 this attempt, CNY 0.147822000 for the task.`
  `- Official prices (basis of the caps CNY 16.0 per attempt / CNY 18.0 per task): CNY 0.591288000 for the task.`
- **Ledger evidence:** `runs/ledgers/headlines_ctr_clean/llm_calls.jsonl`, lines 19–20 — the
  `report` call added `cost_cny 0.006666` / `platform_cost_cny 0.0016665` to a pre-call total
  of 0.584622.
- **What to fix:** same as FAULT-2a (one fix covers both instances).
- **Evidence:** `runs/run2_live_headlines/final/run_report.md` (lines 40, 44–45);
  `runs/run2_live_headlines/report/summary.json`;
  `runs/ledgers/headlines_ctr_clean/llm_calls.jsonl`.

---

## Areas checked with NO fault found

- **s32 ablation (GREEN):** `runs/ablation/s32/runs.jsonl` — 12 lines, every `rc=0` and
  `verify_rc=0`. `runs/ablation/s32/ablation.json` — 12 rows, every `complete=true`,
  `verify="ok"`, `llm_cny=0.0`. `runs/ablation/s32/ablation.md` — all 12 table rows, every
  `Verify` column `ok`. Both runner steps `ablation_s32` (exit 0, 134.68 min) and
  `ablation_s32_report` (exit 0, 0.01 min); `last.exit == 0`. No incomplete or verify-failed
  arm. Note: runner state is `idle` after a successful queue, not `done`.
- **Live smoke (genuine run):** pass 1 pro/flash `replay=False`, JSON valid, answer 391,
  `reasoning_tokens 0`; pass 2 both `replay=True` at CNY 0 (the required zero-cost cached rerun).
  No API error, no outage, no cap issue. (The stale-cache design issue is FAULT-1.)
- **Live coupon run:** exit 0; floor GBDT selected, CV 0.7463 ± 0.0063, val 0.7443; 4 of a
  possible 30 planner rounds, stop reason `4 non-confirmed rounds in a row`; 3 hypotheses
  refuted, 1 inconclusive, 0 confirmed; 2 analyst hypotheses used with 1 flash JSON repair;
  `standalone_identical: true`; report included (1 attempt, `ok: true`, 0 untraceable numbers).
  `superagent verify` exit 0 (22 ledger lines, CNY 0.712459 official / 0.178114750 platform).
- **Live headlines run:** exit 0; floor pair_tfidf selected, CV 0.6715 ± 0.0019, val 0.6957;
  4 planner rounds, same stop reason, 4 refuted, 0 confirmed; analyst queued 0 hypotheses;
  `standalone_identical: true`; report included (1 attempt, `ok: true`, 0 untraceable numbers).
  `superagent verify` exit 0 (20 ledger lines, CNY 0.591288 official / 0.147822000 platform).
- **Menu refusals in the headlines run are expected guard behaviour, NOT faults**
  (`runs/run2_live_headlines/menu_refusals.jsonl`): `finetune_text model 'distilbert-base-uncased'
  is not a registered text encoder`; `feature_ops need a tabular family (gbdt, mixed_gbdt, linear),
  not tfidf_linear`; `gbdt needs tabular columns; the task has none` (twice). The planner
  recovered and ran valid proposals; the LLM evidence lines mentioning these refusals are
  accurate.
- **Full offline suite:** `.venv/Scripts/python.exe -m pytest` exit 0,
  `404 passed, 1 skipped in 1633.06s (0:27:13)`. No `FAILED`, no `ERROR`, no traceback. The
  single skip is the pre-existing sandbox-firewall test (rule not installed), not a new fault.
  The count is 404 (was 403) because of the cp1252 regression test added in `53ac86a`.
  Evidence: `runs/nightly-2026-11-19-s32/full_suite.log`.
- **Paid-call budget:** total official CNY 1.305021 (smoke 0.001274 + coupon 0.712459 +
  headlines 0.591288), platform bill CNY 0.32625475. Well inside ¥16 attempt / ¥18 task /
  ¥15 cost-stop. No paid-call error, no retry loop, no cap stop.
- **Pushes:** `a3bd7a7` (dev-log update before the long runs) pushed to `origin` (using the one-off
  `git -c credential.helper= -c credential.helper='!gh auth git-credential'` form) and `gpu2`
  with no failure. No push fault at the time of writing.

---

## Evidence index

| What | Path |
|---|---|
| Smoke log (both invocations) | `runs/nightly-2026-11-19-s32/llm_smoke.log` |
| Coupon live run + verify | `runs/nightly-2026-11-19-s32/live_coupon.log` |
| Headlines live run + verify | `runs/nightly-2026-11-19-s32/live_headlines.log` |
| Full pytest suite | `runs/nightly-2026-11-19-s32/full_suite.log` |
| Ablation evidence | `runs/ablation/s32/{ablation.md,ablation.json,runs.jsonl}` |
| Coupon ledger / report | `runs/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl`, `runs/run2_live_coupon/final/run_report.md`, `runs/run2_live_coupon/report/facts.json` |
| Headlines ledger / report | `runs/ledgers/headlines_ctr_clean/llm_calls.jsonl`, `runs/run2_live_headlines/final/run_report.md` |

`runs/` is gitignored. Evidence logs were deliberately not force-added to git.
