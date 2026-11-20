# TRACKER: LLM spend to date

Generated 2026-11-20 15:43 CST by `python scripts/spending_report.py` from every `llm_calls.jsonl` under `runs/` and `prices.yaml`. **Do not edit by hand.** This is the one canonical spend tracker (it replaces `SPENDING.md`).

## How to regenerate (after every run)

1. On the main device (the ledgers live in the gitignored `runs/`), after the run exits: `.venv\Scripts\python scripts\spending_report.py`
2. Check the totals below against the run's own `costs` output; a mismatch line under "Checks" means a ledger or `prices.yaml` changed.
3. Log the new totals in `DEVELOPMENT.md` and commit `TRACKER.md` with that run's results; push to `origin` and `gpu2`.
4. A ledger outside `runs/` (another clone or worktree): `--runs <dir>`.

## Accounting basis

- **Official (course basis)**: `prices.yaml` `official:`, vendor list prices as of **2026-10-21** (TA Chengwei, 2026-11-16: official vendor prices, not platform prices). DeepSeek at the official **off-peak** price whatever the call time (TA, 2026-11-19). Cache hits are charged at the full uncached input price; no promotions or free credits. Reasoning is off, so output tokens are the API-reported completion tokens. The ¥18 task / ¥16 attempt caps and the governor use only these prices.
- **Platform bill**: `prices.yaml` `platform:`, what the HKUST(GZ) AIGC platform charges (http://docs.hpc.hkust-gz.edu.cn/en/docs/aigc/api-model-list/). Logged per call as `platform_cost_cny`; never used for the caps.
- Both columns are **recomputed from each call's token counts** with the current `prices.yaml`, so calls logged before the 2026-11-19 off-peak switch (priced then at the standard rate) are restated on today's basis. The ledger's own recorded figures are kept under "Checks".
- A call counts once, at its final state: `ok`, or `failed` with reported usage (TA: retries and failed calls with usage count). A failed call with no usage costs 0. Replays from the cache cost 0. No ledger reports cached tokens (column omitted; they would be charged as uncached input anyway).
- Budget scope (TA, 2026-11-19): RMB 20 applies to the final evaluation run of each task. **Everything below is development / gate / ablation spend and does not count toward any task's RMB 20.**

## Totals

| | Calls | Input tokens | Output tokens | Official ¥ (course) | Platform ¥ (billed) |
|---|---:|---:|---:|---:|---:|
| **All billed calls** | **175** | **1,038,672** | **88,978** | **5.6451** | **2.8226** |

Platform bill = 50.0% of the official amount. Replays: 8 (cost 0). Failed calls with usage: 0.

### By model

| Model id sent | Official model | Official ¥/M in / out | Platform ¥/M in / out | Calls | In tokens | Out tokens | Official ¥ | Platform ¥ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Pro | deepseek-v4-pro | 4.5 / 13.5 | 2.25 / 6.75 | 162 | 998,318 | 79,625 | 5.5674 | 2.7837 |
| DeepSeek-V4.1-Flash | deepseek-flash | 1.0 / 4.0 | 0.5 / 2.0 | 13 | 40,354 | 9,353 | 0.0778 | 0.0389 |

## Per ledger (one row per run ledger, oldest first)

| First call (CST) | Ledger | Purposes | Calls | In tokens | Out tokens | Official ¥ | Platform ¥ |
|---|---|---|---:|---:|---:|---:|---:|
| 2026-11-18 18:34 | `runs/llm_smoke/deepseek/ledger/llm_calls.jsonl` | smoke | 2 (+6 replays) | 105 | 40 | 0.0006 | 0.0003 |
| 2026-11-19 11:58 | `runs/llm_smoke/custom/ledger/llm_calls.jsonl` | smoke | 2 (+2 replays) | 105 | 40 | 0.0006 | 0.0003 |
| 2026-11-19 11:59 | `runs/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl` | analyst, analyst:repair, planner, report | 11 | 60,043 | 10,176 | 0.3562 | 0.1781 |
| 2026-11-19 12:05 | `runs/ledgers/headlines_ctr_clean/llm_calls.jsonl` | analyst, planner, report | 10 | 56,313 | 3,847 | 0.2956 | 0.1478 |
| 2026-11-19 22:18 | `runs/gate2a_s42/ledgers/headlines_ctr_clean/llm_calls.jsonl` | analyst, planner, report | 16 | 99,894 | 4,843 | 0.5062 | 0.2531 |
| 2026-11-19 22:18 | `runs/gate2a_s42/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl` | analyst, analyst:repair, planner, report | 21 | 132,797 | 17,033 | 0.7728 | 0.3864 |
| 2026-11-20 01:26 | `runs/gate2a_s44/ledgers/headlines_ctr_clean/llm_calls.jsonl` | analyst, planner, report | 26 | 172,578 | 8,293 | 0.8728 | 0.4364 |
| 2026-11-20 01:26 | `runs/gate2a_s44/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl` | analyst, analyst:repair, planner, report | 19 | 89,807 | 14,943 | 0.5529 | 0.2765 |
| 2026-11-20 02:22 | `runs/gate2a_s44b/ledgers/headlines_ctr_clean/llm_calls.jsonl` | analyst, planner, report | 40 | 287,359 | 13,308 | 1.4509 | 0.7255 |
| 2026-11-20 02:22 | `runs/gate2a_s44b/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl` | analyst, planner, report | 22 | 112,912 | 11,963 | 0.6553 | 0.3277 |
| 2026-11-20 15:31 | `runs/k7_s49/ledgers1/in_vehicle_coupon_recommendation/llm_calls.jsonl` | schema | 2 | 8,932 | 1,475 | 0.0601 | 0.0301 |
| 2026-11-20 15:35 | `runs/k7_s49/ledgers2/in_vehicle_coupon_recommendation/llm_calls.jsonl` | schema | 2 | 8,901 | 1,470 | 0.0599 | 0.0299 |
| 2026-11-20 15:39 | `runs/k7_s49/ledgers3/in_vehicle_coupon_recommendation/llm_calls.jsonl` | schema | 2 | 8,926 | 1,547 | 0.0611 | 0.0305 |
| **TOTAL** | | | **175** | **1,038,672** | **88,978** | **5.6451** | **2.8226** |

## Not billed (stub or test clients, excluded from the totals)

| First call (CST) | Ledger | Calls | Model ids |
|---|---|---:|---|
| 2026-11-17 18:20 | `runs/faults_s21/case11/ledgers/task/llm_calls.jsonl` | 6 | fault-flash, fault-pro |
| 2026-11-17 12:10 | `runs/s12_acceptance/task_ledger/llm_calls.jsonl` | 4 | test-pro |

## Checks

- `runs/llm_smoke/deepseek/ledger/llm_calls.jsonl`: official restated 0.0013 (as recorded at call time) -> 0.0006 (current prices.yaml).
- `runs/llm_smoke/custom/ledger/llm_calls.jsonl`: official restated 0.0013 (as recorded at call time) -> 0.0006 (current prices.yaml).
- `runs/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl`: official restated 0.7125 (as recorded at call time) -> 0.3562 (current prices.yaml).
- `runs/ledgers/headlines_ctr_clean/llm_calls.jsonl`: official restated 0.5913 (as recorded at call time) -> 0.2956 (current prices.yaml).
- Recorded at call time, all billed ledgers: official 6.2983, platform 2.8226.

## Open paid items (not yet run)

- K9 rubric check (4.5), K2 codegen count (Gate 3), final-run evidence on the released and unseen tasks: deferred until the user gives a go-ahead. Their ledgers appear here once run.
