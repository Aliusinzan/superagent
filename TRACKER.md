# TRACKER: LLM spend to date

Generated 2026-11-24 22:04 CST by `python scripts/spending_report.py` from every `llm_calls.jsonl` under `runs/` and `prices.yaml`. **Do not edit by hand.** This is the one canonical spend tracker (it replaces `SPENDING.md`).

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
| **All billed calls** | **2948** | **6,193,950** | **1,143,901** | **22.2003** | **11.1002** |

Platform bill = 50.0% of the official amount. Replays: 8 (cost 0). Failed calls with usage: 0.

### By model

| Model id sent | Official model | Official ¥/M in / out | Platform ¥/M in / out | Calls | In tokens | Out tokens | Official ¥ | Platform ¥ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Pro | deepseek-v4-pro | 4.5 / 13.5 | 2.25 / 6.75 | 431 | 2,747,344 | 191,061 | 14.9424 | 7.4712 |
| DeepSeek-V4.1-Flash | deepseek-flash | 1.0 / 4.0 | 0.5 / 2.0 | 2517 | 3,446,606 | 952,840 | 7.2580 | 3.6290 |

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
| 2026-11-20 16:57 | `runs/k2_s50/ledgers2/p02/llm_calls.jsonl` | codegen, codegen:repair | 4 | 5,750 | 7,594 | 0.0361 | 0.0181 |
| 2026-11-20 17:03 | `runs/k2_s50/ledgers3/p03/llm_calls.jsonl` | codegen, codegen_repair | 4 | 3,912 | 3,672 | 0.0186 | 0.0093 |
| 2026-11-20 17:04 | `runs/k2_s50/ledgers4/p04/llm_calls.jsonl` | codegen | 3 | 3,365 | 3,159 | 0.0160 | 0.0080 |
| 2026-11-20 17:06 | `runs/k2_s50/ledgers6/p06/llm_calls.jsonl` | codegen | 3 | 3,179 | 3,803 | 0.0184 | 0.0092 |
| 2026-11-20 17:08 | `runs/k2_s50/ledgers7/p07/llm_calls.jsonl` | codegen, codegen_repair | 4 | 13,694 | 5,398 | 0.0353 | 0.0176 |
| 2026-11-20 17:11 | `runs/k2_s50/ledgers8/p08/llm_calls.jsonl` | codegen, codegen_repair | 3 | 1,985 | 2,751 | 0.0130 | 0.0065 |
| 2026-11-20 17:13 | `runs/k9_s50/ledgers1/headlines_ctr_clean/llm_calls.jsonl` | rubric, rubric:repair, rubric_pilot, rubric_pilot:repair | 543 | 820,955 | 201,220 | 1.6350 | 0.8175 |
| 2026-11-20 18:45 | `runs/k9_s50/ledgers2/p08/llm_calls.jsonl` | rubric, rubric_pilot | 438 | 817,544 | 160,237 | 1.4693 | 0.7346 |
| 2026-11-20 19:59 | `runs/k9_s50/ledgers3/p03/llm_calls.jsonl` | rubric, rubric_pilot | 16 | 14,482 | 5,913 | 0.0457 | 0.0228 |
| 2026-11-20 20:15 | `runs/k9_s52_p03/ledgers1/p03/llm_calls.jsonl` | rubric, rubric_pilot | 899 | 823,631 | 328,905 | 2.1471 | 1.0735 |
| 2026-11-20 22:57 | `runs/k2_s53/ledgers2/p02/llm_calls.jsonl` | codegen | 3 | 2,498 | 3,156 | 0.0151 | 0.0076 |
| 2026-11-20 23:05 | `runs/k2_s53/ledgers3/p03/llm_calls.jsonl` | codegen, codegen:repair, codegen_repair | 6 | 8,231 | 8,877 | 0.0437 | 0.0219 |
| 2026-11-20 23:07 | `runs/k2_s53/ledgers4/p04/llm_calls.jsonl` | codegen, codegen_repair | 5 | 9,031 | 4,560 | 0.0273 | 0.0136 |
| 2026-11-20 23:09 | `runs/k2_s53/ledgers6/p06/llm_calls.jsonl` | codegen | 3 | 3,695 | 3,179 | 0.0164 | 0.0082 |
| 2026-11-20 23:11 | `runs/k2_s53/ledgers7/p07/llm_calls.jsonl` | codegen | 3 | 9,671 | 3,074 | 0.0220 | 0.0110 |
| 2026-11-20 23:14 | `runs/k2_s53/ledgers8/p08/llm_calls.jsonl` | codegen | 2 | 1,297 | 2,084 | 0.0096 | 0.0048 |
| 2026-11-21 02:40 | `runs/k2_s55/ledgers2/p02/llm_calls.jsonl` | codegen | 3 | 2,840 | 2,279 | 0.0120 | 0.0060 |
| 2026-11-21 02:47 | `runs/k2_s55/ledgers3/p03/llm_calls.jsonl` | codegen | 2 | 1,531 | 2,161 | 0.0102 | 0.0051 |
| 2026-11-21 02:48 | `runs/k2_s55/ledgers4/p04/llm_calls.jsonl` | codegen | 3 | 4,223 | 2,692 | 0.0150 | 0.0075 |
| 2026-11-21 02:49 | `runs/k2_s55/ledgers6/p06/llm_calls.jsonl` | codegen | 3 | 4,037 | 2,606 | 0.0145 | 0.0072 |
| 2026-11-21 02:58 | `runs/k2_s55/ledgers7/p07/llm_calls.jsonl` | codegen | 3 | 10,013 | 2,838 | 0.0214 | 0.0107 |
| 2026-11-21 03:01 | `runs/k2_s55/ledgers8/p08/llm_calls.jsonl` | codegen | 2 | 1,525 | 2,712 | 0.0124 | 0.0062 |
| 2026-11-24 16:57 | `runs/gate2_s70/ledgers/t-9149894c65040e8c/llm_calls.jsonl` | analyst, analyst:repair, parse_check, planner, report, schema | 22 | 108,907 | 17,080 | 0.6775 | 0.3388 |
| 2026-11-24 17:07 | `runs/gate2_s70/ledgers/t-ec8998cd3b6dd4d0/llm_calls.jsonl` | analyst, parse_check, planner, report | 41 | 285,721 | 13,807 | 1.4494 | 0.7247 |
| 2026-11-24 17:51 | `runs/cmp_s70/base/ledgers/t-9149894c65040e8c/llm_calls.jsonl` | analyst, parse_check, planner, report, schema | 21 | 112,613 | 12,400 | 0.6573 | 0.3286 |
| 2026-11-24 18:01 | `runs/cmp_s70/ext/ledgers/t-9149894c65040e8c/llm_calls.jsonl` | analyst, parse_check, planner, report, schema | 37 | 200,087 | 21,917 | 1.1734 | 0.5867 |
| 2026-11-24 18:15 | `runs/cmp_s70/base/ledgers/t-ec8998cd3b6dd4d0/llm_calls.jsonl` | analyst, parse_check, planner, report | 45 | 320,232 | 14,593 | 1.6150 | 0.8075 |
| 2026-11-24 18:32 | `runs/cmp_s70/ext/ledgers/t-ec8998cd3b6dd4d0/llm_calls.jsonl` | analyst, parse_check, planner, report, rubric, rubric_pilot, rubric_pilot:repair | 65 | 335,786 | 20,437 | 1.5988 | 0.7994 |
| 2026-11-24 19:02 | `runs/cmp_s70/ext10/ledgers/t-ec8998cd3b6dd4d0/llm_calls.jsonl` | analyst, parse_check, planner, report, rubric, rubric_pilot, rubric_pilot:repair | 57 | 272,739 | 17,683 | 1.2833 | 0.6416 |
| 2026-11-24 19:35 | `runs/cmp_s70/rubric/ledgers/t-ec8998cd3b6dd4d0/llm_calls.jsonl` | analyst, parse_check, planner, report, rubric, rubric:repair, rubric_pilot, rubric_pilot:repair | 530 | 952,104 | 174,136 | 2.4466 | 1.2233 |
| **TOTAL** | | | **2948** | **6,193,950** | **1,143,901** | **22.2003** | **11.1002** |

## Not billed (stub or test clients, excluded from the totals)

None.

## Checks

- `runs/llm_smoke/deepseek/ledger/llm_calls.jsonl`: official restated 0.0013 (as recorded at call time) -> 0.0006 (current prices.yaml).
- `runs/llm_smoke/custom/ledger/llm_calls.jsonl`: official restated 0.0013 (as recorded at call time) -> 0.0006 (current prices.yaml).
- `runs/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl`: official restated 0.7125 (as recorded at call time) -> 0.3562 (current prices.yaml).
- `runs/ledgers/headlines_ctr_clean/llm_calls.jsonl`: official restated 0.5913 (as recorded at call time) -> 0.2956 (current prices.yaml).
- Recorded at call time, all billed ledgers: official 22.8535, platform 11.1002.

## Open paid items (not yet run)

- Done s50 (2026-11-20, user cap CNY 8 official for both): K2 codegen count (`runs/k2_s50`, CNY 0.1374) and K9 rubric check (`runs/k9_s50`, CNY 3.1500; p03 stopped after its pilot by the check's CNY 4.76 cap).
- Not counted: `runs/k9_s50_p03` (s50 p03 rerun, 20:03): the process died before its first call settled; one unsettled `pro` reservation of CNY 0.0376 with no reported usage (TA rule: no usage, not counted). No extra spend approved for it.
- Done s52 (2026-11-20, user-approved CNY 3.0 cap, p03 only, `--budget-min 1000`): K9 on p03 (`runs/k9_s52_p03`, CNY 2.1471, confirmed +1.15 pts). K9 + K2 total CNY 5.4345 official, under the CNY 8 cap.
- Done s53 (2026-11-20, user-approved CNY 1.5 cap): K2 live rerun on s51's fixes (`runs/k2_s53`, CNY 0.1341, FAIL 28.6%). K9 + K2 + K7 total CNY 5.7497 official, under the CNY 8 cap.
- Done s55 (2026-11-21, user-approved CNY 1.5 cap, one run): K2 live confirmation of s54's fixes (`runs/k2_s55`, CNY 0.0853, PASS 0/16 = 0%). K9 + K2 + K7 total CNY 5.8350 official, under the CNY 8 cap.
- Done s70 (2026-11-24, user-approved CNY 5 total cap = CNY 2.5 per task via SA_CNY_CAP_TASK/ATTEMPT, on gpu2): Gate 2 hybrid+ on coupon + headlines (`runs/gate2_s70`, `--budget-min 60`): coupon CNY 0.6775 (s01 gbdt CV 76.16 vs floor 75.51), headlines CNY 1.4494 (p11 stack CV 73.54 vs floor 68.17); total CNY 2.1269 official, 0 failed calls, under the cap.
- Done s70 (2026-11-24, user-approved CNY 20 cap, on gpu2): 'spend more' comparison (`runs/cmp_s70`, hybrid+ `--budget-min 120`): base = config.yaml (cap 2.5/task) vs ext = rubric on + planner.max_rejections 8 + codegen_max 6 (cap 6/task), plus ext headlines at cap 10; 5 runs, CNY 6.3278 official, 0 failed calls. Result: no gain from ext (rubric never ran: cost share at cap 6, time share at 120 min; codegen never used).
- Done s70 (2026-11-24, same CNY 20 approval): rubric-only headlines run (`runs/cmp_s70/rubric`, config.yaml + rubric.enabled, `--budget-min 720`, cap 10): full annotation ran (8,941 items, 94 min); rubric hypothesis confirmed only over the floor (r02 68.31 vs 68.17); final p06 finetune_text CV 73.00 (base 73.69); CNY 2.4466 official; 2 failed calls without usage (CNY 0); test-row hold CNY 1.2182 released unspent. Comparison total CNY 8.7744 of the CNY 20 cap.
- Still deferred until the user gives a go-ahead: Gate 2 practice-set runs, K4, final-run evidence on the released and unseen tasks. Their ledgers appear here once run.
