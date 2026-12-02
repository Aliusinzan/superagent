# BLOCKED.md

Modules whose acceptance test failed three times. Each entry: date, module, what failed, last error (short), what is needed to unblock.

## 2026-11-16 — 1.8 tabular floor: coupon CV below the 75.8% ± 1 target (Gate 1)
- Tried (CV on train only, 10% holdout, 5 stratified folds): LightGBM native 73.91, ordinal 74.10, one-hot 74.54, one-hot tuned 74.63, native tuned 73.51/74.59, CatBoost depth 6 74.07, depth 8 74.50. All learners plateau at ~74.5.
- Diagnosis: the target assumes more training rows. Same model, 5-fold × 3 seeds, no holdout: train only 74.88 ± 0.21 (already inside the band), **train + val pooled 75.41 ± 0.25**.
- The data-split contract forbids fitting on val until the TA allows pooling (spec line 744), so the gap cannot be closed honestly now.
- Unblock: TA answer on pooling. If yes, implement `pool_val` in `make_folds` (val rows join the fold pool, the final refit uses them). If no, restate the Gate 1 coupon target as "within 1 point of 75.8 when trained on train only" (74.88 passes) and accept that the holdout costs ~0.3 points.

## 2026-11-17 — 2.6 feature ops: coupon hand-written ops below the "reproduce ~76.4% (LightGBM) / ~77.0% (CatBoost + driver key)" target
- Module built and working (S11): five typed ops fitted in-fold, admitted through the menu, packaged with a standalone byte-identical `predict.py`. Detector half of the acceptance (2.7) passes exactly: 8 ordinal columns, the three distance binaries merged, 43 conflicting groups.
- Three attempts under the run's protocol (stratified folds, 10% holdout, val never fitted): (1) floor LightGBM settings: floor 74.63 -> ordinals + coupon-to-venue lookup + 2 crosses 75.29 (74.93 with another op order: colsample 0.5 draws depend on column order, so the gain is about 1 SE), + driver entity_rate 75.32; (2) LightGBM 1500 trees at lr 0.01: floor 75.11 -> ops 75.13, + driver entity_rate 75.37; (3) CatBoost native depth 6, 1000 trees: floor 73.39 -> ops 74.70, + driver entity_key 74.11 (val 76.60). Val scores of the op arms: 75.7-76.7.
- Diagnosis (same as the Gate 1 coupon entry): the target assumes more training rows. 5-fold x 3 seeds, no holdout: train only floor 74.88 -> ops 75.19; **train + val pooled floor 75.41 -> ops 76.02 ± 0.07**, within 0.4 of 76.4. The ops' gain is real but modest (+0.3 to +0.7).
- Unblock: the same TA pooling answer (if yes, pooled ops ~76.0), or restate the target as "hand-written ops beat the floor under the run's protocol" (now +0.30 to +0.66; covered by `test_coupon_hand_ops_beat_the_floor`).

## 2026-11-19 — both coupon entries above: UNBLOCKED
- TA (Chengwei, email 2026-11-19): train and validation may be pooled for cross-validation and the final refit; the test set only for final evaluation. Path: P1 `pool_val` in `make_folds`, then rerun the coupon floor (expect ~75.4) and ops (expect ~76.0). Entries stay until the reruns meet or the targets are formally restated.

## 2026-11-19 — P1 `pool_val` built (session 38): reruns
- Gate 1 coupon floor: **MET.** Pooled run protocol (holdout carved from train + val, 5 stratified folds): floor CV **75.51 ± 0.44** end to end (`superagent run --strategy floor`, verify ok); seeds 42/43/44 75.51/75.31/75.07. Inside 75.8 ± 1. First entry closed.
- 2.6 coupon hand ops: **still open.** Same protocol, seeds 42/43/44: ops 75.94/76.00/75.61 (mean 75.85), +0.43 to +0.69 over the floor; ~0.55 below ~76.4 (pooled without a holdout was 76.02: the 10% holdout costs ~0.2). Options for the user: accept "ops beat the floor under the run's protocol" (true on all 3 seeds; `test_coupon_pooled_floor_and_ops`) as the restated target, or keep it open for the planner's runs.

## 2026-11-21 — 2.6 coupon hand ops: CLOSED by formal user restatement (session 58)
- User decision 2026-11-21: the target is restated as **"hand-written ops beat the floor under the run's protocol"**. Met on all three seeds: ops 75.94/76.00/75.61 vs floor 75.51/75.31/75.07 (+0.43/+0.69/+0.54), pinned by `test_coupon_pooled_floor_and_ops`. The planner then beat the hand ops on its own evidence (`match_lookup` gbdt CV 76.13, s44b) — the floor -> ops -> planner trajectory is the report's autonomy exhibit.
- Why restating is safe: the grading rubric (received 2026-11-21, `docs/Final Project Grading Rubric.md`) scores performance by **rank among groups** (top 25% 4 pts ... bottom 1.5), never against an absolute number; ~76.4 was a spec-side calibration from a time before the row budget was known. No open targets remain in `PLAN.md`.
