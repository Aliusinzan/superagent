# BLOCKED.md

Modules whose acceptance test failed three times. Each entry: date, module, what failed, last error (short), what is needed to unblock.

## 2026-11-16 — 1.8 tabular floor: coupon CV below the 75.8% ± 1 target (Gate 1)
- Tried (CV on train only, 10% holdout, 5 stratified folds): LightGBM native 73.91, ordinal 74.10, one-hot 74.54, one-hot tuned 74.63, native tuned 73.51/74.59, CatBoost depth 6 74.07, depth 8 74.50. All learners plateau at ~74.5.
- Diagnosis: the target assumes more training rows. Same model, 5-fold × 3 seeds, no holdout: train only 74.88 ± 0.21 (already inside the band), **train + val pooled 75.41 ± 0.25**.
- The data-split contract forbids fitting on val until the TA allows pooling (spec line 744), so the gap cannot be closed honestly now.
- Unblock: TA answer on pooling. If yes, implement `pool_val` in `make_folds` (val rows join the fold pool, the final refit uses them). If no, restate the Gate 1 coupon target as "within 1 point of 75.8 when trained on train only" (74.88 passes) and accept that the holdout costs ~0.3 points.

## 2026-11-17 — 2.12 stacker: headlines stack CV below the "within 0.5 of 68.7%" target
- Module built and working (S10): stack of word-only, char-only and hand-feature (text statistics) pair models, admitted through the menu, gated against the floor, packaged, standalone `predict.py` byte-identical. Only the score target is missed.
- Result (grouped folds, 10% holdout): floor 67.15, stack 67.53 ± 0.51 (val 69.79 vs floor val 69.57). Members: word 64.73, char 66.23, hand 58.56. The gate rejects the stack against the floor (mean gain +0.37, lower bound -0.09), which is the correct verdict for that gain.
- Tried before the run (counted as the three attempts): word C 1/3, word 1-3 grams, char C 1/3, char 2-6, hand linear / linear quantile C 0.1 / gbdt difference / gbdt siamese, every combination with and without the floor. Best sensible stack 67.58; all eleven variants together 68.04. Still below 68.2.
- Diagnosis: the 68.7 (like the floor's 67.8) predates grouped folds and the holdout; our floor is already 0.65 below 67.8 for that reason. Under stratified folds the floor is 69.46 and the same stack 69.16, so the target does not come from stratified folds either. Its origin is unknown.
- Unblock: user decision. Either restate the target relative to the floor under grouped folds (e.g. "stack >= floor and the gate verdict logged"; currently +0.37), or keep it and let Tier 2B members (neural text, schema ops) close it.
- **2026-11-17 (session 17, P4): target reached by a Tier 2B member.** Ladder run under the same protocol (grouped folds, 10% holdout): frozen bge-small pair difference `pair_diff_embed` 69.91 (floor 67.15); ladder stack (floor + 4 rungs) **70.97 ± 0.49**, val 74.04, gate-confirmed, packaged, `verify ok`. Above 68.7. Entry kept until the user confirms closing it.

## 2026-11-17 — 2.6 feature ops: coupon hand-written ops below the "reproduce ~76.4% (LightGBM) / ~77.0% (CatBoost + driver key)" target
- Module built and working (S11): five typed ops fitted in-fold, admitted through the menu, packaged with a standalone byte-identical `predict.py`. Detector half of the acceptance (2.7) passes exactly: 8 ordinal columns, the three distance binaries merged, 43 conflicting groups.
- Three attempts under the run's protocol (stratified folds, 10% holdout, val never fitted): (1) floor LightGBM settings: floor 74.63 -> ordinals + coupon-to-venue lookup + 2 crosses 75.29 (74.93 with another op order: colsample 0.5 draws depend on column order, so the gain is about 1 SE), + driver entity_rate 75.32; (2) LightGBM 1500 trees at lr 0.01: floor 75.11 -> ops 75.13, + driver entity_rate 75.37; (3) CatBoost native depth 6, 1000 trees: floor 73.39 -> ops 74.70, + driver entity_key 74.11 (val 76.60). Val scores of the op arms: 75.7-76.7.
- Diagnosis (same as the Gate 1 coupon entry): the target assumes more training rows. 5-fold x 3 seeds, no holdout: train only floor 74.88 -> ops 75.19; **train + val pooled floor 75.41 -> ops 76.02 ± 0.07**, within 0.4 of 76.4. The ops' gain is real but modest (+0.3 to +0.7).
- Unblock: the same TA pooling answer (if yes, pooled ops ~76.0), or restate the target as "hand-written ops beat the floor under the run's protocol" (now +0.30 to +0.66; covered by `test_coupon_hand_ops_beat_the_floor`).
