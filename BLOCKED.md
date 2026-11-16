# BLOCKED.md

Modules whose acceptance test failed three times. Each entry: date, module, what failed, last error (short), what is needed to unblock.

## 2026-11-16 — 1.8 tabular floor: coupon CV below the 75.8% ± 1 target (Gate 1)
- Tried (CV on train only, 10% holdout, 5 stratified folds): LightGBM native 73.91, ordinal 74.10, one-hot 74.54, one-hot tuned 74.63, native tuned 73.51/74.59, CatBoost depth 6 74.07, depth 8 74.50. All learners plateau at ~74.5.
- Diagnosis: the target assumes more training rows. Same model, 5-fold × 3 seeds, no holdout: train only 74.88 ± 0.21 (already inside the band), **train + val pooled 75.41 ± 0.25**.
- The data-split contract forbids fitting on val until the TA allows pooling (spec line 744), so the gap cannot be closed honestly now.
- Unblock: TA answer on pooling. If yes, implement `pool_val` in `make_folds` (val rows join the fold pool, the final refit uses them). If no, restate the Gate 1 coupon target as "within 1 point of 75.8 when trained on train only" (74.88 passes) and accept that the holdout costs ~0.3 points.
