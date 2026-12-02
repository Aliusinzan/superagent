# Run report: in_vehicle_coupon_recommendation

Generated 2026-12-02 00:57:44 by SuperAgent.

## Task
- Modality: tabular; target `label`; 2 classes; metric `accuracy`
- Rows: {'train': 8117, 'val': 2030, 'test': 2537}; features: 21
- Warnings: none

## Validation design
- Scheme: stratified (val shares 0.0365 of full rows with train; no recurring entity that is unseen in val: stratified random folds); 5 folds; holdout rows 1015; val pooled: True
- Notes: none

## Experiments
| id | family | status | CV mean | SE | train→val | minutes |
|---|---|---|---|---|---|---|
| b01 | gbdt | ok | 0.7607 | 0.0045 | nan | 2.481 |
| b02 | gbdt | ok | 0.7636 | 0.0035 | nan | 0.299 |
| b03 | stack | ok | 0.7657 | 0.0045 | nan | 0.003 |
| floor | gbdt | ok | 0.7551 | 0.0044 | nan | 0.131 |
| p01 | stack | ok | 0.7657 | 0.0032 | nan | 0.002 |
| p02 | gbdt | ok | 0.7526 | 0.0038 | nan | 0.304 |
| p03 | gbdt | ok | 0.7493 | 0.0042 | nan | 0.372 |
| p04 | gbdt | ok | 0.7564 | 0.0062 | nan | 0.356 |
| p05 | gbdt | ok | 0.7532 | 0.0036 | nan | 0.404 |
| p06 | stack | ok | 0.7698 | 0.0044 | nan | 0.002 |
| p07 | stack | ok | 0.7702 | 0.0046 | nan | 0.002 |
| p08 | gbdt | ok | 0.7505 | 0.0049 | nan | 0.304 |
| p09 | gbdt | ok | 0.7562 | 0.0048 | nan | 0.386 |
| p10 | stack | ok | 0.7672 | 0.0044 | nan | 0.002 |
| p100 | linear | ok | 0.6666 | 0.0043 | nan | 0.087 |
| p101 | gbdt | ok | 0.7508 | 0.0047 | nan | 0.451 |
| p102 | gbdt | ok | 0.7539 | 0.0045 | nan | 0.567 |
| p103 | stack | ok | 0.7693 | 0.0041 | nan | 0.002 |
| p104 | gbdt | ok | 0.7514 | 0.0060 | nan | 1.389 |
| p105 | gbdt | ok | 0.7493 | 0.0027 | nan | 0.197 |
| p106 | linear | ok | 0.6950 | 0.0020 | nan | 0.236 |
| p107 | gbdt | ok | 0.7490 | 0.0060 | nan | 0.569 |
| p108 | gbdt | ok | 0.7474 | 0.0046 | nan | 0.245 |
| p109 | gbdt | ok | 0.7550 | 0.0052 | nan | 0.195 |
| p11 | stack | ok | 0.7675 | 0.0040 | nan | 0.002 |
| p110 | gbdt | ok | 0.7444 | 0.0023 | nan | 0.165 |
| p111 | gbdt | ok | 0.7499 | 0.0039 | nan | 0.266 |
| p112 | gbdt | ok | 0.7543 | 0.0044 | nan | 0.346 |
| p113 | stack | ok | 0.7695 | 0.0042 | nan | 0.002 |
| p114 | gbdt | ok | 0.7481 | 0.0024 | nan | 0.39 |
| p115 | gbdt | ok | 0.7568 | 0.0058 | nan | 0.879 |
| p116 | gbdt | ok | 0.7522 | 0.0030 | nan | 0.186 |
| p117 | gbdt | ok | 0.7576 | 0.0044 | nan | 0.396 |
| p118 | gbdt | ok | 0.7562 | 0.0045 | nan | 0.329 |
| p119 | gbdt | ok | 0.7548 | 0.0034 | nan | 0.324 |
| p12 | gbdt | ok | 0.7541 | 0.0044 | nan | 0.342 |
| p120 | gbdt | ok | 0.7536 | 0.0052 | nan | 0.558 |
| p121 | linear | ok | 0.6945 | 0.0024 | nan | 0.345 |
| p122 | gbdt | ok | 0.7547 | 0.0049 | nan | 0.447 |
| p123 | gbdt | ok | 0.7498 | 0.0059 | nan | 0.627 |
| p124 | gbdt | ok | 0.7528 | 0.0060 | nan | 1.31 |
| p125 | gbdt | ok | 0.7490 | 0.0058 | nan | 3.602 |
| p126 | linear | ok | 0.6685 | 0.0045 | nan | 0.43 |
| p127 | gbdt | ok | 0.7549 | 0.0031 | nan | 1.261 |
| p128 | gbdt | ok | 0.7530 | 0.0052 | nan | 0.73 |
| p129 | gbdt | ok | 0.7514 | 0.0061 | nan | 1.045 |
| p13 | gbdt | ok | 0.7571 | 0.0041 | nan | 0.35 |
| p130 | gbdt | ok | 0.7420 | 0.0041 | nan | 1.243 |
| p131 | gbdt | ok | 0.7523 | 0.0052 | nan | 1.011 |
| p132 | gbdt | ok | 0.7559 | 0.0034 | nan | 0.616 |
| p133 | linear | ok | 0.6843 | 0.0068 | nan | 0.39 |
| p134 | gbdt | ok | 0.7556 | 0.0044 | nan | 0.576 |
| p135 | gbdt | ok | 0.7505 | 0.0042 | nan | 0.401 |
| p136 | gbdt | ok | 0.7548 | 0.0042 | nan | 0.402 |
| p137 | gbdt | ok | 0.7608 | 0.0051 | nan | 0.324 |
| p138 | linear | ok | 0.6681 | 0.0042 | nan | 0.451 |
| p139 | gbdt | ok | 0.7550 | 0.0034 | nan | 0.228 |
| p14 | gbdt | ok | 0.7545 | 0.0040 | nan | 0.288 |
| p140 | gbdt | ok | 0.7551 | 0.0054 | nan | 0.309 |
| p141 | gbdt | ok | 0.7564 | 0.0045 | nan | 0.37 |
| p142 | gbdt | ok | 0.7595 | 0.0033 | nan | 0.218 |
| p143 | linear | ok | 0.6694 | 0.0039 | nan | 0.334 |
| p144 | linear | ok | 0.6660 | 0.0044 | nan | 0.364 |
| p145 | gbdt | ok | 0.7564 | 0.0034 | nan | 0.515 |
| p146 | gbdt | ok | 0.7525 | 0.0048 | nan | 0.449 |
| p147 | gbdt | ok | 0.7577 | 0.0047 | nan | 0.349 |
| p148 | gbdt | ok | 0.7560 | 0.0039 | nan | 0.393 |
| p149 | gbdt | ok | 0.7454 | 0.0039 | nan | 0.366 |
| p15 | stack | ok | 0.7702 | 0.0042 | nan | 0.002 |
| p150 | gbdt | ok | 0.7570 | 0.0048 | nan | 0.663 |
| p151 | gbdt | ok | 0.7554 | 0.0033 | nan | 0.426 |
| p152 | gbdt | ok | 0.7604 | 0.0040 | nan | 0.764 |
| p153 | linear | ok | 0.6959 | 0.0041 | nan | 0.44 |
| p154 | gbdt | ok | 0.7559 | 0.0041 | nan | 0.41 |
| p155 | gbdt | ok | 0.7565 | 0.0053 | nan | 0.375 |
| p156 | gbdt | ok | 0.7474 | 0.0058 | nan | 0.727 |
| p157 | stack | ok | 0.7682 | 0.0046 | nan | 0.002 |
| p158 | stack | ok | 0.7689 | 0.0048 | nan | 0.002 |
| p159 | gbdt | ok | 0.7585 | 0.0077 | nan | 1.621 |
| p16 | gbdt | ok | 0.7496 | 0.0038 | nan | 0.308 |
| p160 | gbdt | ok | 0.7543 | 0.0031 | nan | 0.213 |
| p161 | gbdt | ok | 0.7474 | 0.0056 | nan | 0.272 |
| p162 | stack | ok | 0.7688 | 0.0047 | nan | 0.002 |
| p163 | gbdt | ok | 0.7548 | 0.0050 | nan | 2.436 |
| p164 | gbdt | ok | 0.7538 | 0.0046 | nan | 0.861 |
| p165 | gbdt | ok | 0.7292 | 0.0022 | nan | 0.13 |
| p166 | gbdt | ok | 0.7467 | 0.0041 | nan | 1.037 |
| p167 | stack | ok | 0.7682 | 0.0046 | nan | 0.002 |
| p168 | gbdt | ok | 0.7514 | 0.0047 | nan | 0.92 |
| p169 | gbdt | ok | 0.7455 | 0.0026 | nan | 0.883 |
| p17 | stack | ok | 0.7696 | 0.0044 | nan | 0.002 |
| p170 | gbdt | ok | 0.7523 | 0.0040 | nan | 0.937 |
| p171 | gbdt | ok | 0.7484 | 0.0046 | nan | 0.786 |
| p172 | gbdt | ok | 0.7480 | 0.0028 | nan | 1.486 |
| p173 | gbdt | ok | 0.7543 | 0.0031 | nan | 1.588 |
| p174 | gbdt | ok | 0.7499 | 0.0030 | nan | 1.819 |
| p175 | gbdt | ok | 0.7388 | 0.0021 | nan | 0.291 |
| p176 | gbdt | ok | 0.7507 | 0.0019 | nan | 0.327 |
| p177 | gbdt | ok | 0.7561 | 0.0041 | nan | 2.088 |
| p178 | stack | ok | 0.7704 | 0.0040 | nan | 0.003 |
| p179 | stack | ok | 0.7682 | 0.0046 | nan | 0.002 |
| p18 | gbdt | ok | 0.7550 | 0.0025 | nan | 0.325 |
| p180 | gbdt | ok | 0.7437 | 0.0039 | nan | 0.497 |
| p19 | gbdt | ok | 0.7549 | 0.0057 | nan | 0.218 |
| p20 | gbdt | ok | 0.7546 | 0.0044 | nan | 0.186 |
| p21 | gbdt | ok | 0.7550 | 0.0044 | nan | 0.404 |
| p22 | stack | ok | 0.7702 | 0.0042 | nan | 0.002 |
| p23 | gbdt | ok | 0.7592 | 0.0040 | nan | 0.192 |
| p24 | gbdt | ok | 0.7584 | 0.0038 | nan | 0.237 |
| p25 | stack | ok | 0.7696 | 0.0044 | nan | 0.002 |
| p26 | gbdt | ok | 0.7559 | 0.0047 | nan | 0.218 |
| p27 | gbdt | ok | 0.7527 | 0.0040 | nan | 0.329 |
| p28 | gbdt | ok | 0.7561 | 0.0042 | nan | 0.167 |
| p29 | gbdt | ok | 0.7551 | 0.0045 | nan | 0.174 |
| p30 | gbdt | ok | 0.7594 | 0.0046 | nan | 0.45 |
| p31 | gbdt | ok | 0.7582 | 0.0050 | nan | 0.362 |
| p32 | gbdt | ok | 0.7578 | 0.0046 | nan | 0.373 |
| p33 | gbdt | ok | 0.7566 | 0.0046 | nan | 0.374 |
| p34 | stack | ok | 0.7692 | 0.0041 | nan | 0.002 |
| p35 | gbdt | ok | 0.7550 | 0.0029 | nan | 0.536 |
| p36 | gbdt | ok | 0.7558 | 0.0041 | nan | 0.238 |
| p37 | gbdt | ok | 0.7544 | 0.0032 | nan | 0.168 |
| p38 | gbdt | ok | 0.7588 | 0.0050 | nan | 0.36 |
| p39 | gbdt | ok | 0.7564 | 0.0039 | nan | 0.426 |
| p40 | stack | ok | 0.7697 | 0.0041 | nan | 0.002 |
| p41 | gbdt | ok | 0.7482 | 0.0038 | nan | 0.192 |
| p42 | gbdt | ok | 0.7511 | 0.0049 | nan | 0.401 |
| p43 | gbdt | ok | 0.7596 | 0.0052 | nan | 0.614 |
| p44 | gbdt | ok | 0.7467 | 0.0036 | nan | 0.419 |
| p45 | gbdt | ok | 0.7530 | 0.0047 | nan | 0.938 |
| p46 | gbdt | ok | 0.7592 | 0.0061 | nan | 0.447 |
| p47 | gbdt | ok | 0.7585 | 0.0061 | nan | 0.527 |
| p48 | stack | ok | 0.7697 | 0.0041 | nan | 0.002 |
| p49 | gbdt | ok | 0.7547 | 0.0034 | nan | 0.782 |
| p50 | stack | ok | 0.7697 | 0.0041 | nan | 0.002 |
| p51 | gbdt | ok | 0.7458 | 0.0026 | nan | 0.228 |
| p52 | gbdt | ok | 0.7518 | 0.0046 | nan | 0.294 |
| p53 | stack | failed:error | nan | nan | nan | 0.0 |
| p54 | gbdt | ok | 0.7492 | 0.0063 | nan | 0.396 |
| p55 | stack | ok | 0.7650 | 0.0037 | nan | 0.002 |
| p56 | gbdt | ok | 0.7527 | 0.0053 | nan | 0.366 |
| p57 | gbdt | ok | 0.7543 | 0.0036 | nan | 0.212 |
| p58 | stack | ok | 0.7688 | 0.0040 | nan | 0.002 |
| p59 | gbdt | ok | 0.7472 | 0.0035 | nan | 0.345 |
| p60 | stack | ok | 0.7695 | 0.0042 | nan | 0.002 |
| p61 | stack | ok | 0.7704 | 0.0040 | nan | 0.002 |
| p62 | stack | ok | 0.7700 | 0.0044 | nan | 0.002 |
| p63 | stack | ok | 0.7696 | 0.0040 | nan | 0.002 |
| p64 | gbdt | ok | 0.7562 | 0.0064 | nan | 0.668 |
| p65 | stack | ok | 0.7704 | 0.0040 | nan | 0.002 |
| p66 | gbdt | ok | 0.7568 | 0.0054 | nan | 0.413 |
| p67 | gbdt | ok | 0.7483 | 0.0054 | nan | 0.438 |
| p68 | gbdt | ok | 0.7555 | 0.0043 | nan | 0.381 |
| p69 | stack | ok | 0.7695 | 0.0042 | nan | 0.002 |
| p70 | stack | ok | 0.7704 | 0.0040 | nan | 0.002 |
| p71 | gbdt | ok | 0.7528 | 0.0047 | nan | 0.439 |
| p72 | gbdt | ok | 0.7541 | 0.0059 | nan | 0.401 |
| p73 | gbdt | ok | 0.7571 | 0.0045 | nan | 0.439 |
| p74 | gbdt | ok | 0.7533 | 0.0035 | nan | 0.428 |
| p75 | stack | ok | 0.7695 | 0.0042 | nan | 0.002 |
| p76 | stack | ok | 0.7695 | 0.0042 | nan | 0.002 |
| p77 | stack | ok | 0.7704 | 0.0040 | nan | 0.002 |
| p78 | gbdt | ok | 0.7603 | 0.0056 | nan | 0.667 |
| p79 | gbdt | ok | 0.7393 | 0.0051 | nan | 0.407 |
| p80 | linear | ok | 0.6959 | 0.0018 | nan | 0.319 |
| p81 | stack | ok | 0.7675 | 0.0047 | nan | 0.002 |
| p82 | gbdt | ok | 0.7350 | 0.0049 | nan | 0.347 |
| p83 | gbdt | ok | 0.7548 | 0.0032 | nan | 0.41 |
| p84 | stack | ok | 0.7693 | 0.0041 | nan | 0.002 |
| p85 | gbdt | ok | 0.7397 | 0.0031 | nan | 0.379 |
| p86 | gbdt | ok | 0.7196 | 0.0030 | nan | 0.103 |
| p87 | gbdt | ok | 0.7532 | 0.0035 | nan | 0.206 |
| p88 | gbdt | ok | 0.7492 | 0.0054 | nan | 0.576 |
| p89 | gbdt | ok | 0.7557 | 0.0052 | nan | 0.751 |
| p90 | gbdt | ok | 0.7554 | 0.0046 | nan | 0.335 |
| p91 | linear | ok | 0.6654 | 0.0021 | nan | 0.299 |
| p92 | stack | failed:error | nan | nan | nan | 0.0 |
| p93 | gbdt | ok | 0.7516 | 0.0063 | nan | 0.72 |
| p94 | gbdt | ok | 0.7571 | 0.0048 | nan | 0.353 |
| p95 | gbdt | ok | 0.7489 | 0.0056 | nan | 0.419 |
| p96 | linear | ok | 0.6691 | 0.0039 | nan | 0.344 |
| p97 | gbdt | ok | 0.7547 | 0.0039 | nan | 0.398 |
| p98 | gbdt | ok | 0.7504 | 0.0048 | nan | 0.587 |
| p99 | gbdt | ok | 0.7603 | 0.0040 | nan | 0.38 |
| s01 | gbdt | ok | 0.7607 | 0.0052 | nan | 0.181 |
| s02 | gbdt | ok | 0.7600 | 0.0051 | nan | 0.152 |
| s03 | gbdt | ok | 0.7577 | 0.0063 | nan | 0.167 |
| s04 | gbdt | ok | 0.7603 | 0.0059 | nan | 0.147 |

## Selected
- `p61`: {"family": "stack", "members": ["b02", "b01", "s01", "s04", "p04", "p13", "s02", "p23"], "C": 2.0, "drop_corr_above": 0.98, "incumbent": "p06", "hypothesis": "The incumbent p06 stack is under-using complementary members because C=1.0 regularizes the logistic stack too strongly. Raising C to 2.0 lets the stack weight p13/s02/p23 more aggressively, targeting the dominant true-0 misclassifications and weak slices (expiration=2h, CarryAway=less1)."}
- CV 0.7704 ± 0.0040; decision rule: argmax
- Predictions: 2537 rows; standalone `predict.py` output byte-identical: True

## Final selection
- Candidates (floor + gate-confirmed): `floor` gbdt 0.7551 ± 0.0044, `s01` gbdt 0.7607 ± 0.0052, `b03` stack 0.7657 ± 0.0045, `p06` stack 0.7698 ± 0.0044, `p61` stack 0.7704 ± 0.0040
- Simplest within one SE: `p61` (best is also the simplest within one SE)
- Holdout check: pick 0.7803 (CV 0.7704, drop -0.0099, guard 0.0301); floor 0.7616; holdout drop within the guard
- Packaged: `p61`

## Summary (written by the LLM; every number checked against the logs)

This run tackled a binary tabular classification task (accuracy metric) over 21 features, with 8117 train rows, 2030 validation rows and 2537 test rows. Because the validation split shares 0.0365 of full rows with train and there is no recurring entity unseen in validation, the design used stratified random folds (5 folds, 1015 holdout rows) and pooled validation into training. The search was a hybrid+ strategy: a schema round over feature operations, a backend ladder, analyst-queued hypotheses, and a long planner loop that ran 180 rounds and stopped on max_rounds 180, with diagnostics enabled.

The ladder established a floor (`floor`, cv 0.7551) and a stack incumbent (`b03`, cv 0.7657). The schema round confirmed that 12 feature ops beat the floor (`s01`, cv 0.7607, gain 0.0056) but refuted a further single op (`s04`). The planner then mostly probed one theme: whether a single balanced, higher-capacity GBDT with ordinal maps, coupon crosses and match_lookup features could beat the stack on the weak slices (expiration=2h, CarryAway=less1, coupon=Restaurant(20-50)). That hypothesis was refuted repeatedly — `p02` through `p180` mostly landed between roughly 0.72 and 0.76, well under the stack. Stack-side edits fared better: adding `p04` was confirmed (`p06`, cv 0.7698), and raising stack regularization strength to C=2.0 was confirmed (`p61`, cv 0.7704). Further C increases (`p65`, `p70`, `p77`, `p178`) and member swaps or additions (`p157`, `p162`, `p167`, `p179`) produced no gain. Of 185 hypotheses, 4 were confirmed, 175 refuted and 6 inconclusive; two failed experiments (`p53`, `p92`) errored out.

Selection picked `p61` as both best and simplest within one standard error. On the holdout it scored 0.7803 against cv 0.7704, a drop of -0.0099, inside the 0.0301 guard and above the 0.7616 floor. Cost caps were 18.0 task and 16.0 attempt CNY.

## LLM cost (from the task ledger)

- Platform bill (HKUST(GZ) prices, what is charged): CNY 6.278740000 this attempt, CNY 6.278740000 for the task.
- Official prices (basis of the caps CNY 16.0 per attempt / CNY 18.0 per task): CNY 12.557480000 for the task.
