# Run report: headlines_ctr_clean

Generated 2026-12-02 05:12:52 by SuperAgent.

## Task
- Modality: text; target `label_pairwise`; 2 classes; metric `accuracy`
- Rows: {'train': 8301, 'val': 940, 'test': 3232}; features: 2
- Warnings: none

## Validation design
- Scheme: grouped (val shares 0.0% of rows' entities with train (< 10%): entities unseen at test time); 5 folds; holdout rows 925; val pooled: True
- Notes: none

## Experiments
| id | family | status | CV mean | SE | train→val | minutes |
|---|---|---|---|---|---|---|
| floor | pair_tfidf | ok | 0.6817 | 0.0061 | nan | 0.852 |
| g01 | pairwise | ok | 0.7056 | 0.0031 | nan | 0.368 |
| p01 | stack | ok | 0.7678 | 0.0056 | nan | 0.001 |
| p02 | stack | ok | 0.7678 | 0.0056 | nan | 0.001 |
| p03 | stack | ok | 0.7679 | 0.0057 | nan | 0.001 |
| p04 | pairwise | ok | 0.6169 | 0.0035 | nan | 0.987 |
| p05 | pairwise | ok | 0.5640 | 0.0041 | nan | 0.293 |
| p06 | pairwise | ok | 0.5658 | 0.0044 | nan | 0.307 |
| p07 | stack | ok | 0.7671 | 0.0050 | nan | 0.002 |
| p08 | stack | ok | 0.7673 | 0.0053 | nan | 0.002 |
| p09 | pair_tfidf | ok | 0.6771 | 0.0047 | nan | 0.879 |
| p10 | pair_tfidf | ok | 0.6756 | 0.0030 | nan | 0.891 |
| p11 | stack | ok | 0.7679 | 0.0057 | nan | 0.001 |
| p12 | stack | ok | 0.7677 | 0.0053 | nan | 0.001 |
| p13 | stack | ok | 0.7679 | 0.0057 | nan | 0.001 |
| p14 | pairwise | ok | 0.6759 | 0.0033 | nan | 0.67 |
| p15 | stack | ok | 0.7679 | 0.0057 | nan | 0.001 |
| p16 | pairwise | ok | 0.5652 | 0.0061 | nan | 0.493 |
| p17 | stack | ok | 0.7679 | 0.0057 | nan | 0.001 |
| p18 | pairwise | ok | 0.6177 | 0.0036 | nan | 0.843 |
| p19 | pair_tfidf | ok | 0.6785 | 0.0042 | nan | 0.847 |
| p20 | pairwise | ok | 0.7056 | 0.0031 | nan | 0.324 |
| p21 | finetune_text | ok | 0.7339 | 0.0043 | nan | 28.557 |
| p22 | stack | ok | 0.7677 | 0.0062 | nan | 0.002 |
| p23 | pairwise | ok | 0.5670 | 0.0049 | nan | 0.279 |
| p24 | pairwise | ok | 0.7090 | 0.0026 | nan | 0.894 |
| p25 | stack | ok | 0.7679 | 0.0057 | nan | 0.001 |
| p26 | pairwise | ok | 0.5672 | 0.0031 | nan | 1.204 |
| p27 | pair_tfidf | ok | 0.6771 | 0.0051 | nan | 0.625 |
| p28 | pairwise | ok | 0.5744 | 0.0014 | nan | 0.835 |
| p29 | pairwise | ok | 0.5863 | 0.0030 | nan | 0.158 |
| p30 | stack | ok | 0.7679 | 0.0057 | nan | 0.001 |
| p31 | stack | ok | 0.7679 | 0.0057 | nan | 0.001 |
| p32 | pairwise | ok | 0.6792 | 0.0052 | nan | 0.881 |
| p33 | stack | ok | 0.7688 | 0.0059 | nan | 0.001 |
| p34 | stack | ok | 0.7679 | 0.0057 | nan | 0.002 |
| p35 | stack | ok | 0.7720 | 0.0042 | nan | 0.002 |
| p36 | stack | ok | 0.7677 | 0.0062 | nan | 0.001 |
| p37 | stack | ok | 0.7704 | 0.0035 | nan | 0.002 |
| p38 | stack | ok | 0.7720 | 0.0042 | nan | 0.002 |
| p39 | stack | ok | 0.7720 | 0.0042 | nan | 0.002 |
| p40 | stack | ok | 0.7704 | 0.0035 | nan | 0.002 |
| p41 | finetune_text | ok | 0.7352 | 0.0050 | nan | 37.528 |
| p42 | stack | ok | 0.7668 | 0.0051 | nan | 0.002 |
| p43 | stack | ok | 0.7668 | 0.0051 | nan | 0.001 |
| p44 | stack | ok | 0.7720 | 0.0042 | nan | 0.002 |
| p45 | stack | ok | 0.7704 | 0.0035 | nan | 0.002 |
| p46 | stack | ok | 0.7704 | 0.0035 | nan | 0.002 |
| p47 | pairwise | ok | 0.7027 | 0.0043 | nan | 0.9 |
| p48 | pairwise | ok | 0.5247 | 0.0035 | nan | 1.15 |
| p49 | stack | ok | 0.7719 | 0.0037 | nan | 0.002 |
| p50 | pairwise | ok | 0.5635 | 0.0039 | nan | 0.704 |
| p51 | stack | ok | 0.7684 | 0.0041 | nan | 0.002 |
| p52 | stack | ok | 0.7684 | 0.0041 | nan | 0.002 |
| p53 | stack | ok | 0.7683 | 0.0041 | nan | 0.002 |
| p54 | pairwise | ok | 0.6605 | 0.0031 | nan | 4.682 |
| p55 | finetune_text | ok | 0.7488 | 0.0058 | nan | 19.179 |
| p56 | pairwise | ok | 0.5630 | 0.0049 | nan | 1.05 |
| p57 | pair_tfidf | ok | 0.6742 | 0.0026 | nan | 1.02 |
| p58 | stack | ok | 0.7743 | 0.0036 | nan | 0.002 |
| p59 | pairwise | ok | 0.5639 | 0.0027 | nan | 1.558 |
| p60 | stack | ok | 0.7743 | 0.0035 | nan | 0.002 |
| p61 | stack | ok | 0.7732 | 0.0034 | nan | 0.002 |
| p62 | stack | ok | 0.7748 | 0.0029 | nan | 0.002 |
| p63 | stack | ok | 0.7743 | 0.0036 | nan | 0.002 |
| p64 | stack | ok | 0.7751 | 0.0028 | nan | 0.002 |
| p65 | stack | ok | 0.7769 | 0.0032 | nan | 0.002 |
| p66 | stack | ok | 0.7748 | 0.0029 | nan | 0.002 |
| p67 | stack | ok | 0.7769 | 0.0032 | nan | 0.002 |
| p68 | stack | ok | 0.7769 | 0.0032 | nan | 0.002 |
| p69 | stack | ok | 0.7769 | 0.0032 | nan | 0.002 |
| p70 | stack | ok | 0.7748 | 0.0028 | nan | 0.002 |
| p71 | stack | ok | 0.7768 | 0.0033 | nan | 0.002 |
| p72 | pairwise | ok | 0.6839 | 0.0059 | nan | 0.876 |
| p73 | stack | ok | 0.7748 | 0.0029 | nan | 0.002 |
| p74 | pairwise | ok | 0.7083 | 0.0036 | nan | 0.656 |
| p75 | stack | ok | 0.7759 | 0.0032 | nan | 0.002 |
| p76 | stack | ok | 0.7759 | 0.0032 | nan | 0.002 |
| p77 | pairwise | ok | 0.7090 | 0.0026 | nan | 0.65 |
| p78 | finetune_text | ok | 0.7398 | 0.0027 | nan | 21.3 |
| p79 | pairwise | ok | 0.6792 | 0.0052 | nan | 0.583 |
| p80 | stack | ok | 0.7755 | 0.0041 | nan | 0.002 |
| p81 | stack | ok | 0.7769 | 0.0032 | nan | 0.002 |
| p82 | stack | ok | 0.7768 | 0.0033 | nan | 0.002 |
| p83 | pairwise | ok | 0.5695 | 0.0038 | nan | 0.193 |
| p84 | finetune_text | ok | 0.7309 | 0.0092 | nan | 11.272 |
| p85 | stack | ok | 0.7740 | 0.0037 | nan | 0.002 |
| p86 | stack | ok | 0.7682 | 0.0057 | nan | 0.002 |
| x01 | finetune_text | ok | 0.7590 | 0.0050 | nan | 40.659 |
| x02 | finetune_text | ok | 0.7563 | 0.0058 | nan | 23.126 |
| x03 | stack | ok | 0.7679 | 0.0057 | nan | 0.001 |

## Selected
- `p65`: {"family": "stack", "members": ["x01", "x02", "g01", "floor", "p21", "p24", "p55", "p47"], "C": 1.0, "drop_corr_above": 0.98, "hypothesis": "p47 adds complementary signal to the incumbent stack without diluting it with previously refuted p20/p41. The incumbent is weakest on near-duplicate and mid-similarity headline pairs, where p47 may capture ordering/textual cues not already represented by p21/p24/p55."}
- CV 0.7769 ± 0.0032; decision rule: argmax
- Predictions: 3232 rows; standalone `predict.py` output byte-identical: True

## Final selection
- Candidates (floor + gate-confirmed): `floor` pair_tfidf 0.6817 ± 0.0061, `g01` pairwise 0.7056 ± 0.0031, `x01` finetune_text 0.7590 ± 0.0050, `x03` stack 0.7679 ± 0.0057, `p35` stack 0.7720 ± 0.0042, `p58` stack 0.7743 ± 0.0036, `p65` stack 0.7769 ± 0.0032
- Simplest within one SE: `p65` (best is also the simplest within one SE)
- Holdout check: pick 0.7773 (CV 0.7769, drop -0.0004, guard 0.0276); floor 0.6778; holdout drop within the guard
- Packaged: `p65`

## Summary (written by the LLM; every number checked against the logs)

This run tackled a binary text classification task (accuracy metric) over 8301 training rows, 940 validation rows and 3232 test rows, with 2 features and 2 classes. Because the validation set shares 0.0% of its rows' entities with train (below the 10% threshold), the design used grouped validation with 5 folds and a 925-row holdout, pooling the validation rows into training. This guards against optimistic scores from entities that would be unseen at test time.

The search ran 91 experiments (all successful) against 90 hypotheses: 6 confirmed, 81 refuted, 3 inconclusive, with 2 hypotheses from the analyst. The strategy was hybrid+, with a planner driving 89 rounds and a heavy-model stage gated by a probe. The probe `g01` beat the `floor` baseline by +0.0239 (paired folds, se 0.0041), which cleared the 1.0-SE escalation threshold and justified trying large fine-tunes; `x01` (DeBERTa-v3-large) confirmed a gain of +0.0534, while `x02` (e5-large-v2) was refuted at -0.0028.

Most standalone pairwise ideas failed: TF-IDF variants, GBDT-over-stats models and frozen embedding differences all landed well below the stack, and many stack-member additions were neutral or slightly negative. The confirmed wins came from adding complementary members to the stack: `p35` (+0.0041 from p21 and p24), `p58` (+0.0023 from p55) and `p65` (+0.0026 from p47). Regularization sweeps around C were consistently refuted, so the stack's default setting held.

`p65` was selected as both best and simplest within one standard error, reaching CV 0.7769 against a floor holdout of 0.6778. Its holdout score of 0.7773 dropped only -0.0004, comfortably inside the 0.0276 guard. The planner stopped after 3 rounds with nothing run; cost caps were 18.0 CNY for the task and 16.0 CNY per attempt.

## LLM cost (from the task ledger)

- Platform bill (HKUST(GZ) prices, what is charged): CNY 3.528631500 this attempt, CNY 3.528631500 for the task.
- Official prices (basis of the caps CNY 16.0 per attempt / CNY 18.0 per task): CNY 7.057263000 for the task.
