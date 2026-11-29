# Mock Q&A bank (DRAFT, s48; for the 30-minute session in which members question each other)

Rules for the session (spec 6.7): each member answers on modules they did **not** build; one member redraws the main
loop from memory at the start. The "anchor" column says where to check an answer; the answers are short on purpose:
the person answering must be able to say them without notes and point to the code.

## Main loop and generality

| Question | Short answer | Anchor |
|---|---|---|
| Walk through what happens from the command to `predictions.csv`. | load -> parse check -> structure -> profile -> seal -> folds -> floor -> search -> select -> package -> verify; every stage writes a record and is skipped on resume. | `cli.py` `_main_run` |
| How does the agent know which model family to try on an unseen task? | From data structure and profile only (modality, pairs, groups, entity keys, text length, size); the menu lists admissible families and refuses the rest with a reason. Never from names. | `structure.py`, `menu.py`, `tests/test_hygiene.py` |
| What does the LLM decide and what does it not? | It proposes features, experiments and code. It does not pick the final model, see test labels, or change the gate. | `planner.py`, `selection.py` |
| Why have a floor at all? | A valid submission within minutes whatever happens; it is also the incumbent every hypothesis must beat and the fallback of selection. | `evaluate.route_floor` |
| What if the README names a metric you do not know? | Stop at minute 0 with a clear failure (fault case 12) instead of optimising the wrong thing. | `faults/suite.py` case 12 |
| Isn't a fixed menu just hard coding? | No: the menu is the action space, the same for every task (like an AutoML model zoo); hard coding is a choice keyed to a task, and no name ever chooses behaviour. The policy (LLM / ladder / random) chooses; the ablation tests whether that choice matters. Grey areas, said openly: the ladder's order is our recipe, the heavy text model was picked on a released task, the agent can't go off the menu. | `menu.py`, `tests/test_hygiene.py`, backup B1 |

## Heavy stage (big fine-tunes)

| Question | Short answer | Anchor |
|---|---|---|
| What is the heavy stage and when does it run? | After the floor, before the search (`hybrid+` and ladder). Two text columns -> DeBERTa-v3-large fine-tune (difference, then cross), stacked with the floor; images -> DINOv2-B then DINOv2-L fine-tunes. At most half the budget; other routes skip it. | `ladder.heavy_rungs`, `heavy_planner`; `cli.py` heavy stage |
| How does it choose without task names? | Trigger = the floor's route (from data structure). Each rung must have its weights cached, fit the VRAM estimate and fit the time left on this machine; then the same paired gate. | `ladder.heavy_rungs`, `menu.admit` |
| Why DeBERTa and DINOv2? | Literature: DeBERTa-v3 (He et al., 2021) is a standard pair-classification encoder (GLUE MNLI/QQP), used as a cross-encoder; the low image learning rate follows LP-FT (Kumar et al., 2022). Then confirmed empirically: images on four practice sets (p09-p12), text on headlines + its held-out val. | `report_outline.md` section 2 |
| Is it LoRA? | No: full fine-tunes (all weights). LoRA was considered (s75b) and not built; it mainly saves memory, which the 4090 did not need. | `pipelines/finetune.py` |
| Why not let the LLM pick it? | It was on the menu, but the planner never chose it (s76: stopped after 11.9 of 240 min), so it became a stage the agent always tries when structure fits. Reported openly. | `DEVELOPMENT.md` s76-s79c |
| What hardware does it need? | DeBERTa cross ~16 GB, DINOv2-L ~17-18 GB -> rented RTX 4090 (24 GB); the professor accepts numbers from any hardware. On a smaller GPU only the rungs that fit are admitted. | `bench/hardware.json`, `menu.py` VRAM guard |
| What did it gain? | Pre-freeze: headlines 73.69 -> 76.76 (holdout 77.84); p12 images 76.68 -> 82.95. [V1] | s79c, s79d |
| Its weak points? | Text rule confirmed on one task only; covers text pairs and images only; needs a budget of ~400 min for the strongest rungs (time estimates are cautious); its stack adds nothing at 100 classes (the gate refuses it). | `report_outline.md` section 6 |

## Validation and selection

| Question | Short answer | Anchor |
|---|---|---|
| How do you avoid overfitting CV with many experiments? | Paired-fold gate (lower bound of the mean fold difference > 0), then simplest within one SE, then a one-time internal holdout check against the floor. | `evaluate.paired_gate`, `selection.py` |
| Why paired folds rather than comparing means? | Fold-to-fold variance is shared; differencing on the same folds removes it, so smaller real gains are detectable and noise gains are refused. | `evaluate.py` |
| When do you use grouped folds? | When structure finds groups (pair components, entity keys) that would leak across folds; otherwise stratified. | `folds.py`, `structure.pooled_entity_groups` |
| Where is the threshold chosen? | On OOF predictions, cross-fitted, fixed and packaged with the model before test (TA rule). | `postprocess.py` |
| Is the test set ever used before the end? | No. Features are sealed at load; only the packaged predictor reads them after the lock; labels are never in the run folder. | `seal.py`, `package.py` |
| What does pooling train + val change? | Val joins the folds, the holdout and the final refit (TA Q3); no separate val score afterwards. | `seal(pool_val=)` |

## Planner, schema engineer, analyst, codegen

| Question | Short answer | Anchor |
|---|---|---|
| What is a hypothesis record? | Proposal text, config, expected effect, then the gate result: confirmed / refuted / inconclusive. | `hypotheses.jsonl` |
| Why did the planner fail on headlines in s42, and what fixed it? | It kept proposing refused configs; refusal reasons and admissible families are now fed back, duplicates name the matched experiment, empty rounds run the next ladder rung. | `DEVELOPMENT.md` s43 |
| What does the schema engineer add? | One pro call reads columns + README, proposes feature ops, tested as a bundle with leave-one-out; kept ops become one hypothesis. | `schema.py` |
| How can generated code not leak labels or test rows? | `make_features` sees one row at a time (checked by halves), `augment` only training rows of each fold; six gates incl. sandboxed dry run and the paired gate. | `codegen.py` |
| Why is codegen limited to 3 rounds? | It is the most expensive and riskiest action; promotion depends on K2 (its measured usefulness). | `config.yaml` `codegen_max` |

## Cost, robustness, operations

| Question | Short answer | Anchor |
|---|---|---|
| How do you guarantee RMB 20? | Every call is reserved worst-case in the ledger before sending; pro -> flash at 75%, planner stops at 90% of max(task fraction, attempt fraction); caps 16 / 18 CNY. | `ledger.py`, `config.yaml` |
| How are cached tokens and retries counted? | Cache hits at full input price; every retry with reported usage counted; failed calls without usage logged, not counted (TA 2026-11-19). | `llm.py`, CLAUDE.md |
| Why are course cost and the platform bill different? | Ledger uses official Oct 21 list prices (off-peak DeepSeek); the platform bills its own prices; tokens must agree within 5%. | `superagent costs --detail` |
| What happens if the API goes down for 10 minutes? | The ladder runs meanwhile; the planner is retried after `outage_retry_min` (fault case 7, recovered in 10.9 min on gpu2). | `faults/` case 7 |
| What if the process is killed? | Heartbeat goes stale; the watchdog restarts the same command at most 3 times; the run resumes from `state.json` with LLM replies replayed from cache. | `watchdog.py` |
| Can a human restart the unseen-task run? | No (TA Q5). Only the watchdog's automatic restarts. | runbook |

## Results (fill after the v1.0 runs)

| Question | Short answer | Anchor |
|---|---|---|
| Which part of the agent contributes most? | [V1: from the ablation table] Pre-freeze: structure routing (headlines naive -17.8) and the heavy stage (+3 on headlines); the LLM is within noise of the ladder on the score. | Table 3 |
| What does the LLM actually add? | On the score, little (within noise of the fixed ladder; CNY 1-2 of 20 per task). Its value: ideas nobody listed (coupon's `match_lookup`, confirmed by the gate) and the written, tested hypotheses that are the autonomy evidence. On an unseen task nobody has written the ladder's features. | `hypotheses.jsonl`, Table 3 |
| Does CV predict test? | [V1: CV vs test table] | Table 4 |
| Why did random search beat the ladder on headlines (pre-freeze)? | More experiments (31 vs 7) over the same admissible grid found a better fine-tune config; the gate kept it. It argues for search breadth, not for random over the planner. | `runs/ablation/s31` |
| Coupon: why not 76.4? | [TEAM: final call on the open target] | `BLOCKED.md` |
