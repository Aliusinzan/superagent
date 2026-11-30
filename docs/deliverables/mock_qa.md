# Mock Q&A bank (updated s84, Nov 30: headlines 77.87 (s83); backends stage, diversity rule and packaging retries added after the s83 run; for the 30-minute session in which members question each other)

Rules for the session (spec 6.7): each member answers on modules they did **not** build; one member redraws the main
loop from memory at the start. The "anchor" column says where to check an answer; the answers are short on purpose:
the person answering must be able to say them without notes and point to the code.

## Main loop and generality

| Question | Short answer | Anchor |
|---|---|---|
| Walk through what happens from the command to `predictions.csv`. | load (with the README parse check) -> weights -> structure -> profile -> seal -> folds -> floor -> search [probe -> big-model decision -> schema engineer -> (tables, since Nov 30) backends stage -> analyst -> planner rounds] -> select -> package, then `superagent verify`; every stage writes a record and is skipped on resume. The strip on the slides is the s83 pipeline, without the backends stage. | `cli.py` `_main_run`, `search` |
| How does the agent know which model family to try on an unseen task? | From data structure and profile only (modality, pairs, groups, entity keys, text length, size); the menu lists admissible families and refuses the rest with a reason. Never from names. | `structure.py`, `menu.py`, `tests/test_hygiene.py` |
| What does the LLM decide and what does it not? | It decides whether to go big and which big models to fine-tune (proposer + devil's advocate), and proposes features, experiments and code. It does not pick the final model (a rule set before the run does), see individual rows or test labels, or change the gate. | `planner.py`, `selection.py` |
| Why have a floor at all? | A valid submission within minutes whatever happens; it is also the incumbent every hypothesis must beat and the fallback of selection. | `evaluate.route_floor` |
| What if the README names a metric you do not know? | Stop at minute 0 with a clear failure (fault case 12) instead of optimising the wrong thing. | `faults/suite.py` case 12 |
| Isn't a fixed menu just hard coding? | No: the menu is the action space, the same for every task (like an AutoML model zoo); hard coding is a choice keyed to a task, and no name ever chooses behaviour. The policy (LLM / ladder / random) chooses; the ablation tests whether that choice matters. Grey areas, said openly: the ladder's order is our recipe, the large-model shortlist was informed by a released task, the agent can't go off the menu. | `menu.py`, `tests/test_hygiene.py`, backup B1 |

## Big-model stage (in the code: the heavy stage)

| Question | Short answer | Anchor |
|---|---|---|
| What is the big-model stage and when does it run? | First step of the search, right after the floor. A cheap probe must beat the floor by > 1 paired SE (a failed frozen probe gets a second, small fine-tune probe). Then, in `hybrid+`, the LLM chooses from the large fine-tunes the menu admits on this machine: two text columns -> DeBERTa-v3-large / e5-large-v2 / bge-large difference, DeBERTa cross; one text column -> those three fine-tunes; images -> DINOv2-B / L; tables -> none (stage skipped). It may choose none. At most half the budget; ends with one stack over the best results. Without an LLM a fixed rule picks instead. | `ladder.heavy_options`, `heavy_decision.py`, `ladder.heavy_stage` |
| Who decides to use DeBERTa? | The agent. A cheap probe measures the signal (> 1 paired SE over the floor); then LLM call 1 proposes which admitted big fine-tunes to run (or none) from numbers only; LLM call 2, a devil's advocate, may overturn only by citing a number. s83 headlines: proposer DeBERTa diff + e5 diff; critic flagged the redundancy and revised to DeBERTa diff + cross. The fixed rule runs only without an LLM. | `heavy_decision.py`, `planner_heavy/decision.json` |
| Why a devil's advocate, and why must it cite a number? | Self-critique without new evidence often flips right answers (Huang et al., ICLR 2024); critique grounded in external facts helps (Kamoi et al., TACL 2024); debate between model instances improves reasoning (Du et al., ICML 2024; Liang et al., EMNLP 2024). Tying the critic to measured numbers is that condition. | `report_outline.md` section 2 |
| Did the critic ever get it wrong? | In replays, twice, because our facts misled it: a threshold looked like a measurement, and cautious time estimates looked tight. Both fixed in the facts; the record shows each case. | `DEVELOPMENT.md` s82b |
| How does it choose without task names? | The options come from the floor's route (data structure) and the menu on this machine (weights cached, VRAM estimate fits, time left). The probe's measured gain decides whether to ask; the LLM sees only numbers (scores, gain in SE, minutes, estimates), never names; then the same paired gate. | `ladder.heavy_options`, `planner_heavy/gate.json`, `decision.json`, `menu.admit` |
| Why a probe before the big models? | A big fine-tune costs ~80 min. Headlines s81: probe 70.56 vs floor 68.17 (+2.4, ~6 SE) -> escalate. Practice p03 s81: probe 0.19 below the floor -> skipped, the ladder's small fine-tune shipped 89.16. Spends the budget only where the data shows the signal. | `ladder.heavy_stage` |
| Why DeBERTa and DINOv2? | Literature: DeBERTa-v3 (He et al., 2021) is a standard pair-classification encoder (GLUE MNLI/QQP), used as a cross-encoder; the low image learning rate follows LP-FT (Kumar et al., 2022). Then confirmed empirically: images on four practice sets (p09-p12), text on headlines + its held-out val. | `report_outline.md` section 2 |
| Is it LoRA? | No: full fine-tunes (all weights). LoRA was considered (s75b) and not built; it mainly saves memory, which the 4090 did not need. | `pipelines/finetune.py` |
| Why was it a fixed stage before? | In s76 the planner stopped after 11.9 of 240 min without trying a big fine-tune; after the stop guard it did pick one (s77b, bge-large). From s79c to s82 a fixed rule ran DeBERTa; since s82b the LLM decides, with the rule only as the no-LLM fallback. | `DEVELOPMENT.md` s76-s82b |
| What hardware does it need? | DeBERTa cross ~16 GB, DINOv2-L ~17-18 GB -> rented RTX 4090 (24 GB); the professor accepts numbers from any hardware. On a smaller GPU only the rungs that fit are admitted. | `bench/hardware.json`, `menu.py` VRAM guard |
| What did it gain? | Headlines floor 68.17 -> shipped **77.87 ± 0.54** (+9.70; s83 p77, a stack the planner proposed over the two DeBERTa fine-tunes, the probe, the floor and eight other experiments; under the earlier fixed rule, s81: DeBERTa diff 75.90, cross 75.07, their stack 76.67, best 76.83; s80c 77.25). Run-to-run spread ~0.4-0.8. p12 images ladder alone 76.68 -> 82.95 (s79d, fixed rule). | s83 `selection.json`, s81, s79d |
| Its weak points? | Big text model confirmed on one task only; a failed probe may skip a model that would help (the p03 case; the second probe now checks: on Nov 30 p03's small fine-tune probe beat the floor by +5.58 and the LLM chose e5-large-v2, final score pending); needs a budget of ~400 min for the strongest rungs (time estimates are cautious); its stack adds nothing at 100 classes (the gate refuses it). | `report_outline.md` section 6, `runs/s84/p03` |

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
| What stops the planner from tweaking one model forever? | The diversity rule (added Nov 30): after 8 runs in a row of one model kind (family, plus the library for boosted trees) with no confirmed gain, the menu refuses that kind until another kind runs; the planner's state says which kind is blocked and why. A round left empty by it runs the fixed ladder's next rung of another kind. Motivation: s83 coupon, 180 of 184 experiments LightGBM, XGBoost never tried. Not in the numbers on the slides. | `planner.py` `model_kind` / `blocked_kind`, `config.yaml` `diversity_rounds: 8` |
| Isn't the diversity rule hard coding a model choice? | No: it names no model and no task. It only says "not the same kind again after 8 misses"; which other kind to try is still the LLM's choice (or the ladder's, if both proposals are refused), and the paired gate still decides. | `planner.py` |
| What is the backends stage? | Tables only (a boosted-tree incumbent), right after the schema engineer, no LLM: the incumbent's own features rerun on the other two boosting libraries with settings that suit each (CatBoost 1500 trees, XGBoost 800, both on the raw categories), then one stack of the incumbent and those runs. Each must win the paired gate to replace the incumbent. Added Nov 30; first full run after the talk, so no score yet. | `ladder.backend_stage`, `config.yaml` `backend_stage` |
| Why stack different libraries rather than more LightGBM? | A stack gains only where members make different mistakes; models from the same library with similar settings make nearly the same ones. In s83 coupon no stack was ever built, and CatBoost's one try had only 100 trees (the menu default) and scored 0.719, so it never got a fair test. | `ladder.BACKEND_SETTINGS`, s83 coupon |

## Cost, robustness, operations

| Question | Short answer | Anchor |
|---|---|---|
| How do you guarantee RMB 20? | Every call is reserved worst-case in the ledger before sending; pro -> flash at 75%, planner stops at 90% of max(task fraction, attempt fraction); caps 16 / 18 CNY. | `ledger.py`, `config.yaml` |
| How are cached tokens and retries counted? | Cache hits at full input price; every retry with reported usage counted; failed calls without usage logged, not counted (TA 2026-11-19). | `llm.py`, CLAUDE.md |
| Why are course cost and the platform bill different? | Ledger uses official Oct 21 list prices (off-peak DeepSeek); the platform bills its own prices; tokens must agree within 5%. | `superagent costs --detail` |
| What happens if the API goes down for 10 minutes? | The ladder runs meanwhile; the planner is retried after `outage_retry_min` (fault case 7, recovered in 10.9 min on gpu2). | `faults/` case 7 |
| What if the process is killed? | Heartbeat goes stale; the watchdog restarts the same command at most 3 times; the run resumes from `state.json` with LLM replies replayed from cache. | `watchdog.py` |
| Can a human restart the unseen-task run? | No (TA Q5). Only the watchdog's automatic restarts. | runbook |
| Has a final-style run ever failed? | Twice. s81 headlines filled the 194 GB disk (each stack pickled copies of its DeBERTa members, ~3 GB each) and shipped nothing; fixed the same night (stacks store references; a full disk stops only the search). s83 headlines: the selected model's standalone check crashed while computing text embeddings (likely GPU memory still held by the run), so the agent shipped the floor (68.17), as designed. | `stack.resolve`, `cli.prune_models`, `package.py` |
| Did a human touch any reported result? | Once, disclosed: after the s83 headlines packaging failure we reran only the packaging step for the model the agent had selected (p77). It passed the identical-output check and verify. Selection and numbers are the agent's. Since Nov 30 the packager retries by itself: once more after freeing GPU memory, then on the CPU (accepted only if >= 99% of predictions agree), then the floor; the full error is now kept. | `package._standalone_check`, `DEVELOPMENT.md` s84 |
| Why did coupon stop at 105 rounds? | Round cap max(30, 15 per budget hour): 15 x 7 h = 105. It keeps a stuck planner from burning the budget; 105 rounds cost CNY 8.46. | `planner.py` round cap |

## Results

| Question | Short answer | Anchor |
|---|---|---|
| Which part of the agent contributes most? | Structure routing (headlines naive -17.8), then the heavy stage on headlines (DeBERTa: s81 x03 76.67 vs the s69 ladder's 73.00). The LLM is about one SE ahead of the ladder on coupon (full agent +1.15 vs ladder +0.65 over the floor; different code versions) and within noise on headlines. | Table 3 |
| What does the LLM actually add? | On the score, little (about one SE on coupon, noise on headlines; a full coupon run cost CNY 8.46 of 20). In s81 coupon it ran 105 rounds: 2 confirmed, 105 refuted, the gate doing its job. Its value: ideas nobody listed (coupon's `match_lookup`, confirmed by the gate) and the written, tested hypotheses that are the autonomy evidence. On an unseen task nobody has written the ladder's features. | `hypotheses.jsonl`, Table 3 |
| Does CV predict test? | On practice sets with test labels (p03, p07, p09) test landed within ~2 points of CV. Released-task test scores come after the model lock. Headlines' unseen checks ran consistently above CV (+1 to +4.6): CV looks cautious there. | Table 4, `DEVELOPMENT.md` s79b |
| Why did random search beat the ladder on headlines (pre-freeze)? | More experiments (31 vs 7) over the same admissible grid found a better fine-tune config; the gate kept it. It argues for search breadth, not for random over the planner. | `runs/ablation/s31` |
| Coupon: what did it ship and can it go higher? | gbdt with `match_lookup` + coupon x expiration cross, CV 76.66 +- 0.59 (s81), above the old 76.4 target. A later run (s83) shipped 76.16 +- 0.56, within one SE. Averaging five seeds gave no gain (76.49-76.66). Its floor is already strong (75.51): gradient-boosted trees are the standard choice for a categorical table. The two Nov 30 additions (backends stage, diversity rule) target exactly this plateau; no score for them yet. | s81, s83, `DEVELOPMENT.md` s81b / s84 |
