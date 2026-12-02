# SuperAgent — Architecture & Build Plan

Nov 6, 2026 · @Aliusinzan

## Summary

We build one Python program, `superagent run <task_dir>`. It takes any classification task, writes a valid prediction file in its first 20 minutes without calling an LLM, and then spends up to 4 hours and RMB 8 improving on that file. Every decision the LLM makes, and the reason for it, is logged.

**The design in one line.** A deterministic *floor* runs first and always ships a result. Above it, an LLM *planner* looks at what actually went wrong (per-class errors, the gap between train and validation scores) and proposes experiments. These come from a typed menu, or, through a gated sandbox, as code it writes itself. Every experiment must beat the current best on the same cross-validation folds. A fixed rule, not the LLM, picks the final model.

This combines the council's Strategy 1 (menu spine plus gated codegen), Strategy 2 (diagnosis-driven loop) and Strategy 3 (fault-tolerance-first floor). Strategy 4 (codegen-first) can be promoted by a measured test in week 2.

**Non-negotiables. Breaking any one of these can cost more marks than any model gains.**

1. `predictions.csv` exists before the first API call.
2. The agent process cannot read test labels. This is enforced by the operating system, not by a Python flag.
3. Every LLM call is logged *before* the next one: model, tokens reported by the API, and CNY cost from a dated price table. Failed calls are logged too.
4. Nothing replaces the incumbent model unless it wins on paired cross-validation folds.
5. The final pick is the simplest model within one standard error (1-SE) of the best, confirmed once on a holdout carved off at the start.
6. Runs resume after a crash or power cut without repeating finished work or double-billing.
7. There is no task-name logic anywhere. The agent sees only data, the metric and a hardware budget.

**Assumptions. Change these if wrong; the schedule is built on them.**

| Assumption | Value used | If wrong |
| --- | --- | --- |
| Final submission | 2026-12-03 23:59 (the evening before final week) | Compress or stretch Phase 3 |
| Team | 4 people (A: harness & infra, B: models & pipelines, C: LLM layer & report, D: testing & ablations) | 2 people: C's report work moves to week 4; 4 people: a 4th owns testing |
| GPU | 12 GB card, 3070-class speed | RTX 3060: runtimes ×1.7, drop DeBERTa-base; RTX 3080: ×0.75 |
| LLM | DeepSeek V4-Flash for most calls, V4-Pro for planning and code | Swap via `prices.yaml`; Qwen is a drop-in alternative |
| Task scope | Single-label binary or multiclass; tabular, text, image, or a mixed CSV | Multilabel: add a one-vs-rest wrapper in week 3 |

## The five strategies

All five strategies are built as **planner modes on one shared harness**, selected with `strategy:` in `config.yaml`. Components 1–4 and 7–12 (contract, seal, profile, floor, executor, codegen gates, evaluator, ledger, state, packager) are identical for every mode. Only the loop in the middle changes.

The submission ships **one frozen mode**, `hybrid` (S3 floor + S1 menu + S2 diagnostics). The other modes exist for three reasons:

- They are the ablation baselines, which earn the design grade.
- S4 can be promoted if kill criterion K2 passes.
- Their code is graded as part of the design work anyway.

The mode is never chosen from task identity, only from the frozen config.

|  | S1 Menu + gated codegen | S2 Diagnosis-driven | S3 Barbell / fault-first | S4 Codegen-primary | S5 Portfolio + halving |
| --- | --- | --- | --- | --- | --- |
| Who decides the next experiment | LLM, from menu | LLM, from failure signals | LLM, whitelist only, tight caps | LLM, writes whole scripts | Fixed schedule; LLM only stops it |
| Tabular / text / image run (min) | 45 / 95 / 80 | 55 / 120 / 105 | 40 / 90 / 75 | 150 / 240\* / 240\* | 35 / 80 / 70 |
| LLM cost per run, post-cut / pre-cut Pro | ¥0.6 / ¥1.9 | ¥0.75 / ¥2.5 | ¥0.8 / ¥1.3 | ¥2.8 / ¥7.1 (mixed) | ¥0.08 |
| Crash risk on unseen day | Low | Low–medium | Lowest | High (unmeasured) | Lowest |
| Rubric: released / unseen / design / repro / presentation | H / H / M-H / H / H | M-H / M-H / H / M / H | H / H+ / M / H+ / M | M / L-M / H+ / L-M / H | H / H / L / H / L-M |
| Build effort beyond the harness | 5 person-days | 4 | 2 | 6 | 2 |
| Role in our plan | Spine of `hybrid` | Brain of `hybrid` | Floor of `hybrid` | Promote only if K2 passes | Ablation baseline |

\*S4 would want about 330 and 300 min for text and images. The 4-hour kill truncates it to about 15–20 search nodes, so the tree stays shallow on exactly the tasks where it should shine.

### S1 · Menu spine + gated codegen

**Loop.** Each round, the planner sees the profile and the leaderboard (no deep diagnostics) and returns one menu config, or a codegen spec when the menu cannot express the idea. The executor runs it and the evaluator applies the paired-fold rule. Up to 12 rounds.

**What it changes in the harness.** Nothing. This is the harness used with the plainest planner prompt.

**Harshest criticism.** On easy tasks the LLM converges to "LightGBM with more trees". Without visible codegen wins, a grader sees AutoML with a chat wrapper, and the random-policy ablation can tie it.

**Pick it when** you need the most reliable agent that still has a real LLM decision in every round.

### S2 · Diagnosis-driven hypothesis agent

**Loop.** After every accepted model, `diagnostics.py` computes failure signals. The planner must open a **hypothesis** that cites one of them, name the experiment that tests it, and predict the delta. The result closes the hypothesis as `confirmed`, `refuted` or `inconclusive`. Refuted hypotheses are shown in later prompts, so the agent stops re-trying them.

| Trigger in diagnostics | Hypotheses the planner may open |
| --- | --- |
| Minority-class recall < 0.5, or a class share < 5% | Class weights, focal loss, threshold or prior tuning on OOF |
| Train − validation gap > 2× fold SE | Stronger regularization, fewer leaves, more augmentation, early stopping |
| Learning curve still rising at 100% data | Bigger model, more epochs, a fine-tune instead of frozen features |
| One confusion pair holds > 30% of errors | Pair-specific features (codegen), or a specialist model for that pair |
| Long-text bucket error ≫ short-text | Longer max\_len, head + tail truncation, chunk-and-average |
| Poor calibration with a log-loss or AUC metric | Temperature or isotonic scaling on OOF |
| Profile flagged a leak suspect | Drop it and re-check CV (always the first hypothesis) |

**Harness changes.** It adds `diagnostics.py` (per-class, confusions, gap, learning curve at 25/50/100%, length or size buckets) and `hypotheses.jsonl`. The learning curve costs about 20% more runtime.

**Harshest criticism.** The LLM anchors on its first diagnosis. On small data the fold noise exceeds most real effects, so many hypotheses end up `inconclusive`. That is honest, but it shows fewer wins.

**Pick it when** the design and presentation marks (60%) are the priority. `hypotheses.jsonl` is the best evidence of feedback-driven autonomy.

### S3 · Barbell / fault-tolerance-first

**Loop.** The floor runs first, in 20 min. Then a bounded search: about 30 Flash iterations restricted to a **whitelist** of low-risk configs (no fine-tune above 120M parameters, no codegen except for loaders), with a hard RMB 15 stop. Every remaining minute goes to metric-specific post-processing on OOF:

- per-class thresholds for F1-type metrics;
- prior correction for kappa or MCC;
- seed-averaging of the incumbent.

**Harness changes.** It adds a whitelist filter in `menu.py` and a post-processing stage. The fault suite is the main deliverable.

**Harshest criticism.** If the LLM can never take a risk, the agent barely deserves the name, and image tasks where fine-tuning matters lose 2–5 points.

**Pick it when** the run must not fail: it is the safest choice for the 10% unseen task, and it is why the floor exists in `hybrid`.

### S4 · Codegen-primary tree search (AIDE-style)

**Loop.** A search tree of complete `solution.py` scripts, each implementing the runner contract, so the evaluator is unchanged. Each step picks one of three operators:

- **draft**: a new script from scratch (≤ 5 drafts);
- **improve**: the best node with one change;
- **debug**: a failed node, at most 3 deep.

Node choice is greedy on CV with ε = 0.2 exploration of drafts. Each node runs in the sandbox with a 20 min limit (5 min for tabular). The floor stays the incumbent until a node wins.

```python
while time_left() and spent() < cap:
    op   = choose_op(tree)                # draft | improve | debug
    code = llm.call("coder", PRO, prompt(op, parent, profile, traceback[-40:]))
    res  = sandbox.run(code, timeout=node_limit)
    tree.add(Node(code, res, parent))     # failed nodes kept for debug + evidence
    if res.ok and paired_win(res, incumbent): incumbent = res
```

**Harness changes.** It adds `tree.py` (node store, operators, ε-greedy) and a much stricter sandbox, because whole scripts now run. The import allow-list, the 2% dry run and the no-network rule all become critical.

**Harshest criticism.**

- The crash rate is unmeasured (estimates run from 20% to 50%).
- Each debug round costs about 25k tokens.
- With every call on pre-cut Pro the run costs about ¥22.7, which **breaks the cap**.
- The 4 h kill limits text and image runs to about 15–20 nodes.
- One hallucinated `read_parquet` on a `.npz` file costs 3 debug calls.

**Pick it when** K2 shows the sandboxed crash rate is below 15% on the 8 practice sets. Even then, use Pro for drafts only and Flash for debug calls (about ¥2.8 post-cut).

### S5 · Portfolio + successive halving + stacking

**Loop.** No open-ended search:

1. Six fixed pipelines per modality run on 25% of the data with 3-fold CV.
2. The top 3 rerun on 100% with 5-fold CV.
3. A logistic-regression meta-learner stacks their OOF predictions, using nested CV so the stacker never sees its own training folds.

The LLM makes 3 calls: prune the portfolio from the profile, decide at each rung whether to continue, and write the report.

**Harness changes.** It adds `portfolio.yaml` and `stack.py` (nested OOF stacking). Nothing else.

**Harshest criticism.** It is AutoML. It gains 1–2 points of accuracy (about 0.6% of the grade) and loses most of the 30% design marks if it is the submission.

**Pick it when** you need a strong, cheap, deterministic reference. It is the "is the LLM adding anything?" bar in the ablation, and its stacker is reused as `hybrid`'s final step.

### How the five fit together

The build order follows risk. S3's floor and fault suite come first (week 1), then S1's menu loop, then S2's diagnostics (week 2). S5 is about two days of work and is needed for the ablation (week 3). S4 is built only if K2 passes on 2026-11-13. Otherwise it stays a prototype, and its failure statistics go in the report as an honest negative result.

## System architecture

&#91;embedded content: SuperAgent architecture · 12 components, one run\]

Read it top to bottom. Stages 1–4 always run and always produce a submission. The dashed loop (5–8) can only *replace* that submission, never remove it. Stage 12 sits under everything, so a crash at any point resumes cleanly.

## Component specs

There are twelve components. Each is a module with a single responsibility, and they talk only through files in the run directory. That way any stage can crash, be killed or be resumed without corrupting the others.

### 1. Task contract (`task.py`)

This turns whatever folder the course gives us into one normalized `TaskSpec`. It is the only place that touches raw file formats.

- **Input:** `task_dir/` plus an optional `task.yaml` or README. The metric and split come from that text: an LLM extracts them into JSON, and a rule-based parser checks the result. If they disagree, the agent uses the rule result and logs a warning.
- **Output:** `TaskSpec{modality, train_path, test_features_path, target_col, id_col, classes, metric, metric_kwargs, positive_label}`.
- **Known formats:** CSV, TSV, parquet, JSON lines, an image folder per class, an image folder with a label CSV, a text CSV, and a zip of any of these.
- **Unknown format:** the LLM writes a `loader.py` in the sandbox (≤ 3 attempts). The loader is accepted only if its output passes `validate_contract()`: row counts match, there are no NaN labels, there are at least 2 classes, and the test ID count equals the test file count.
- **Metric registry:** accuracy, balanced accuracy, macro, micro and weighted F1, ROC-AUC (binary and OvR), log loss, MCC and Cohen's kappa. Each entry carries `needs_proba` and `greater_is_better`. An unknown metric name fails loudly at minute 0, never at hour 3.

### 2. Test-set seal (`seal/`)

This makes test leakage physically impossible, rather than merely against the rules.

- The entry point copies **test features only** into `run/sealed/test_X.*`, and never copies test labels into the run directory.
- On Linux, the agent and executor run as a separate OS user (`agent`) that has no read permission on the original task folder. On Windows, use a separate copy and an ACL deny.
- The **only** code that reads `sealed/` is `predict.py`, and only during the final stage.
- SHA-256 hashes of every input file are written to `run/manifest.json` at start, and checked again at the end. These hashes are the proof for the report.

### 3. Profiler (`profile.py`)

This produces a compact fact sheet the LLM can read: about 2–4k tokens, never raw data.

- **Tabular:** rows, columns, dtypes, missing values per column, cardinality, top values, numeric quantiles, class balance, and duplicate rows. It also lists **leak suspects**: an ID-like column, a column with mutual information to the target above 0.95, or a date column whose order separates the classes.
- **Text:** length percentiles in tokens, language guess, vocabulary size, duplicate rate, and 3 short samples per class. Long samples are truncated to 200 characters.
- **Image:** count, size distribution, channels, corrupt-file count, mean and standard deviation, and class balance.
- **Mixed CSV:** text columns are detected by average token length above 8 and high uniqueness. Each text column is profiled as text and the rest as tabular.

### 4. Router + floor (`floor/`)

This guarantees a valid submission within about 20 minutes with **zero** LLM calls. Every floor model uses 5-fold stratified CV with fixed seeds.

| Modality | Floor model | Time (3070-class) |
| --- | --- | --- |
| Tabular | LightGBM defaults + one-hot or ordinal encoding inside the fold | 1–5 min |
| Text | TF-IDF (word 1–2 grams + char 3–5 grams) + logistic regression | 2–5 min |
| Image | Frozen DINOv2-S or ResNet-50 features + logistic regression | 3–8 min |
| Mixed | LightGBM on tabular columns + TF-IDF SVD features of the text columns | 5–10 min |

The floor writes `predictions.csv`, `oof_floor.npy` and `cv_floor.json`, then marks the stage `done`.

### 5. Menu and config schema (`menu.py`)

The menu defines what the LLM is allowed to ask for. It is a Pydantic schema, so a bad config is rejected before any compute is spent.

- **Families:**
  - `gbdt` (LightGBM, XGBoost-GPU, CatBoost)
  - `linear`
  - `tfidf_linear`
  - `embed_linear` (encoder ∈ {bge-small, e5-base, Qwen3-Embedding-0.6B})
  - `finetune_text` (DeBERTa-v3-small/base, max\_len ∈ {128, 256, 512})
  - `embed_image` (DINOv2-S/B, ConvNeXt-T, CLIP ViT-B/16)
  - `finetune_image` (ResNet-50, ConvNeXt-T, EfficientNet-B2; epochs ≤ 15; aug ∈ {light, standard, strong})
  - `stack`
- **Shared knobs:** `class_weight`, `imbalance` ∈ {none, weights, focal}, `threshold_opt` (for F1-type metrics), `features` (a list of feature-op names), `seed`.
- **Hardware guard:** every config carries an estimated VRAM and time cost from a lookup table. The executor refuses configs over 11 GB VRAM or over the remaining time budget, and logs the refusal.

### 6. Planner (`planner.py`)

The planner is the LLM's brain. Each iteration it reads a **compressed state**, not the full history:

- the profile summary
- the leaderboard (the top 5 rows plus the last 3 attempts)
- a diagnostic block
- the remaining budget
- the list of failed configs

The diagnostic block contains the per-class F1 and recall of the incumbent, the confusion-matrix top 3 confusions, the train vs validation gap, a learning-curve slope (score at 25/50/100% data), and calibration.

The planner's output is strict JSON:

```json
{"hypothesis": "minority class 3 recall is 0.41; reweighting should lift macro-F1",
 "evidence": ["per_class.recall[3]=0.41", "class_share[3]=0.04"],
 "action": "menu",
 "config": {"family": "gbdt", "imbalance": "weights", "threshold_opt": true},
 "expected_delta": 0.015,
 "stop": false}
```

`action` ∈ {`menu`, `codegen`, `stop`}. Each round makes **two independent proposals** in separate calls, which reduces anchoring. The executor runs the one with the higher `expected_delta / est_minutes`, and the other is queued.

### 7. Executor and sandbox (`executor.py`)

Every experiment runs in a **fresh subprocess**:

- `subprocess.run([...], timeout=t_kill)`
- `resource.setrlimit(RLIMIT_AS, 28 GB)` on Linux
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `CUDA_VISIBLE_DEVICES=0`
- network disabled with `unshare -n` (Linux), or blocked by firewall

`t_kill = 2.5 × estimated_minutes`, capped by the remaining time.

**On CUDA out-of-memory:** retry once with half the batch size and gradient accumulation ×2. If it fails again, the config is marked `failed:oom` and the planner sees that.

**Outputs per experiment:** `oof.npy`, `test_pred.npy` (probabilities), `cv.json` (per-fold scores) and `log.txt`. A leaked CUDA context can never poison the next run.

### 8. Codegen escape hatch (`codegen.py`)

This is the part that is visibly the LLM's own work. It is triggered when the planner chooses `action: codegen`, typically for a custom feature, an augmentation or a loader.

- **Interface:** the LLM must write exactly one of three function signatures:
  - `make_features(df_train, df_test) -> (X_tr, X_te)`
  - `augment(img) -> img`
  - `load(task_dir) -> TaskSpec`
- **Gates, in order:**
  1. AST parse.
  2. Import allow-list: numpy, pandas, sklearn, scipy, torch, torchvision, PIL, re, math.
  3. A dry-run on 2% of the data within 60 s.
  4. Shape and NaN checks.
  5. The full CV run.
  6. A paired-fold win over the incumbent.
- Up to 3 repair attempts. Each repair gets the traceback **truncated to 40 lines**, never the whole log.
- Every attempt is saved as `codegen/attempt_k.py` with its outcome. These files are evidence for the design grade.

### 9. Evaluator and selection (`evaluate.py`)

- **Holdout:** carve 10% of train off at minute 0, stratified (15% if under 5k rows). No experiment ever sees it. It is used once, at the end.
- **Acceptance:** a candidate replaces the incumbent only if the mean of the paired per-fold differences is above 0 and the 80% one-sided t-interval excludes 0. This beats "1 fold-std" on small data, as the council found.
- **Final pick:** among all accepted candidates and stacks, take the simplest whose CV score is within 1-SE of the best. Simplicity order: linear < gbdt < embed < finetune < stack. Then score it on the holdout. If the holdout drops more than 2 SE below CV, fall back to the floor and log `overfit_guard`.
- **Threshold and calibration:** for F1, MCC and kappa metrics, tune the decision threshold (or per-class weights) on OOF predictions only.
- **Final refit:** retrain the chosen pipeline on train plus holdout with the same config and seeds. For fine-tuned models, average the 5-fold models' test predictions instead, to save time.

### 10. Ledger and budget governor (`ledger.py`)

- `llm_calls.jsonl`: one line per call with `ts`, `call_id`, `role`, `model`, `prompt_tokens`, `completion_tokens` (both as reported by the API), `price_in_cny_per_m`, `price_out_cny_per_m`, `cost_cny`, `latency_s`, `status` and a `prompt_sha`.
- Prices come from `prices.yaml`, with a `source_url` and an `as_of: 2026-10-21` per model. Cache discounts are not applied (course rule).
- **Governor:** before each call, `spent + worst_case(next_call) ≤ cap`. The cap is RMB 8 per attempt and RMB 19 per task across restarts.
  - At 75% of the cap, switch Pro → Flash.
  - At 90%, planner calls stop and the run goes to final selection.
- `experiments.jsonl`: one line per experiment with config, hypothesis, cv mean and SE, delta vs incumbent, accepted (yes or no), minutes, and VRAM peak.

### 11. State and resume (`state.py`)

- `run/state.json` is written atomically: write to `state.json.tmp`, call `os.replace`, then fsync.
- The run has stages: `contract → seal → profile → floor → loop[i] → select → refit → predict → package`.
- On start, if `state.json` exists, the agent resumes. Finished stages are skipped and the in-flight experiment is re-run. LLM calls are **not** replayed, because their responses are cached in `llm_cache/<call_id>.json`. That cache is what prevents double-billing.
- A watchdog wrapper (`run_forever.sh`, or a Windows Task Scheduler entry) restarts the entry point if it dies, up to 3 times.

### 12. Packager (`package.py`)

This produces exactly what the course asks for:

- `predictions.csv` in the announced format
- `solution/` holding `predict.py`, `model/` and `preprocess.pkl`, which runs standalone with no LLM
- `logs/` holding the ledger, experiments, state and codegen attempts
- `run_report.md`, auto-generated: the decisions timeline, leaderboard, cost total and ablation numbers

As a last step, it runs `predict.py` once in a fresh subprocess and diffs its output against `predictions.csv`. The run fails loudly if they differ.

## LLM layer

A full run makes about 38 LLM calls and costs about RMB 0.9 at the post-cut V4-Pro price, or RMB 2.7 at the pre-cut price. The governor caps each attempt at RMB 8, which leaves 3× headroom for retries.

The budget is not the constraint. Its job is to make the decision log rich enough to earn the 30% design grade.

### Model roles and calls per run

Prices are per million tokens at 7.1 CNY/USD. V4-Flash costs ¥1.0 in and ¥2.0 out. V4-Pro costs ¥3.1 / ¥6.2 post-cut, or ¥12.4 / ¥24.7 pre-cut. Confirm the official price as of 2026-10-21 and put it in `prices.yaml`.

| Role | Model | Calls | Tokens in / out per call | Cost post-cut | Cost pre-cut |
| --- | --- | --- | --- | --- | --- |
| Task parser (metric, columns, format) | Flash | 1 | 4k / 0.5k | ¥0.005 | ¥0.005 |
| Data analyst (profile → hypotheses) | Pro | 1 | 8k / 1.5k | ¥0.03 | ¥0.14 |
| Planner (2 independent proposals × 12 rounds) | Flash | 24 | 10k / 1.2k | ¥0.30 | ¥0.30 |
| Coder + repairer (2 hatches × 4 attempts) | Pro | 8 | 12k / 2.5k | ¥0.42 | ¥1.68 |
| Loader writer (only on an unknown format) | Pro | 0–3 | 10k / 2k | ¥0–0.17 | ¥0–0.66 |
| Run reporter (writes `run_report.md`) | Flash | 1 | 15k / 2k | ¥0.02 | ¥0.02 |
| **Total, typical run** |  | **\~38** | **\~0.4M / 0.06M** | **≈ ¥0.9** | **≈ ¥2.7** |

If the official Pro price turns out to be pre-cut and you want more headroom, move the Coder role to Flash. That gives about ¥0.6 per run, at some cost in code quality.

### Prompt rules (apply to every role)

1. **The system prompt states the hardware.** For example: "12 GB VRAM, 32 GB RAM, N CPU cores, X minutes and ¥Y left; configs above 11 GB VRAM are rejected."
2. **No raw data, ever.** The LLM sees the profile, the leaderboard, the diagnostics and up to 3 short samples per class.
3. **Compressed history.** Send the leaderboard top 5, the last 3 attempts and a list of failed configs. Never send the full transcript. This keeps planner calls at about 10k tokens no matter how long the run goes.
4. **JSON-only output.** Validate it with Pydantic. On a parse failure, make one cheap retry with the validation error. A second failure counts as `skip`.
5. **Temperature.** Use 0.7 for planner proposals, where diversity is the point, and 0.2 for code and parsing.
6. **Name no tasks.** Prompts mention only the modality, profile facts and the metric, never a dataset name. A unit test greps every prompt template for the released task names.

### Planner prompt skeleton

```text
SYSTEM: You are the experiment planner of an AutoML agent. You may only propose ONE experiment.
Choose action=menu (a config from the schema below), action=codegen (describe the function to write),
or action=stop. Every proposal needs a hypothesis grounded in the evidence lines you cite.
Hardware: {hw}. Remaining: {minutes} min, ¥{yuan}. Metric: {metric} (higher is better: {gib}).
MENU SCHEMA: {schema_json}

USER:
PROFILE: {profile_summary}
INCUMBENT: {incumbent_row}  DIAGNOSTICS: {per_class, confusions, train_val_gap, learning_curve}
LEADERBOARD (top 5): {rows}
LAST 3 ATTEMPTS: {rows with accepted/rejected + reason}
FAILED/REFUSED CONFIGS: {list}
Return JSON: {hypothesis, evidence[], action, config|codegen_spec, expected_delta, est_minutes, stop}
```

### Coder prompt skeleton

````text
SYSTEM: Write ONE Python function with this exact signature: {signature}.
Allowed imports: {allow_list}. No file I/O, no network, no prints over 20 lines.
It will be dry-run on 2% of the data within 60 s, then cross-validated.
USER: Goal: {codegen_spec}. Data facts: {profile_slice}. Previous attempt + truncated traceback (40 lines): {...}
Return only a ```python block.
````

### Stop rule (not up to the LLM alone)

The loop ends at the first of these:

- the planner returns `stop` twice in a row;
- 4 consecutive rejected experiments;
- time > 80% of `t_budget`;
- cost > 90% of the cap.

The agent then always goes to selection, so a run can never end with no output.

## Repository layout and interfaces

The repo is one package with one command. `superagent run <task_dir> --out <run_dir>` is the only thing anyone types, during rehearsals and on unseen-task day.

```text
superagent/
├── README.md                  # setup, one command, expected outputs
├── requirements.txt           # pinned (pip freeze), + requirements.lock from uv/pip-tools
├── environment.yml            # optional conda env, CUDA 12.x, torch pinned
├── prices.yaml                # model -> CNY per M in/out, source_url, as_of
├── config.yaml                # caps: t_budget_min, cny_cap, vram_gb, seeds
├── superagent/
│   ├── cli.py                 # entry point, watchdog-friendly, resumes from state.json
│   ├── task.py                # TaskSpec, format detection, metric registry
│   ├── seal.py                # copy test features, hash manifest, permission drop
│   ├── profile.py
│   ├── floor/{tabular,text,image,mixed}.py
│   ├── menu.py                # Pydantic config schema + VRAM/time cost table
│   ├── pipelines/             # one runner per family (gbdt, tfidf, embed, finetune_*)
│   ├── executor.py            # subprocess sandbox, timeouts, OOM retry
│   ├── codegen.py             # gates, allow-list, attempt files
│   ├── planner.py             # prompts, proposals, stop rule
│   ├── diagnostics.py         # per-class, confusions, gap, learning curve
│   ├── evaluate.py            # paired-fold test, 1-SE pick, holdout check, thresholds
│   ├── llm.py                 # single client: retries, cache, ledger hook
│   ├── ledger.py, state.py, package.py
│   └── report.py              # run_report.md from logs
├── tests/                     # unit + fault-injection (see Testing plan)
├── bench/day1_benchmark.py
└── tasks_reserved/            # the 4–6 locked datasets (git-crypt or a separate drive)
```

### Run directory (one per task, per attempt)

```text
run/
├── manifest.json   state.json   llm_calls.jsonl   experiments.jsonl
├── sealed/test_X.*              # test features only
├── profile.json   folds.json   holdout_idx.npy
├── exp/<exp_id>/{config.json, oof.npy, test_pred.npy, cv.json, log.txt}
├── codegen/attempt_<k>.py + attempt_<k>.json
├── llm_cache/<call_id>.json     # makes resume free
└── final/{predictions.csv, solution/, run_report.md}
```

### The one LLM client everyone uses

A call that does not go through this client is a bug. Add a test that greps for `openai.` or `requests.post` outside `llm.py`.

```python
# superagent/llm.py
class LLM:
    def __init__(self, ledger, governor, prices, cache_dir): ...
    def call(self, role: str, model: str, messages: list, schema=None,
             temperature=0.2, max_tokens=2000) -> dict:
        call_id = sha256(role + model + json.dumps(messages))[:16]
        if (hit := self.cache.get(call_id)):          # resume: no re-billing
            return hit
        self.governor.check(model, est_in=count_tokens(messages), est_out=max_tokens)
        t0 = time.time()
        try:
            resp = client.chat.completions.create(model=model, messages=messages,
                       temperature=temperature, max_tokens=max_tokens,
                       response_format={"type": "json_object"} if schema else None)
            u = resp.usage                                   # API-reported, never estimated
            self.ledger.append(call_id, role, model, u.prompt_tokens, u.completion_tokens,
                               latency=time.time()-t0, status="ok")
        except Exception as e:
            self.ledger.append(call_id, role, model, 0, 0, status=f"error:{type(e).__name__}")
            raise
        out = parse_and_validate(resp, schema)
        self.cache.put(call_id, out)
        return out
```

Note: if the API bills a failed call that returned usage, log that usage. If it returned no usage, log 0 and say so in the report.

### Experiment runner contract

This contract is what makes "any stage can crash" safe.

```python
# every pipeline family implements this; executor calls it in a fresh subprocess
def run(config: dict, spec: TaskSpec, folds: list[np.ndarray], out_dir: Path) -> None:
    """Must write: oof.npy (n_train x n_classes proba), test_pred.npy, cv.json
    {"fold_scores": [...], "mean": x, "se": y, "minutes": m, "vram_peak_gb": g}.
    Must fit every transformer INSIDE the fold. Must never read run/sealed/ except
    via spec.load_test_features() at the very end."""
```

### Main loop (about 60 lines in the real code)

```python
def main(task_dir, run_dir):
    st = State.load_or_new(run_dir)
    spec  = st.stage("contract", lambda: build_task_spec(task_dir, llm))
    st.stage("seal",    lambda: seal(task_dir, run_dir, spec))
    prof  = st.stage("profile", lambda: profile(spec))
    folds = st.stage("folds",   lambda: make_folds_and_holdout(spec, seed=42))
    inc   = st.stage("floor",   lambda: run_floor(spec, folds))     # writes predictions.csv
    while not stop_rule(st):
        props = [planner.propose(st, prof, k) for k in (0, 1)]  # independent calls
        best  = max(valid(props), key=value_per_minute)
        res   = executor.run(best) if best.action == "menu" else codegen.run(best)
        st.record(best, res, accepted := paired_win(res, inc))
        if accepted: inc = res
    final = st.stage("select",  lambda: pick_1se_then_holdout(st, floor=...))
    st.stage("refit",   lambda: refit(final))
    st.stage("package", lambda: package(final, run_dir))
```

## Runtime and rehearsal budget

&#91;embedded content\]

Every run finishes well inside the 4-hour kill, so the unseen day has room for a full restart. These are estimates built from throughput figures (ResNet-50 \~300 img/s training, ConvNeXt-T \~250, DeBERTa-v3-base \~65 samples/s at length 256, LightGBM \~1.5 min per 5-fold config). Replace them with the day-1 benchmark numbers.

**Scaling.** Multiply by 1.7 on an RTX 3060 12GB and by 0.75 on an RTX 3080 12GB. With fewer than 6 CPU cores, image runs are bound by JPEG decoding. Cache decoded images once as uint8 arrays at 224 px (about 4.5 GB for 30k images) and reuse them across experiments.

**Rehearsal capacity.** One cycle over 3 released tasks is about 3.7 h, so a 10-hour night fits 2 cycles. The 8 practice sets take about 10 h (one night). The fault suite takes about 1.5 h. The ablation sweep (5 policies on 3 released + 4 practice tasks, one seed) is about 35 GPU-hours, which needs 3–4 nights in week 3. Across the four build weeks that is roughly 70 GPU-hours of planned runs against about 250 available overnight. Engineering time, not the GPU, is the bottleneck.

## Testing plan

The agent is ready when it passes all 12 fault-injection cases and has produced valid output on 8 practice datasets plus the released tasks, three times in a row with no human touch. Accuracy tuning starts only after the floor passes the fault suite.

### Layer 1: unit tests (run on every commit, under 2 min, CPU only)

- **Metric registry:** compare against sklearn on fixed arrays, including binary with string labels, multiclass, and a single-class fold.
- **Fold leakage:** fit a scaler on fold k and check that it never sees val-fold rows (record the row hashes the transformer was fit on).
- **Seal:** the agent user gets `PermissionError` on the task folder; the manifest hash changes if a test file is touched.
- **Ledger:** cost equals tokens × price to 1e-9; a crash between the call and the append is impossible, because the append happens before the parse returns.
- **Governor:** a call that would exceed the cap raises *before* the request goes out.
- **Prompt hygiene:** no released-task name or dataset filename appears in any prompt template or log line sent to the LLM.
- **Packager:** the standalone `predict.py` output is byte-identical to `predictions.csv`.

### Layer 2: fault-injection suite (nightly, about 1.5 h on the GPU)

Each case must end with a valid `predictions.csv` and a log line naming what happened.

| # | Injected fault | Expected behaviour |
| --- | --- | --- |
| 1 | Malformed CSV (mixed delimiters, BOM, a trailing comma) | Loader repairs it or falls to codegen loader; contract validates |
| 2 | 2M rows × 200 cols tabular | Profiler subsamples; GBDT uses histogram + float32; no RAM OOM |
| 3 | Text with 5k-token documents | Truncation picked by profile; no VRAM OOM |
| 4 | Images with 3% corrupt files + grayscale + mixed sizes | Corrupt files skipped and logged; channels forced to 3 |
| 5 | Extreme imbalance (1:200) with macro-F1 metric | Class weights + threshold opt; never predicts a single class |
| 6 | Leak column (ID that encodes the label) | Profiler flags it; planner's first hypothesis drops it |
| 7 | API returns 500s for 10 min | Exponential backoff; loop continues on floor; no budget burn |
| 8 | API key revoked mid-run | Loop stops cleanly; floor result packaged |
| 9 | `kill -9` during a fine-tune | Watchdog restarts; finished stages skipped; ledger shows no duplicate calls |
| 10 | Forced CUDA OOM (batch × 8) | Halve-batch retry, then `failed:oom`; run continues |
| 11 | Codegen returns an infinite loop | 60 s dry-run timeout kills it; attempt logged |
| 12 | Metric string unknown ("G-mean") | Fails at minute 0 with a clear message; or maps via the LLM parser and is unit-checked |

### Layer 3: practice datasets (the generality evidence)

Pick 12 public datasets now. Use 8 as **practice**: look at them freely and tune the agent on them. Lock the other 4 as **reserved**: nobody opens them until the 2026-11-26 code freeze, then score each once. The reserved scores are the honest estimate of unseen-task performance, and they go in the report.

| Use | Tabular | Text | Image | Mixed |
| --- | --- | --- | --- | --- |
| Practice (8) | OpenML adult, OpenML covertype (subsampled 200k), a Kaggle-style imbalanced fraud set | AG News (4-class), a non-English review set | CIFAR-10 at 224 px (subsample 30k), a medical X-ray subset | A product listing CSV with title text + price |
| Reserved (4) | One OpenML-CC18 set nobody has used | One HF text set with 10+ classes | One small fine-grained image set (≤ 10k) | — (or a second tabular) |

For every task: before you open it, write down the metric and the split exactly as the course would announce them. That rehearses the task-contract parser.

### Layer 4: ablations (the presentation's evidence slide)

Run each on the released tasks plus the 8 practice sets, with 3 seeds where time allows.

| Policy | What it shows |
| --- | --- |
| Floor only (no LLM) | The baseline the agent must beat |
| Random menu policy, same budget | Whether the LLM's choices beat chance |
| Agent without diagnostics in prompt | Whether feedback actually drives improvement |
| Agent without codegen hatch | What the escape hatch adds |
| Full agent | The submission |

Report the mean delta over the floor and the win rate vs random. If the full agent doesn't beat random on at least 60% of tasks, that is kill criterion K3.

## Build schedule

&#91;embedded content: Build schedule · Nov 7 to Dec 11, 2026 · dates after Dec 3 assumed\]

Each week ends with a gate. A missed gate triggers its kill criterion, not overtime. The code freezes on Nov 26, so the last week goes to scoring the reserved sets, the report and the presentation, never to new features.

| Week | A · harness and infra | B · models and pipelines | C · LLM layer and report | Exit gate (all must pass) |
| --- | --- | --- | --- | --- |
| 1 · Nov 7–14 | Day-1 benchmark; `task.py`, `seal.py`, `state.py`, `ledger.py`; tabular floor | Text and image floors; frozen-feature cache; `pipelines/gbdt` | `llm.py` client + governor + cache; `prices.yaml`; planner v0 (menu only) | One command runs a tabular, a text and an image practice set end to end; the ledger matches the billing page |
| 2 · Nov 14–21 | Executor sandbox + OOM retry; watchdog; fault cases 1–6 | Fine-tune runners (DeBERTa, ConvNeXt); `diagnostics.py` | Codegen gates + attempt files; S2 hypothesis prompts; **K2 test on Nov 13** | Fault cases 1–6 pass; all 8 practice sets produce valid output; K2 decided |
| 3 · Nov 21–25 | Fault cases 7–12; `package.py` + `verify` | S5 portfolio + stacker; ablation runs (5 policies) | Run reporter; report draft sections 1–4 | All 12 fault cases pass; K3 decided; released tasks run 3× with no human touch |
| 4 · Nov 26 – Dec 3 | Tag v1.0; clean-clone reproduction of one task | Final released-task runs from the tag; result files | Score the reserved sets once; report.pdf; slides; AI usage statement | The submission checklist is all ticked by Dec 3 18:00 |
| 5 · Dec 4–11 | Unseen-day machine prep (T−2 list) | Mock Q&A on each other's modules | Presentation | Unseen-task runbook followed; predictions + logs in by hour 6 |

Daily rhythm: 15 minutes of standup on the previous night's run log. Every night the GPU runs the fault suite plus one practice or released cycle, so every morning starts with fresh evidence.

## Unseen-task day runbook

You have 24 hours. The agent needs at most 4 hours per attempt. After you type one command, every human action allowed is on the left of this list; everything on the right is forbidden.

| Allowed (operating the system) | Forbidden (developing the solution) |
| --- | --- |
| Download the task, unzip it, place it in `tasks/unseen/` | Editing any code or config other than the path |
| Run `superagent run tasks/unseen --out runs/unseen_a1` | Choosing models, features or what to try next |
| Restart the same command after a power or network failure (it resumes) | Picking which run's predictions to submit by test feel |
| Submit `final/predictions.csv` + the `logs/` folder | Looking at the test set or uploading partial predictions to check them |

If your group wants a stricter reading, ask the TA in week 1 whether a human restart after a hardware failure counts as intervention. Log the answer in the report.

### Timeline

- [ ] **T−2 days:** run `bench/day1_benchmark.py` and the full fault suite on the frozen tag. Confirm the API key, its balance and `prices.yaml`. Make sure the machine has 100 GB free disk and that sleep and Windows Update are disabled.
- [ ] **T−0, minute 0:** download the task; `git rev-parse HEAD` must equal the frozen tag; start the run inside `tmux` (or as a scheduled task) with the watchdog.
- [ ] **Minute 20:** check that `final/predictions.csv` exists from the floor. Copy it somewhere safe. This is your insurance submission.
- [ ] **Hour 1–4:** do not touch anything. Only watch `state.json` and `llm_calls.jsonl`.
- [ ] **On crash:** re-run the *same* command. It resumes. If it fails the same way twice, submit the floor `predictions.csv` and the logs, and explain the failure in the submission note.
- [ ] **Done:** run `superagent verify runs/unseen_a1`. It re-runs `predict.py` standalone, checks row count and ID order, sums the ledger and checks the manifest hashes. Then submit.
- [ ] **Submit by hour 6**, not hour 23. The remaining hours are only for a restart.

### Budget arithmetic for the day

The RMB 20 cap covers *every* call made for this task, including retries and restarts. Attempt 1 is capped at ¥8 and a restart resumes with ¥19 − spent. Two full attempts at the typical ¥0.9–2.7 each stay far below the cap.

## Report, presentation and submission

Sixty percent of the grade (design 30 + presentation 30) depends on showing that the LLM's decisions caused the improvements. Every artifact below is built to show that, and most of it is generated automatically from the logs.

### report.pdf (8–10 pages)

1. **Problem and constraints.** Half a page.
2. **System design.** The architecture diagram, the run lifecycle, and why the floor comes before the LLM.
3. **Autonomy and feedback loop.** The planner's diagnostics, the hypothesis → experiment → accept/reject cycle, and one annotated decision trace per modality, copied from `experiments.jsonl`.
4. **Safeguards.** The test seal with its hashes, the paired-fold acceptance rule, the 1-SE pick, the holdout check, and resume.
5. **Results.** The released tasks, the 4 reserved datasets scored once, the ablation table, and a cost table built from the ledgers (tokens and ¥ per task).
6. **Limitations and failures.** Every failed codegen attempt category, plus the gap between CV and holdout.
7. **Reproducibility.** The frozen tag, seeds, pinned environment and the one-command run.
8. **AI tool usage statement.** Separate file, also as an appendix.

### Presentation (assume 10–12 min + Q\&A; confirm the length)

| Slide | Content | Owner |
| --- | --- | --- |
| 1 | One sentence: an agent that ships a valid model in 20 min and improves it with evidence | C |
| 2 | Architecture diagram (the one in this doc) | A |
| 3 | A live or recorded decision trace: hypothesis → config → paired-fold result → accept | C |
| 4 | Codegen escape hatch: a real attempt, its gates, its outcome | B |
| 5 | Safeguards: the seal, the ledger, the selection rule | A |
| 6 | Ablation: floor vs random vs agent, on all tasks | B |
| 7 | Cost and time per task, from the ledger | A |
| 8 | Reserved-dataset results + honest limitations | C |

Q&A prep: every member must be able to explain any module and redraw the main loop from memory. Run a 30-minute mock Q&A on 2026-12-02 where members grill each other on the parts they didn't build.

### Submission checklist (due 2026-12-03 23:59)

- [ ] Source code at the frozen git tag, one entry point `superagent run`
- [ ] `requirements.txt` (pinned) + `README.md` (setup, the command, the expected outputs)
- [ ] For each released task: `solution/` (standalone `predict.py` + model + preprocessing) and `predictions.csv`
- [ ] `report.pdf`
- [ ] Logs per task: `llm_calls.jsonl`, `experiments.jsonl`, `state.json`, `manifest.json`, `codegen/`, `run_report.md`
- [ ] Cost summary table matching the ledgers, reconciled against the provider billing page within 5%
- [ ] AI tool usage statement
- [ ] All reported results produced by the frozen tag (re-run one released task from a clean clone to prove it)

## Risks and kill criteria

The risks that cost the most marks are the ones that silently void a result: leakage, a ledger mismatch, and no output. Each one has a structural guard, not a reminder.

| Risk | Grade at stake | Guard in the design | Early signal |
| --- | --- | --- | --- |
| Test leakage (transductive fit, early stop on test) | Whole task void | OS-level seal; fit-inside-fold unit test | Manifest hash change; CV ≫ holdout |
| No output on unseen day | 10% + design story | Floor writes predictions at minute 20; watchdog | Fault cases 7–10 failing |
| Ledger ≠ provider bill | Spot-check deduction | Single client; API-reported usage; failed calls logged | Reconcile gap > 5% after any dry run |
| "Not autonomous enough" | Up to 30% design | Diagnostics-driven planner, codegen hatch, ablation vs random | Agent ≈ random on ablation |
| Overfitting the agent to released tasks | 10% unseen | 4 reserved datasets, scored once after freeze | Released gains don't show on practice sets |
| GPU is slower than assumed (an RTX 3060) | Fewer rehearsals | Time costs read from the benchmark, not hard-coded | Day-1 benchmark img/s below 150 |
| Unknown data format | 10% unseen | Contract + codegen loader + validation | Fault case 1 failing |
| Price table wrong on 21 Oct | Compliance | `prices.yaml` with source URL; assume the highest tier | Official page differs |
| Team member leaves or falls behind | Schedule | Modules have owners *and* a reviewer | Weekly gate missed |

### Kill criteria (each triggers a pre-agreed change, no debate)

- **K1 (2026-11-07):** the benchmark shows an RTX 3060 → multiply runtimes ×1.7, drop DeBERTa-base from the menu, set `t_budget` to 4 h.
- **K2 (2026-11-13):** the sandboxed Flash codegen crash rate is **below 15%** on the 8 practice sets → promote codegen from escape hatch to an equal action in the planner (council Strategy 4, floor kept).
- **K3 (2026-11-21):** the full agent beats the random policy on fewer than 60% of tasks → add the second diagnostic round (per-slice errors for tabular, per-length-bucket errors for text) and rewrite the planner prompt before anything else.
- **K4 (any dry run):** the ledger and the billing page differ by more than 5% → stop feature work and fix logging that day.
- **K5 (2026-11-20):** the floor fails any fault-injection case → freeze accuracy work until all 12 pass.
- **K6 (2026-11-26):** a reserved-dataset run produces no valid output → no new features. The last week goes only to robustness.
