# SuperAgent — Tiered Build Strategy

Nov 16, 2026 · @Aliusinzan

Nothing from the Nov 6 plan or the combined playbook is cut. Everything is placed in one of seven tiers, ordered so that the agent is submittable from the end of Tier 1 and every later tier only adds marks. One Claude Code session builds on the main device, the second device and the course-provided GPU run jobs over SSH, and each tier ends at a gate that must pass before the next begins.

## What changed in this revision

This version adds the course-provided rented GPU as a third machine and adopts the parts of the plan review that fix contradictions or unsettled rules. It does not adopt the review's advice to drop work: every tier stays, but optional work can no longer block a gate.

| Change | Where | Why |
| --- | --- | --- |
| Course GPU added as a third machine | Sections 2, 3, 4, 9, 10 | More evidence runs, and a Linux machine for a clean-clone check |
| Tier 1 renamed the runnable baseline; the minimum project target is now Gate 2A | Sections 1, 6 | A fixed baseline produces predictions but shows no autonomy, which is 30% of the grade |
| Tier 2 split into 2A (minimum autonomous core) and 2B | Section 6 | Puts the smallest real feedback loop on the critical path |
| Work classed as essential, next or optional | Section 1 | Optional modules never hold up a gate or the freeze |
| One persistent cost ledger per task; attempt caps can never exceed it | Sections 6, 9 | The assignment's RMB 20 is per evaluation task, not per attempt |
| Token counts reconciled with the platform, not money | Sections 6, 9 | Course cost uses uncached list prices, so the bill will differ |
| Disputed model families made conditional | Sections 4, 5 | The TA has not yet said whether pretrained encoders are allowed |
| Candidate freeze separated from submission freeze | Sections 8, 12 | The earlier kill criteria asked for changes after the freeze |
| Data-split contract written down | Section 5 | Says which data may be used for fitting, selection, refit and scoring |
| Generality tests beyond name filtering | Section 5 | Renamed, reordered and resized copies of each task must route the same way |
| Seven small corrections | Sections 3, 6, 7 | Measured memory limits, metric direction, heartbeats, corrupt test rows, acceptable failure, sandbox definition, deadline |
| Unseen-day recovery moved into the program | Section 10 | The operator should not choose which result to submit |

## 1. How the tiers work

A tier is a slice of the full plan that ends with a working, submittable agent that is strictly better than the one before it. The order is by value to the grade, so if time or usage allowance runs out, what is left unbuilt is always the least valuable part.

### The five rules

1. **Nothing is cut.** Every component, strategy, test, dataset and ablation from the earlier documents has a tier. Section 11 lists them all.
2. **A tier ends at a gate, not a date.** The gate is a list of tests that pass or fail. The next tier does not start until the gate passes, even if the calendar says it should.
3. **Every tier from 1 onward leaves a runnable agent, and from Gate 2A a submittable one.** After each gate, tag the commit. If everything stops that day, the last tag is what you submit.
4. **The second device never waits.** While Claude Code builds one tier on the main device, the second device runs tests and experiments on the previous tier's tag.
5. **Usage allowance goes to building, never to waiting.** Claude Code starts a GPU job, moves on, and reads a short status file later.

### The tiers at a glance

| Tier | Name | What it adds | What you could submit after it | Grade it protects | Build effort (my estimate) |
| --- | --- | --- | --- | --- | --- |
| 0 | Setup and decisions | Environments, repo, job runner, TA answers, prices | Nothing yet | All of it; wrong assumptions here waste later tiers | 2 to 3 hours of your time |
| 1 | Runnable baseline | Loaders, seal, profiler with structure detectors, split-mirroring folds, floors for every modality, packaging | A deterministic agent that solves both sample tasks correctly with no LLM | Released and unseen performance (30%), reproducibility (10%) | 3 to 4 working days |
| 2 | Autonomous loop | LLM client and ledger, menu, planner, diagnostics, hypotheses, schema engineer, selection rule, stacker | The `hybrid+` agent: a real feedback-driven loop with a cost ledger | Design and autonomy (30%) | 4 to 5 working days |
| 3 | Hardening | Sandbox limits, codegen with gates, watchdog, OS-level seal, the full fault suite | An agent that survives bad inputs, crashes and outages unattended | Unseen task (10%), reproducibility (10%) | 2 to 3 working days |
| 4 | Stretch strategies | Portfolio mode, random-policy mode, knowledge injection, codegen tree search | The same frozen mode, plus the extra modes needed for ablations | Design and presentation evidence | 3 to 5 working days |
| 5 | Evidence | Practice and reserved datasets, ablation matrix, final released-task runs, cost reconciliation | Results tables and logs generated from the frozen tag | Released performance (20%), report quality | Mostly GPU hours; about 1 day of scripting |
| 6 | Deliverables | Report, slides, AI usage statement, README, unseen-day runbook, mock Q&A | The submission itself | Presentation (30%), report | 2 to 3 days, mostly yours |

### What the estimates add up to

Tiers 1 to 4 total roughly 12 to 17 working days of building, against 13 calendar days to a Nov 29 freeze. On a Pro plan, with five-hour and weekly usage limits, I do not expect all of Tier 4 to be built in time. That is what the ordering is for: Tiers 1 to 3 are the agent you need, and Tier 4 is where a shortfall should land. If you want all seven tiers done, the lever is more Claude Code capacity (teammates' accounts, usage credits or a larger plan), not a different plan.

### Essential, next and optional

Nothing is removed, but each module now has a class, and only essential work can hold up a gate.

| Class | What it covers | Modules |
| --- | --- | --- |
| Essential | Task loading and metrics, the baseline, the minimum autonomous loop, automatic selection and packaging, the task-level cost ledger, test isolation, basic recovery, a clean-clone check, required deliverables | Tier 1; Tier 2A (2.1, 2.2, 2.4, 2.5 for non-neural families, 2.10, 2.11, 2.13); 3.5, 3.6, 3.7; fault cases 7 to 10 and 12; Tier 6 |
| Next | Diagnostics and slices, schema engineer, stacker, neural families, structure detectors beyond the first five, the rest of the fault suite, codegen for loaders and features, the hardened seal, a five-arm ablation | Tier 2B; the rest of Tier 3; arms 0, 1, 3, 5, 6 |
| Optional | Portfolio mode, whitelist mode, knowledge injection, multilabel guard, codegen tree search, the remaining ablation arms | Tier 4; arms 2, 4, 7, 8, 9 |

The minimum project target is Gate 2A plus the essential parts of Tiers 3 and 6. If a stop date arrives, optional and then next modules leave the build queue before anything else changes.

## 2. Roadmap

&#91;embedded content: Tier roadmap · three machines, five date bands, the freeze marked\]

Read each column top to bottom: the main device builds a tier while the second device and the course GPU test and measure the previous tag. The accented box is the code freeze. Dates assume a Dec 3 deadline, which is not yet confirmed.

| Dates | Main device builds | Second device (RTX 3060) | Course GPU | Gate |
| --- | --- | --- | --- | --- |
| Nov 16 | Tier 0 | Job runner tested | Access set up, weights cached | Gate 0 |
| Nov 17 to 20 | Tier 1 | Unit tests and both sample tasks nightly; floors on practice sets | Day-1 benchmark; clean-clone run on Linux | Gate 1, `v0.1` |
| Nov 21 to 23 | Tier 2A, the minimum autonomous core | Fault cases as they are written | Fine-tuning benchmarks | Gate 2A, `v0.2a` |
| Nov 24 to 25 | Tier 2B | Practice sets with the loop | Practice sets with the loop | Gate 2, `v0.2` |
| Nov 26 to 27 | Tier 3 | Full fault suite nightly | Early ablation arms from tags | Gate 3, `v0.3` |
| Nov 28 to 29 | Tier 4 | Each new mode on practice sets | Early ablation arms | Gate 4, candidate freeze `v1.0` |
| Nov 30 to Dec 2 | Tier 6 tables and figures | Final released-task runs; standby | Tier 5: full ablations, reserved sets | Gates 5 and 6 |
| Dec 3 | Submit by 18:00 |  |  | Submission freeze |

## 3. Operating model

One Claude Code session works on the main device and treats the second device as a pair of hands reached over SSH. This was tested today: a 10-minute job started through Task Scheduler on the second device survived the SSH connection closing and finished with result 0.

### The two devices

|  | Main device | Second device (`gpu2`) |
| --- | --- | --- |
| GPU | RTX 3070 | RTX 3060, about 10 GB usable (1.6 GB was in use while idle) |
| Role | Claude Code builds here; quick tests and sample-task runs | Long jobs: fault suite, practice sets, ablations, final runs |
| Agent | One Claude Code session, native Windows | None |
| Shell reached over SSH | Not applicable | PowerShell 5.1 (use `;` not `&&`; scripts are `.ps1`) |
| Must stay | Awake, proxy up | Awake, signed in (screen lock is fine), proxy up |

### The course GPU

The course-provided rented GPU is a third worker for evidence runs and, if it runs Linux, the place to prove the agent works outside Windows. I do not have its details yet, so fill in this table before Tier 1 and adjust the commands below.

| To record | Value |
| --- | --- |
| GPU model and memory |  |
| Operating system and how you connect (SSH host, port, user) |  |
| Hours or credit allowance, and whether it is shared with teammates |  |
| Whether files survive when the instance is stopped or released |  |
| Whether it can reach the DeepSeek and Qwen APIs, the model mirror and your git remote |  |
| Whether it may be used for reported runs and for the unseen task |  |

What it is for:

- **Evidence at scale.** Ablation arms, practice sets and fine-tuning benchmarks, which are the bulk of the GPU hours.
- **A Linux clean-clone check.** Graders may reproduce on Linux. One full run there from a fresh clone tests the README and exposes Windows-only assumptions.
- **A possible machine for the unseen task,** only if the TA allows it and the instance is guaranteed for the whole 24-hour window. Otherwise the unseen task runs on the main device.

What stays off it:

- **Claude Code.** It keeps running on the main device and reaches the course GPU the same way it reaches the second device.
- **Test labels.** They stay in the vault on the main device. Scoring happens there.
- **Secrets in files.** The API key is set as an environment variable on the instance, never committed.

Commands, assuming Linux and an SSH alias `cgpu`:

```
# queue and start (detached)
ssh cgpu "cd ~/superagent && git pull && nohup bash jobs/run_job.sh > /dev/null 2>&1 &"

# check
ssh cgpu "cat ~/superagent/runs/status.json"

# fetch a small result file
scp cgpu:~/superagent/runs/<run>/summary.json .
```

Rules for a rented machine:

- **Same runner contract.** `jobs/run_job.sh` mirrors the PowerShell runner: queue file, lock, heartbeat, one summary per run.
- **Record its hardware.** Run the day-1 benchmark there too. Every run's log names the machine, because runtimes and memory limits differ and the report must say where each result came from.
- **Do not size the agent to it.** If it has more memory than your own cards, the frozen config still has to finish on the machine that will run the unseen task.
- **Push summaries before stopping it.** If storage is wiped on release, anything not pushed is lost.
- **Track the allowance.** The runner appends start time, end time and GPU-hours to `runs/gpu_hours.csv`, and the instance is stopped when its queue is empty if stopping saves allowance.

### The job protocol for the second device

Everything Claude Code needs is four commands, written into `CLAUDE.md` so it never has to rediscover them.

```
# queue and start
ssh gpu2 "Set-Location C:\superagent; git pull; schtasks /run /tn sa_job"

# check (one short read)
ssh gpu2 "Get-Content C:\superagent\runs\status.json"

# fetch a small result file
scp gpu2:C:/superagent/runs/<run>/summary.json .

# stop everything
ssh gpu2 "schtasks /end /tn sa_job"
```

How the pieces behave:

- **`jobs/queue.json`** is a list of commands in the repo. Claude Code edits it and pushes; the second device pulls it.
- **`jobs/run_job.ps1`** is what the `sa_job` task runs. It takes the queue, runs each command in order, and writes each job's output to its own log.
- **`runs/running.lock`** is created at start and removed at the end. If it exists, `run_job.ps1` exits at once, so a repeated start can never launch a second training run on the same GPU. The test today showed the agent can issue a start three times.
- **`runs/status.json`** is rewritten after every job: queue position, current command, last job's exit code, start time and a heartbeat timestamp. It is the only thing Claude Code reads routinely.
- **`runs/<run>/summary.json`** holds the scores, runtime and cost of one finished run. Summaries are small and are committed to a `results` branch; full run folders stay on the second device.

The heartbeat is written every 60 seconds by a background timer while a job runs, not only when a job finishes. A heartbeat older than five minutes therefore means the runner is dead, even in the middle of a three-hour fine-tune.

### Rules for spending the usage allowance

- **One session, one module.** Start a fresh session for each module in `PLAN.md`. Long conversations are re-read on every turn.
- **Specs before sessions.** Each module's interface and acceptance test is written in `PLAN.md` before the session starts, so the allowance is spent on code.
- **Never read a training log.** Read `status.json` and `summary.json`. If a job failed, read the last 30 lines of its log and nothing more.
- **Poll every 30 to 60 minutes at most,** and only when the result changes what to build next.
- **Queue the night.** Before you stop for the day, queue the fault suite and the next batch of experiments as one list.
- **Stop on repeated failure.** If an acceptance test fails three times, Claude Code writes a note in `BLOCKED.md` and moves to the next module.
- **Use `/goal` in auto mode for a module,** with the goal stated as "the acceptance tests for module X pass". Its doc page says it keeps working until a model confirms the condition is met or judges it impossible.

### Rules that protect the result

- **Test labels are not in the project folder** on either device. They live in a separate vault folder (Tier 1 for the simple version, Tier 3 for the access-controlled version).
- **Every module lands as its own commit** with its tests passing. A red test suite blocks the next module.
- **Development runs use the LLM response cache,** so re-running a task costs no DeepSeek or Qwen tokens.
- **You read every module the day it lands.** Each team member is graded on explaining the system, and unreviewed code is where silent leakage bugs hide.

## 4. Tier 0. Setup and decisions

Tier 0 is everything that needs a human, an administrator prompt or an outside answer, done once so that Claude Code never stalls on it. SSH between the devices is already working, so about half of this tier is done.

### Decisions to get today

- [x] **Confirm the submission deadline.** Every date in this document assumes Dec 3, 23:59, taken from the Nov 6 plan. **TA answer 2026-11-17 (email): Dec 3, 2026, 23:59 Beijing time.**
- [ ] **Send the six TA questions** in section 13. The answer on pretrained encoders decides which model families Tier 2 builds.
- [ ] **Confirm official prices as of Oct 21** on the DeepSeek and Alibaba Cloud pricing pages, and write them into `prices.yaml` with the page address and date.
- [ ] **Get the API key and model names** from the HKUST(GZ) platform, and check that the usage page shows token counts you can reconcile against.
- [ ] **Assign a reviewer per tier.** Whoever did not drive the build reads the code that day.

### Both devices

- [ ] Same Python version (3.11) and a virtual environment at `C:\superagent\.venv`
- [ ] PyTorch installed with the CUDA build, and `torch.cuda.is_available()` returns true
- [ ] Repo cloned to `C:\superagent` from one private remote; both devices can pull
- [ ] Sleep and hibernate set to "never"; Windows Update restarts paused until Dec 4
- [ ] Clash rules send LAN addresses and the DeepSeek, Qwen, campus API and model-mirror domains direct, with a fallback proxy group for everything else
- [ ] Sample-task train and val files, plus test features with the label column removed, in `C:\sa_data\tasks\`, visible to the project
- [ ] Test labels (and the original labelled test files) in `C:\sa_vault\`, outside the project, and not mentioned in `CLAUDE.md` as something to open

### Second device only

- [ ] Permanent scheduled task: `schtasks /create /tn sa_job /tr "powershell -NoProfile -ExecutionPolicy Bypass -File C:\superagent\jobs\run_job.ps1" /sc once /st 00:00 /it /f`
- [ ] Signed in and left signed in
- [ ] The twelve public datasets downloaded: eight practice sets unpacked, four reserved sets left in a password-protected archive whose password only you hold

### Course GPU

- [ ] Fill in the details table in section 3
- [ ] Key-based SSH from the main device, with an alias `cgpu`; `ssh cgpu nvidia-smi` returns with no prompt
- [ ] Repo cloned, requirements installed, API key set as an environment variable
- [ ] `jobs/run_job.sh` runs a two-command dummy queue detached, and survives the SSH connection closing
- [ ] Train and val files and label-free test features copied over; no test labels
- [ ] Ask the TA whether results produced on rented hardware may be reported, and whether the unseen task may run there

### Repo scaffolding (first Claude Code session, about an hour)

| File | Contents |
| --- | --- |
| `CLAUDE.md` | Project rules: the four SSH commands, PowerShell syntax on `gpu2`, never open the vault, never read full logs, commit per module, stop after three failures |
| `PLAN.md` | Every module in this document with its interface and acceptance test, grouped by tier, each with a checkbox |
| `BLOCKED.md` | Empty; Claude Code writes here when a module fails three times |
| `config.yaml` | Time budget, cost caps (¥16 per attempt, ¥18 per task), VRAM limits per device, seeds, `strategy: hybrid+` |
| `prices.yaml` | Model name, input and output price, source address, as-of date |
| `setup.ps1` | Installs requirements and downloads every model weight on every menu into a local cache, through a mirror |
| `jobs/run_job.ps1`, `jobs/queue.json` | The job runner from section 3 |

### Model weights to cache in `setup.ps1`

Text: `bge-small-en-v1.5`, `bge-m3`, `e5-base`, `deberta-v3-small`, `deberta-v3-base`, `Qwen3-Embedding-0.6B`. Image: DINOv2 ViT-S/14 and ViT-B/14, ConvNeXt-Tiny, CLIP ViT-B/16, ResNet-50, EfficientNet-B2. Tabular: TabPFN. Experiments run with the network blocked, so a weight that is not cached is a model that cannot run.

### Gate 0

- `ssh gpu2 "schtasks /run /tn sa_job"` runs a two-command dummy queue and `status.json` shows both finished.
- `setup.ps1` completes on both devices and a test script loads every cached model with the network disabled.
- `prices.yaml` has a source and date for every model.
- The TA questions are sent.

Gate 0 does not wait for the TA's answer on pretrained encoders. Weights for the disputed families (DeBERTa, DINOv2, CLIP, ConvNeXt, TabPFN and the embedding models) are cached, but those families stay switched off in `config.yaml` until the answer arrives. `prices.yaml` also records, for the two LLM roles, the exact model identifier, its release date and the page that shows its official price.

## 5. Tier 1. The runnable baseline

Tier 1 builds a complete agent with no LLM in it: one command takes a task folder and writes a correct, reproducible prediction file. It comes first because it fixes the two results that are currently wrong (chance-level accuracy on the headline task, and the fold scheme) and because everything later runs on top of it.

### Modules

| # | Module | What it does | Design choices | Acceptance test |
| --- | --- | --- | --- | --- |
| 1.1 | `bench/day1_benchmark.py` | Measures training and inference throughput for one model per family on each GPU, writes `hardware.json` | Every time and memory estimate later reads this file, so nothing is hard-coded to a 3070 | Runs on both devices; the 3060 file records about 10 GB usable |
| 1.2 | `task.py` | Turns a task folder into one `TaskSpec`: modality, paths, target, classes, metric, `val_path` | Readers for CSV, TSV, Parquet, JSON lines, `.npy` and `.npz` (object arrays loaded in a subprocess), image folder per class, image folder with a label CSV, zip of any of these; labels may be a separate file; metric and target found by a rule-based README parser | Both sample tasks load with row counts 8,301 / 940 / 3,232 and 8,117 / 2,030 / 2,537; an unknown metric name fails at minute 0 |
| 1.3 | Metric registry (in `task.py`) | Accuracy, balanced accuracy, macro, micro and weighted F1, ROC-AUC binary and one-vs-rest, log loss, MCC, Cohen's kappa | Each entry carries `needs_proba` and `greater_is_better` | Matches scikit-learn on fixed arrays, including string labels and a single-class fold |
| 1.4 | `seal.py`, simple version | Copies test features only into `run/sealed/`, strips any target column, writes SHA-256 hashes of every input to `manifest.json` | Labels never enter the run folder; the hardened version comes in Tier 3 | No target column in `sealed/`; touching a test file changes the manifest check |
| 1.5 | `profile.py` | Per-modality fact sheet of 2 to 4 thousand tokens: types, missing values, cardinality, class balance, length or size distributions, leak suspects, three short samples per class | Mixed tables detected by average token length above 8 and high uniqueness | Profiles of both sample tasks match section 1 of the playbook |
| 1.6 | `structure.py`, first five detectors | Parallel inputs, antisymmetry, recurring entities (values and pair components), constants and complementary columns, missing-as-signal | Pure statistics, written to `structure.json`; each detector has a synthetic test set | Task A: pair, antisymmetric, 6,148 groups, 0% val overlap. Task B: one constant, one complementary pair, five columns with missing values |
| 1.7 | `folds.py` | The split-mirroring rule, the holdout, repeated folds for cheap models | Grouped when val entities are unseen, stratified random when they are seen, cross-checked against the floor's train-to-val score; 10% holdout (15% under 5k rows) carved with the same scheme; `folds.json` saved | Task A gets grouped folds with no group in two folds; Task B gets stratified folds |
| 1.8 | `floor/` | One floor per route: tabular (LightGBM, native categoricals), text (word and char TF-IDF with logistic regression), pair (difference features, no intercept, both orders averaged), image (frozen DINOv2-S features with logistic regression), mixed (LightGBM on tabular columns plus TF-IDF SVD of text columns) | Routed by structure first, modality second; transformers fitted inside each fold | Cross-validated accuracy within 1 point of 67.8% on Task A and 75.8% on Task B; the image floor runs on one practice set |
| 1.9 | `executor.py`, basic | Runs each experiment in a fresh subprocess with a timeout; on a CUDA memory error, halves the batch and doubles accumulation once | Runner contract: every family writes `oof.npy`, `test_pred.npy`, `cv.json`, `log.txt`; data loaders guarded for Windows process spawning | A forced memory error is retried and then marked `failed:oom`; a hung job is killed at its timeout |
| 1.10 | `evaluate.py`, basic | Per-fold scores, mean and standard error, threshold tuning on out-of-fold predictions for F1, MCC and kappa | Records the row hashes each transformer was fitted on | The fold-leakage test proves no validation row reached a fitted transformer |
| 1.11 | `state.py` | Atomic `state.json`, named stages, resume | Write to a temp file, then `os.replace` | Killing the process mid-stage and re-running the same command skips finished stages |
| 1.12 | `package.py` | Writes `predictions.csv`, a standalone `solution/` with `predict.py`, the model and preprocessing, and `run_report.md` from the logs | Re-runs `predict.py` in a fresh process and compares | Standalone output is byte-identical to `predictions.csv` |
| 1.13 | `cli.py` | `superagent run <task_dir> --out <run_dir>` and `superagent verify <run_dir>` | One entry point, no prompts | A clean clone runs both sample tasks from one command each |

### Conditional dependencies

The image floor in module 1.8 uses frozen DINOv2 features only if pretrained encoders are allowed. Until the TA answers, build the fallback first: colour-histogram and HOG features with logistic regression, and a small convolutional network trained from scratch. The text and tabular floors use no pretrained weights, so they are unaffected.

### The data-split contract

This table is implemented in `folds.py` and checked by a unit test, so no later module can widen it by accident.

| Data | Fitting | Internal selection | Final refit | Final scoring |
| --- | --- | --- | --- | --- |
| Train | Yes | Yes, through folds | Yes | No |
| Val | Only if the TA allows pooling; otherwise no | Yes | Only if pooling is allowed | No |
| Internal holdout (carved from the data allowed for fitting) | No | No; hidden from the planner until the final check | Yes | No |
| Test features | No | No | No | Predicted once, after the lock |
| Test labels | Never | Never | Never | Read once by the scorer |

Until the TA answers, the default is the conservative one: fit on train, select on val and on train folds, and refit on train only. **TA answer (2026-11-19): pooling allowed.** Built as P1: `config.yaml` `pool_val: true` appends val to train at seal time, so val is fitted and selected through the folds, may land in the holdout, and joins the final refit; `--no-pool-val` restores the conservative default. If the schema engineer later changes the fold scheme, every candidate's score is recomputed on the new folds before any paired comparison.

### Generality tests

The expected scores on Task A and Task B are regression tests, not routing rules. To show that, the test suite runs each sample task again as a disguised copy: files and columns renamed, column order shuffled, rows subsampled to 60%. The structure report, fold scheme and floor route must be the same as for the original. Each feature operation is also unit-tested on an unrelated synthetic table.

### Windows notes for this tier

- Use `pathlib` everywhere and open every text file with `encoding="utf-8"`.
- PyTorch data loaders start worker processes by spawning on Windows, so every runner needs a `if __name__ == "__main__":` guard and a small worker count. Caching decoded images as arrays removes most of the need for workers.
- Loading the `.npy` object arrays requires `allow_pickle=True`, which can execute code. Do it only inside the experiment subprocess.

### Second device during Tier 1

- Day-1 benchmark, then the floor on each practice set as soon as module 1.8 lands.
- A nightly run of the unit tests and both sample tasks from a clean clone.

### Gate 1

- [ ] Both sample tasks run end to end from a clean clone with one command each
- [ ] Cross-validated accuracy within 1 point of 67.8% (Task A) and 75.8% (Task B)
- [ ] One image practice set and one mixed practice set produce valid output
- [ ] Kill and resume works
- [ ] All Tier 1 unit tests pass on both devices
- [ ] Commit tagged `v0.1-floor`

After this gate you have a submittable agent. It would score on performance and reproducibility and poorly on autonomy, which is what Tier 2 fixes.

## 6. Tier 2. The autonomous loop

Tier 2 turns the floor into the `hybrid+` agent: an LLM that reads the data's structure and meaning, proposes experiments with stated hypotheses, and is overruled by a fixed statistical gate. This tier carries the 30% design mark, and its logs are the evidence.

### Modules

| # | Module | What it does | Design choices | Acceptance test |
| --- | --- | --- | --- | --- |
| 2.1 | `llm.py` | The only place an API is called: retries with back-off, response cache keyed by a hash of role, model and messages, ledger hook | JSON-only output validated with Pydantic; one cheap retry carrying the validation error, then `skip` | A test greps the repo for any API call outside this file; re-running a finished run makes zero requests |
| 2.2 | `ledger.py` and governor | `llm_calls.jsonl` with tokens as reported by the API, uncached official prices as of Oct 21, 2026 (DeepSeek off-peak, per the TA) and running cost; `experiments.jsonl`; a pre-flight check before every call | One persistent ledger per task, capped at ¥18 across every attempt, restart and repetition, with a ¥16 attempt cap inside it; switch Pro to Flash at 75%; stop planner calls at 90%; failed calls logged; local Qwen embedding tokens logged at the API price | Cost equals tokens times price to nine decimals; a call that would cross the cap raises before the request is sent |
| 2.3 | Task parser check | An LLM extracts metric, target and column names from the README into JSON; the Tier 1 rule parser checks it | On disagreement the rule result wins and a warning is logged; names are accepted only if their count matches the array width | Task B's 21 column names are recovered; a deliberately contradictory README logs the warning |
| 2.4 | `menu.py` | The typed list of what the planner may request | Families: `gbdt` (LightGBM, XGBoost-GPU, CatBoost), `linear`, `tfidf_linear`, `embed_linear`, `finetune_text`, `embed_image`, `finetune_image`, `tabpfn`, `stack`; shared knobs for class weights, imbalance handling, threshold tuning, feature ops and seed; a `pairwise` wrapper with difference, siamese and cross-encoder modes; a hardware guard reading `hardware.json` | An invalid config is rejected before any compute; a config over the device's measured limit (its benchmark figure minus a 1.5 GB margin) is refused and the refusal logged |
| 2.5 | `pipelines/` | One runner per family, all meeting the runner contract | Text fine-tuning defaults: lr 2e-5 to 3e-5, 3 to 5 epochs, warm-up 6%, mixed precision, max length from the profile; image defaults: ConvNeXt-Tiny, 10 to 20 epochs, light, standard or strong augmentation; early stopping on an inner split | Each family completes five folds on one practice set within its estimated time |
| 2.6 | `features.py` | Typed feature operations: `cross`, `ordinal_map`, `entity_key`, `entity_rate`, `match_lookup` | Anything fitted (rates, encodings) is fitted inside the training fold; entity features allowed only when val entities are seen in train | Hand-written ops for Task B reproduce 76.4% (LightGBM) and about 77.0% (CatBoost with driver key) |
| 2.7 | `structure.py`, remaining detectors | Ordinal categories, nested binaries, conflicting duplicates as a noise-floor estimate | Each adds an option, never removes one | Task B: eight ordinal-looking columns, the three distance binaries merged, 43 conflicting groups |
| 2.8 | `schema.py` (strategy S7) | One or two Pro calls read column names, README and top values, and return feature ops | Ops validated against the profile; tested as a bundle and then leave-one-out with the floor model; at most 12 ops and two rounds; statistical crosses as fallback when names carry no meaning; a verified entity key can revise the folds | Kill criterion K7: the coupon-to-venue lookup is proposed in at least two of three runs on Task B |
| 2.9 | `diagnostics.py` | Failure signals for the incumbent | Per-class recall and F1, top confusions, train-to-validation gap, learning curve at 25, 50 and 100%, calibration; slices by categorical value, by numeric or length quantile, by pair similarity, by entity frequency; noise-floor share of errors | Task A shows the weak near-duplicate slice; Task B shows per-coupon-type accuracy |
| 2.10 | `planner.py` (strategies S1 and S2) | Each round: two independent proposals, one chosen by expected gain per minute, the other queued | Compressed state (profile, structure, top five of the leaderboard, last three attempts, failed configs, budget left); every proposal cites evidence and predicts a gain; hypotheses closed as confirmed, refuted or inconclusive in `hypotheses.jsonl`; temperature 0.7 for proposals; stop on two `stop` answers, four rejections in a row, 80% of time or 90% of cost | A run on each sample task logs at least one accepted and one rejected hypothesis, with no human input |
| 2.11 | `evaluate.py`, full | The selection rule | Acceptance: mean paired fold difference in the metric's better direction (from its greater\_is\_better flag), with an 80% one-sided t-interval excluding zero; final pick: simplest candidate within one standard error of the best (linear, then gbdt, embed, finetune, stack); holdout check with fallback to the floor if it drops more than two standard errors; refit on all labelled data | Synthetic leaderboard tests cover each branch, including the overfit guard |
| 2.12 | `stack.py` | Nested out-of-fold stacker used as the final step | Logistic regression on logits; members correlating above 0.98 are dropped; kept only if it passes the same gate | On Task A the stack of word, char and hand-feature models scores within 0.5 of 68.7% |
| 2.13 | Analyst call and `report.py` | One Pro call turns the profile into opening hypotheses; one Flash call writes `run_report.md` from the logs | The report states only numbers found in the logs | Every number in a generated report is traceable to a log line |
| 2.14 | Prompt hygiene tests | Guards the task-identity rule | Prompts carry modality, profile facts and metric only | A test greps prompt templates and outgoing messages for released task and dataset names |

### Order inside the tier

Build 2.1 to 2.3 first, since nothing else can call the LLM without them. Then 2.4 to 2.7, which need no LLM and can be tested offline. Then 2.8 to 2.13, which need a working API key. That order means an API outage or an unanswered TA question blocks as little as possible.

### Tier 2A and Tier 2B

Tier 2 is built in two halves, and the first half is the minimum project target.

|  | Tier 2A: minimum autonomous core | Tier 2B: the rest of `hybrid+` |
| --- | --- | --- |
| Modules | 2.1 client, 2.2 ledger and governor, 2.4 menu, 2.5 runners for `gbdt`, `linear`, `tfidf_linear` and the `pairwise` wrapper, 2.10 planner with leaderboard feedback, 2.11 selection rule, 2.13 run reporter | 2.3 parser check, 2.5 neural runners, 2.6 feature ops, 2.7 detectors, 2.8 schema engineer, 2.9 diagnostics and slices, 2.12 stacker, 2.14 prompt tests |
| What the loop can do | Propose a config with a stated hypothesis, run it, read the paired-fold result, accept or reject, and stop by rule | The same, driven by slice diagnostics, semantic feature ops and neural families |
| Needs the TA's answer on encoders | No | Yes, for the neural runners only |
| Gate | 2A: both sample tasks run unattended with at least one accepted and one rejected hypothesis logged; ledger passes its tests; tag `v0.2a` | Gate 2 below; tag `v0.2` |

Tier 2A uses no pretrained weights and no disputed model family, so it can be built while the open questions are still open.

### Rules the whole tier follows

- **Metric direction.** Every comparison, ranking and stop rule reads the metric's `greater_is_better` flag. Log loss must rank the right way round.
- **Folds changed, scores recomputed.** If module 2.8 verifies a new entity key and the fold scheme changes, all earlier candidates are re-scored before any paired test.
- **The holdout stays hidden.** Nothing computed on the internal holdout reaches a planner prompt.
- **Reserve before you call.** The governor reserves the worst-case cost of each request (prompt tokens plus `max_tokens`) against the task ledger, and reserves in advance any model use needed at prediction time.
- **Cache provenance.** Each cached response records the run that first produced it. A run that reads from the cache is logged as a replay, never as a fresh autonomous run.

### Second device during Tier 2

- Fine-tuning benchmarks for each neural family, to fill the time-cost table.
- The Tier 1 floor on all eight practice sets every night, as a regression check.
- The first full `hybrid+` runs on both sample tasks as soon as 2.10 lands.

### Gate 2

- [ ] `hybrid+` runs both sample tasks unattended and writes `hypotheses.jsonl`, `experiments.jsonl` and `llm_calls.jsonl`
- [ ] Task B reaches at least 76.4% cross-validated; Task A evaluates at least one neural candidate and logs the gate's verdict
- [ ] Split-mirroring chooses grouped folds on Task A and random folds on Task B (K8)
- [ ] The schema engineer passes K7
- [ ] Ledger token counts match the platform's usage page within 5% (K4); money totals are expected to differ
- [ ] A replay from the cache costs nothing
- [ ] Three practice sets, one per modality, produce valid output
- [ ] Commit tagged `v0.2-loop`

## 7. Tier 3. Hardening

Tier 3 makes the agent safe to leave alone for 24 hours on a task nobody has seen. It adds no accuracy on the sample tasks; it protects the unseen-task mark and makes the safeguards in the report true at the operating-system level.

### Modules

| # | Module | What it does | Windows implementation | Acceptance test |
| --- | --- | --- | --- | --- |
| 3.1 | Executor limits | Memory cap, network block and clean kill for every experiment | Memory cap through a Windows Job Object; a firewall rule blocks outbound traffic for the sandbox's own Python interpreter; `HF_HUB_OFFLINE=1`; the whole process tree is killed on timeout | A script that allocates 40 GB is stopped; a script that opens a socket fails; no stray processes after a timeout |
| 3.2 | `codegen.py` | The escape hatch: the LLM writes one function of three allowed signatures | `make_features`, `augment` or `load`; gates in order: AST parse, import allow-list, dry run on 2% of the data in 60 seconds, shape and NaN checks, full cross-validation, paired-fold win; up to three repairs with the traceback cut to 40 lines; every attempt saved with its outcome | An infinite loop is killed at 60 seconds; a forbidden import is rejected before running; an accepted feature function shows up in `experiments.jsonl` |
| 3.3 | Loader synthesis | Handles a file format no reader knows | The LLM sees the README, a file listing and file headers, never full data; its `load` must pass `validate_contract` (row counts, no missing labels, at least two classes, test ID count matches) | A task with labels in a separate, oddly named file is loaded after at most three attempts |
| 3.4 | Seal, hardened | Makes reading test labels impossible for the agent, not merely forbidden | The vault folder grants read access only to a dedicated local account; scoring is a scheduled task registered under that account, which checks that `final_model.lock` exists and its hash matches before it reads labels and writes `test_metrics.json` | Run as the normal user, any read of the vault raises a permission error; the scorer refuses when the lock is missing |
| 3.5 | Watchdog | Restarts a dead run | A scheduled task checks the heartbeat in `state.json` every 10 minutes and re-issues the same command, at most three times | Killing the run during a fine-tune leads to a resume with no repeated stages and no duplicate ledger lines |
| 3.6 | LLM resilience | Keeps the run alive without the API | Exponential back-off on server errors; a revoked key ends the loop cleanly and packages the incumbent; the no-LLM path runs the default ladder and stacker | With an invalid key, the run still writes a valid submission |
| 3.7 | `superagent verify`, full | The pre-submission check | Re-runs `predict.py` standalone, checks row count and ID order, sums the ledger, re-checks manifest hashes | Fails loudly on a tampered prediction file |

### The fault suite (all must end with a valid prediction file and a log line naming what happened)

| # | Injected fault | Expected behaviour |
| --- | --- | --- |
| 1 | Malformed CSV: mixed delimiters, byte-order mark, trailing comma | Reader repairs it or loader synthesis takes over; contract validates |
| 2 | Tabular, 2 million rows by 200 columns | Profiler subsamples; boosting uses histograms and float32; no memory failure |
| 3 | Text with 5,000-token documents | Truncation chosen from the profile; no GPU memory failure |
| 4 | Images with 3% corrupt files, greyscale and mixed sizes | Corrupt files skipped and logged; channels forced to three |
| 5 | 1:200 class imbalance with macro-F1 | Class weights and threshold tuning; never a single-class prediction |
| 6 | A leak column (an ID that encodes the label) | Profiler flags it; the first hypothesis drops it |
| 7 | API returns server errors for 10 minutes | Back-off; the loop continues on the floor; no budget burned |
| 8 | API key revoked mid-run | Loop stops cleanly; incumbent packaged |
| 9 | Process killed during a fine-tune | Watchdog restarts; finished stages skipped; no duplicate calls |
| 10 | Forced GPU memory error | Halved-batch retry, then `failed:oom`; run continues |
| 11 | Generated code loops forever | Killed at the 60-second dry run; attempt logged |
| 12 | Unknown metric name | Fails at minute 0 with a clear message, or is mapped by the parser and unit-checked |
| 13 | Paired-input task (new) | Pair route chosen; antisymmetric floor; grouped folds |
| 14 | Labels in a separate file, entities shared across splits (new) | Loaded correctly; random folds chosen |

Each case has one of two passing outcomes, stated in the test. **Recovery** means a valid prediction file plus a log line naming what happened. **Acceptable failure** means the run stops at minute 0 with a clear message and no partial output; it applies only to case 12 when the metric cannot be mapped, since a prediction file scored against an unknown metric would be meaningless.

Two details the cases must check:

- **Unreadable test inputs keep their rows.** A corrupt training image is skipped. A corrupt test image keeps its ID and receives the training-set majority class (or prior probabilities), and is listed in `unreadable_test_rows.json`. The prediction file always has one row per test ID.
- **The sandbox is defined before generated code is enabled.** Running in a subprocess is not isolation by itself. Modules 3.2 and 3.3 stay switched off until 3.1 passes its three tests: memory cap, no network, and a working directory that contains neither the vault nor the test features.

### Kill criterion K2 is decided here

Run the codegen hatch on the eight practice sets and count crashes. Under 15%: codegen is promoted to an equal planner action and the tree-search mode in Tier 4 is worth building as a candidate for the frozen mode. Otherwise the hatch stays restricted, and tree search is built in Tier 4 as a prototype whose failure statistics go in the report.

### Second device during Tier 3

- The fault suite every night, growing as cases are added (about 1.5 hours for the original twelve).
- All eight practice sets with `hybrid+` (about 10 hours, one night).

### Gate 3

- [ ] All 14 fault cases pass on the second device (K5)
- [ ] Both sample tasks run three times in a row with no human touch
- [ ] All eight practice sets produce valid output
- [ ] K2 decided and recorded
- [ ] Commit tagged `v0.3-hardened`

This is the agent I would be comfortable running on the unseen task.

## 8. Tier 4. Stretch strategies

Tier 4 builds the remaining planner modes. Only one mode is frozen for submission, so most of this tier exists to produce comparison evidence, and it is ordered so the cheapest and most useful comparisons come first.

### Modules, in build order

| # | Module | Strategy | What it does | Design choices | Acceptance test |
| --- | --- | --- | --- | --- | --- |
| 4.1 | Random policy mode | Ablation arm | Samples menu configs uniformly, with the same time and round budget as the planner | No LLM calls; same gate and selection rule | Runs both sample tasks to a valid file |
| 4.2 | Planner without diagnostics | S1 alone | The planner sees profile and leaderboard only | A config flag on the Tier 2 planner, not new code | Prompts contain no diagnostics block |
| 4.3 | Whitelist and post-processing mode | S3 alone | About 30 Flash iterations restricted to low-risk configs, then metric-specific post-processing | Whitelist excludes fine-tunes above 120M parameters and all codegen except loaders; post-processing adds per-class thresholds, prior correction for kappa and MCC, and seed averaging; hard stop at ¥15 | On an imbalanced practice set, post-processing improves macro-F1 over the raw model |
| 4.4 | Portfolio, halving and stacking | S5 | Six fixed pipelines per modality on a subsample with three folds, top three on all data with five folds, then the nested stacker | `portfolio.yaml` enforces one linear, one tree and one neural member where possible; halve at 50% instead of 25% when the learning curve is steep; three LLM calls only (prune, continue, report) | Completes both sample tasks; stack result matches the Tier 2 stacker on the same members |
| 4.5 | Knowledge injection | S8 | Rubric annotation of free-text rows, and a zero-shot pilot | Rubric written by the planner from the error digest; six attributes scored 1 to 5 per item, independent of the label; batches of 20; compact output; 300-row pilot, then a cost projection; test rows annotated only after the lock, with the cost reserved; zero-shot on 300 rows with and without eight examples, continued only if it beats the floor by two standard errors | Kill criterion K9: no gain on Task A and two text practice sets means it ships disabled |
| 4.6 | Multilabel guard | Contingency | Detects multiple labels per row and wraps any family one-vs-rest | The assignment promises single-label tasks, so this only prevents a crash | A synthetic multilabel task produces a valid file and a warning |
| 4.7 | Codegen tree search | S4 | A search tree of complete solution scripts, each meeting the runner contract | Operators: draft (at most five), improve, debug (at most three deep); greedy on cross-validation with 20% exploration of drafts; 20 minutes per node, 5 for tabular; Pro for drafts, Flash for debug; structure report in every prompt; capped at ¥6; failed nodes kept as evidence | Completes both sample tasks inside the caps; crash rate and cost per node are logged |

### How the frozen mode is chosen

- **Default:** `hybrid+`, as built in Tier 2 and hardened in Tier 3.
- **Promotion:** tree search replaces or joins the loop only if K2 passed in Tier 3 and it beats `hybrid+` on the practice sets under the same paired test.
- **Recorded once.** The choice goes in `config.yaml` at the freeze and is never made from a task's identity or test score.

### Second device during Tier 4

- Each new mode on all practice sets the night it lands.
- Early ablation arms (0, 1, 2, 3 and 8) on the sample tasks, since they need no further code.

### Gate 4, which is also the code freeze

- [ ] Every mode runs both sample tasks to a valid prediction file
- [ ] K9 decided; knowledge injection enabled or disabled accordingly
- [ ] The frozen mode is written into `config.yaml`
- [ ] The full fault suite passes again on the final code
- [ ] Commit tagged `v1.0`; no code changes after this, only reruns

If the freeze date arrives with modules 4.5 to 4.7 unbuilt, freeze anyway. Their rows in the ablation table are marked "not built", with the reason.

### Two freezes

Gate 4 is a **candidate freeze**, not the final one.

|  | Candidate freeze (`v1.0`, target Nov 29) | Submission freeze (deadline) |
| --- | --- | --- |
| Are changes allowed afterwards | Yes, but only as a new version (`v1.1`), and every reported number affected is regenerated from it | No. Failures become findings in the report |
| What triggers a change | K3 or K6, or a failed final run | Nothing |
| What it fixes | The code, prompts, config and prices file | The version used for the unseen task |

Prompts are part of the system, so a prompt rewrite is a version change like any other. All reported results must come from whichever version is finally submitted.

## 9. Tier 5. Evidence

Tier 5 is GPU work, not coding, and it runs on the second device from the first day. Its final pass uses the frozen `v1.0` tag, because every number in the report must come from the submitted version.

### What gets run

| # | Evidence | Runs | When | Purpose |
| --- | --- | --- | --- | --- |
| 5.1 | Practice sets | Eight public datasets: three tabular, two text (one non-English), two image, one mixed | Nightly from Tier 1, with whatever tag is current | Regression checks and generality during development |
| 5.2 | Reserved sets | Four public datasets nobody has opened | Once, after the freeze | The honest estimate of unseen-task performance (kill criterion K6) |
| 5.3 | Ablation matrix | Ten arms on two sample tasks and eight practice sets | Arms 0 to 3 and 8 before the freeze; all arms again from `v1.0` | Shows what each part of the agent contributes |
| 5.4 | Wrong folds on purpose | The floor with random folds on Task A and grouped folds on Task B | After the freeze | Demonstrates why split-mirroring exists |
| 5.5 | Cross-validation against test | One test score per arm next to its cross-validated estimate | With the final runs | Shows the validation is trustworthy |
| 5.6 | Released-task final runs | Three hands-off runs per released task | After the freeze | Reported results and their run-to-run spread |
| 5.7 | Cost reconciliation | Ledger totals against the platform's usage page | After any batch of runs | Protects against the spot-check deduction (K4) |
| 5.8 | Clean-clone reproduction | One released task on the other device from a fresh clone of `v1.0` | After the freeze | Proves the README works |

### The ablation arms

| Arm | Configuration | Built in tier |
| --- | --- | --- |
| 0 | Naive floor, as the Nov 6 plan wrote it | 1 |
| 1 | Structure-routed floor | 1 |
| 2 | Arm 1 plus schema engineer | 2 |
| 3 | Arm 2 plus random menu policy | 4 |
| 4 | Arm 2 plus planner without diagnostics | 4 |
| 5 | Arm 2 plus planner with slice diagnostics | 2 |
| 6 | Arm 5 plus stacker, which is `hybrid+` | 2 |
| 7 | Arm 6 plus knowledge injection | 4 |
| 8 | Portfolio, halving and stack | 4 |
| 9 | Codegen tree search with no structure report | 4 |

### Rules for honest evidence

- **The reported run is the first of the three,** decided before any of them starts. Choosing the best of three by test score would be selecting on the test set.
- **Test labels are read only by the scorer,** after the model lock, once per run.
- **Reserved sets are scored once.** If a run fails, report the failure and its cause.
- **Report tables are generated from logs** by `scripts/make_report.py`. Nothing is typed by hand.

### Two budgets to watch

- **GPU time.** By my extrapolation from the Nov 6 estimate (about an hour per run on average), one seed of the full matrix is roughly 100 GPU-hours. Tabular runs take minutes, so the real figure should be lower. With both devices running after the freeze that is about two days.
- **API quota.** Six of the ten arms call the LLM, at about ¥3 a run. One seed over ten tasks is on the order of ¥180 to ¥240 of platform quota. Check your quota in Tier 0. If it is tight, run the LLM arms on the two sample tasks and three practice sets only, and the no-LLM arms everywhere.

The course GPU takes most of this load. Queue the full matrix there after the candidate freeze and keep the second device for the released-task final runs.

### What the RMB 20 limit covers

The assignment sets RMB 20 per evaluation task, not per attempt, and does not say how repetitions or ablations count. Until the TA answers, use the conservative reading:

- **One fresh reported run per released task,** with its whole ledger (restarts included) under ¥18.
- **The second and third runs are replays from the cache,** labelled as reproducibility checks. They spend no new tokens and are not presented as fresh autonomous runs.
- **Ablation runs are development experiments** on practice sets and sample tasks. Each still has its own capped ledger, and the report states their costs separately from the evaluation runs.
- **Course-accounted cost and the provider's bill are different numbers.** The ledger uses official list prices as of Oct 21 with no cache discount. Reconcile token counts against the platform and explain any difference in money.

### Gate 5

- [ ] Every row of the results and ablation tables is filled from logs, or marked "not run" with a reason
- [ ] The four reserved sets have been scored exactly once
- [ ] Ledger token counts agree with the platform's usage page within 5%
- [ ] One released task has been reproduced from a clean clone

## 10. Tier 6. Deliverables and the unseen-task day

Tier 6 is mostly your team's own work, and it is worth 40% of the grade between the presentation and the report. Claude Code's part is generating tables and figures from the logs; the explanations have to be yours.

### Deliverables

| # | Deliverable | Contents | Who |
| --- | --- | --- | --- |
| 6.1 | `report.pdf`, 8 to 10 pages | Problem and constraints; system design with the architecture diagram; the feedback loop with one annotated decision trace per modality; safeguards (seal, paired-fold gate, selection rule, resume); results on released and reserved tasks, the ablation table and a cost table from the ledgers; limitations and failures; reproducibility; AI tool usage statement | Team writes; tables generated |
| 6.2 | Slides, 8 | One-sentence pitch; architecture; a decision trace; a codegen attempt and its gates; safeguards; ablation; cost and time per task; reserved-set results and limitations | One owner per slide |
| 6.3 | AI tool usage statement | Which tools were used and for what: planning and analysis in chat, implementation with Claude Code, and what the team reviewed and changed | Team |
| 6.4 | `README.md` and pinned `requirements.txt` | Setup on Windows, the one command, expected outputs, hardware used, how to replay from the cache | Generated, then checked on a clean clone |
| 6.5 | Per-task submission folders | `solution/` with standalone `predict.py`, model and preprocessing; `predictions.csv`; logs (ledger, experiments, hypotheses, state, manifest, codegen attempts, run report) | Generated by the packager |
| 6.6 | Explain cards | Half a page per module, written by the member who did not build it: what it does, why it is designed that way, what would break without it | Team |
| 6.7 | Mock Q&A | Thirty minutes of members questioning each other on modules they did not build, and redrawing the main loop from memory | Team |

### Unseen-task runbook

You have 24 hours and the agent needs a few hours per attempt.

- [ ] **Two days before.** Run the day-1 benchmark and the full fault suite on the `v1.0` tag. Confirm the API key, quota and `prices.yaml`. Free 100 GB of disk. Check sleep is off and the proxy has a fallback.
- [ ] **Minute 0.** Download the task to the main device. Confirm the checked-out commit is `v1.0`. Move any test labels to the vault. Start the one command with the watchdog task enabled.
- [ ] **Minute 20.** Check the floor's `predictions.csv` exists and copy it somewhere safe as insurance.
- [ ] **Hours 1 to 4.** Touch nothing. Watch `state.json` and `llm_calls.jsonl` only.
- [ ] **On a crash.** Re-run the same command; it resumes. If it fails the same way twice, submit the floor result and the logs with a note explaining the failure.
- [ ] **When done.** Run `superagent verify`, then submit predictions and logs.
- [ ] **Submit by hour 6.** The remaining hours are only for a restart.

| Allowed: operating the system | Forbidden: developing the solution |
| --- | --- |
| Download, unzip and place the task | Editing any code or config other than the path |
| Run the one command | Choosing models, features or what to try next |
| Restart the same command after a power or network failure | Picking which run to submit by how its test score looks |
| Submit the prediction file and logs | Asking Claude Code, or any AI tool, to look at the task |

Run the unseen task on the main device alone. A run that depends on the SSH link to the second device has one more way to fail, and the second device is more useful as a standby with the same tag checked out.

### Recovery is the program's job

The operator should never decide which result to submit. The frozen program therefore carries its own rules: the watchdog retries at most three times; if the loop cannot continue, the selection stage runs on whatever candidates exist; and `final/predictions.csv` is always the file the selection rule designated, with the floor as its fallback. The "on a crash" step above is allowed only if the TA confirms that restarting the same command is not intervention. If the answer is no, the watchdog's three automatic retries are the only recovery. **TA answer 2026-11-17 (email): the unseen task must be completed without human intervention, so the "on a crash" step is not allowed; the watchdog's three retries are the only recovery.**

If the course GPU is cleared for the unseen task and guaranteed for the full window, running there is an option, since Linux gives the stronger sandbox. Decide this before the submission freeze and rehearse it once. Do not decide on the day.

### Submission checklist

- [ ] Source at the `v1.0` tag with one entry point
- [ ] Pinned `requirements.txt` and `README.md`
- [ ] Per released task: `solution/`, `predictions.csv` and logs
- [ ] `report.pdf`
- [ ] Cost summary matching the ledgers and reconciled against the platform
- [ ] AI tool usage statement
- [ ] Evidence that reported results come from the tag (the clean-clone run)

### Gate 6

Every box above is ticked by 18:00 on the submission day, leaving the evening as slack.

## 11. Traceability

Every item from the Nov 6 plan, the first strategy document and the combined playbook has a home below. If something you expected is missing from this table, it is an oversight and should be added, not a cut.

### The twelve harness components

| Component | Tier and module |
| --- | --- |
| 1. Task contract, metric registry | 1.2, 1.3; LLM cross-check in 2.3; loader synthesis in 3.3 |
| 2. Test-set seal | 1.4 simple; 3.4 access-controlled with a scorer account |
| 3. Profiler | 1.5; structure detectors in 1.6 and 2.7 |
| 4. Router and floor | 1.8 |
| 5. Menu and config schema | 2.4; feature ops in 2.6 |
| 6. Planner | 2.10; analyst call in 2.13 |
| 7. Executor and sandbox | 1.9 basic; 3.1 limits and network block |
| 8. Codegen escape hatch | 3.2; loader variant in 3.3 |
| 9. Evaluator and selection | 1.10 basic; 2.11 full; stacker in 2.12 |
| 10. Ledger and budget governor | 2.2 |
| 11. State and resume | 1.11; watchdog in 3.5 |
| 12. Packager | 1.12; full verify in 3.7 |

### The eight strategies

| Strategy | Tier and module | In the frozen mode? |
| --- | --- | --- |
| S1 Menu and gated codegen | 2.4, 2.10, 3.2; standalone mode 4.2 | Yes |
| S2 Diagnosis-driven hypotheses | 2.9, 2.10 | Yes |
| S3 Floor and fault-first | 1.8, Tier 3; standalone whitelist mode 4.3 | Floor yes; whitelist mode as ablation |
| S4 Codegen tree search | K2 test in Tier 3; built in 4.7 | Only if promoted |
| S5 Portfolio, halving, stacking | Stacker 2.12; full mode 4.4 | Stacker yes; mode as ablation |
| S6 Structure-first profiling | 1.6, 1.7, 1.8, 2.7 | Yes |
| S7 Schema engineer | 2.6, 2.8 | Yes |
| S8 Knowledge injection | 4.5 | Only if K9 passes |

### The seven non-negotiables

| Non-negotiable | Enforced from |
| --- | --- |
| A prediction file exists before the first API call | Tier 1 (the floor has no LLM) |
| The agent cannot read test labels | Tier 1 by folder separation; Tier 3 by access control |
| Every LLM call is logged before the next | 2.2 |
| Nothing replaces the incumbent without a paired-fold win | 2.11 |
| Final pick is the simplest within one standard error, confirmed on a holdout | 2.11 |
| Runs resume without repeating work or double-billing | 1.11, 2.1 cache, 3.5 |
| No task-name logic anywhere | 2.14 test; routing from 1.5 and 1.6 only |

### Everything else

| Item | Source | Tier and module |
| --- | --- | --- |
| Split-mirroring folds, holdout carved the same way | Playbook | 1.7 |
| Pair-aware floor and `pairwise` wrapper | Playbook | 1.8, 2.4 |
| `.npy` reader, separate label files, README column names | Playbook | 1.2, 2.3 |
| Slice diagnostics and the two new triggers | Playbook | 2.9, 2.10 |
| Repeated folds for cheap models | Playbook | 1.7 |
| Local Qwen token accounting, peak prices | Playbook | 2.2 |
| Model weight caching | First document | Tier 0 |
| Replay mode | First document | 2.1 (the response cache) |
| Crash repair of failed jobs | First document | 3.2 |
| Time estimates from a dry run | First document | 1.1, 2.4 hardware guard |
| No-LLM path | First document | Tier 1, tested in 3.6 |
| Two-GPU use | Both | Section 3; the agent itself stays single-machine |
| Day-1 benchmark | Nov 6 | 1.1 |
| Unit test layer | Nov 6 | Spread across Tiers 1 and 2, one per module |
| Fault-injection suite, 12 cases plus 2 new | Nov 6, playbook | 3.7 list, run nightly |
| Eight practice and four reserved datasets | Nov 6 | Tier 0 download; 5.1, 5.2 |
| Ablation arms, ten | Nov 6, playbook | Modes in Tiers 1, 2, 4; runs in 5.3 |
| Wrong-folds demonstration, CV against test | Playbook | 5.4, 5.5 |
| Multilabel wrapper | Nov 6 | 4.6 |
| Run reporter | Nov 6 | 2.13 |
| Report, slides, usage statement, checklist | Nov 6 | Tier 6 |
| Unseen-day runbook | Nov 6 | Tier 6 |
| Kill criteria K1 to K9 | Nov 6, playbook | Section 12 |

## 12. Risks, kill criteria and the usage allowance

The plan's main risk is no longer technical. It is that a Pro allowance cannot build seven tiers in 13 days, so this section says in advance what happens at each shortfall.

### When the allowance runs out

| Situation | What Claude Code is doing | What you do |
| --- | --- | --- |
| Five-hour limit reached | Paused until the reset | Queue the night's GPU jobs by hand with the SSH command; review the day's code; write the next module's spec in `PLAN.md` yourself |
| Weekly limit reached | Paused until your weekly reset | The second device keeps running evidence jobs; work on explain cards and the report; teammates continue on their own accounts if they have them |
| A module fails three times | Wrote a note in `BLOCKED.md` and moved on | Read the note; fix it by hand or re-spec it; do not let it retry blindly |

This chat draws on the same allowance as Claude Code, so long planning conversations here reduce build time there.

### Stop lines

| If this gate has not passed by | Then |
| --- | --- |
| Gate 1 by Nov 21 | Add capacity (a teammate's account, usage credits or a larger plan), or accept that Tier 2 will be the minimal planner: menu, planner, gate, ledger, with the schema engineer and stacker moved after it |
| Gate 2 by Nov 26 | Go straight to the Tier 3 items that protect the unseen task: executor limits, watchdog, LLM resilience and the six core fault cases. Codegen and the hardened seal follow if time remains |
| Gate 3 by Nov 29 | Freeze at the last passing tag. Tier 4 modes are reported as not built |
| Any gate by Nov 30 | Freeze regardless. Dec 1 to 3 belong to evidence and deliverables |

### Kill criteria

| ID | Decided in | Rule |
| --- | --- | --- |
| K1 | Tier 1 | Hardware is known. The benchmark sets time factors per device; the 3060 guard is 9.5 GB |
| K2 | Tier 3 | Promote codegen to an equal planner action only if the sandboxed crash rate is under 15% on the practice sets |
| K3 | Tier 5 | The full agent should beat the random policy on 60% of tasks that have more than 2 points of headroom over the floor. If not, add slice diagnostics rounds and rewrite the planner prompt before anything else |
| K4 | Any dry run | Ledger and platform usage differ by more than 5%: stop feature work and fix logging that day |
| K5 | Tier 3 | The floor fails any fault case: no accuracy work until all pass |
| K6 | Tier 5 | A reserved-set run produces no valid output: no new features, robustness only |
| K7 | Tier 2 | The schema engineer proposes the coupon-to-venue lookup in at least two of three runs; otherwise one prompt rewrite, then statistical crosses |
| K8 | Tier 2 | Split-mirroring picks grouped folds on Task A and random folds on Task B; failing either blocks the freeze |
| K9 | Tier 4 | No gain from knowledge injection on Task A and two text practice sets: ship it disabled |

K3 and K6 can change the system, so both are evaluated against the candidate freeze, not the submission freeze. Run the K3 comparison (arms 3 and 6) on the practice sets as soon as Tier 2 passes. Score the reserved sets right after the candidate freeze. If either triggers a change, the result is `v1.1`, the affected evidence is rerun, and the report says that the reserved sets informed a revision and are no longer untouched for that version.

### Other risks

| Risk | Guard | Early signal |
| --- | --- | --- |
| Silent leakage in unreviewed code | Fold-leakage and seal tests exist before anything is built on them; daily human review | Cross-validation far above the holdout |
| Pretrained encoders ruled out by the TA | Asked in Tier 0; Tier 2 builds non-neural families first | No answer by the time module 2.5 starts |
| API quota too small for the ablations | Checked in Tier 0; LLM arms run on a subset if needed | Quota below roughly ¥300 |
| Second device signs out, sleeps or loses the proxy | Heartbeat in `status.json`; sleep disabled | Heartbeat older than an hour |
| The SSH link fails on the unseen day | The unseen run uses the main device alone | Not applicable |
| Windows-specific failures on a grader's Linux machine | `pathlib`, UTF-8, no Windows-only calls outside the sandbox and seal modules, which degrade to plain subprocesses elsewhere | The clean-clone test fails |
| Team cannot explain the code | Explain cards and mock Q&A in Tier 6; reviewer per tier | A member cannot redraw the main loop |
| The Dec 3 deadline is wrong | Confirmed in Tier 0 | Course announcement |

Risks the course GPU adds: the instance may be unavailable when you need it, its storage may be wiped on release, and its allowance may be shared with teammates. The guards are the same in each case: nothing exists only there (summaries are pushed after every run), the second device can run any queue the course GPU was given, and `gpu_hours.csv` shows the allowance used.

## 13. Open questions and sources

### For the TA

- [x] Do pretrained non-LLM models (DeBERTa, DINOv2, CLIP, TabPFN) count as allowed inside the classifier, or is the Qwen and DeepSeek restriction total? **2026-11-16:** course text says "SuperAgents may only use Qwen or DeepSeek models"; may be read as total. **TA answer 2026-11-17 (email): allowed.** General-purpose pretrained encoders such as BGE, DeBERTa, DINOv2 and CLIP may be used for downstream classification. TabPFN was not named; fine-tuning was not addressed explicitly.
- [x] Which price is "official standard" where peak and off-peak rates exist? **Answered 2026-11-16:** official Qwen/DeepSeek API prices as of Oct 21, 2026 (not platform prices); DeepSeek off-peak allowed regardless of call time; no cache discounts, promotions or free credits; usage is spot-checked.
- [ ] May train and val be pooled for cross-validation and the final refit?
- [ ] Does LLM annotation of test inputs, after the model is locked, count as using the test set?
- [x] Does a human restart after a power or network failure count as intervention? **TA answer 2026-11-17 (email): yes in effect: the unseen task must be completed without human intervention; clarifications are sent to all groups.**
- [ ] Which model identifiers does the campus platform expose, how large is the usage quota, and how are tokens for locally run Qwen embedding models priced? **Partly answered 2026-11-16:** quantized/local models are priced at their original model's official price. Identifiers and quota still open.

Added in this revision:

- [ ] Does the RMB 20 limit cover repeated runs of the same task, and do ablation or development runs count toward it? **Partly answered 2026-11-16:** RMB 20 per evaluation task included in the final report; development/ablation runs still open.
- [ ] May reported results, and the unseen-task run, be produced on the course-provided GPU?
- [x] What is our section's exact submission deadline? The assignment defines it relative to the first class of the final week. **TA answer 2026-11-17 (email): Dec 3, 2026, 23:59 Beijing time.**
- [x] (Asked 2026-11-17) Which validation split will the unseen task use? **TA answer 2026-11-17 (email): no guaranteed split type; the agent chooses the validation strategy from the task and data.**
- [x] (Asked 2026-11-17) Is the F1/MCC threshold tuned on the test set by the scorer? **TA answer 2026-11-17 (email): no; thresholds may be tuned on train/val/OOF predictions only and must be fixed before test evaluation.**
- [x] (Asked 2026-11-17) Is there a runtime limit on the unseen task? **TA answer 2026-11-17 (email): 24 hours for the unseen task; no separate runtime limit; the existing resource constraints still apply.**

### For you

- [x] Is Dec 3 the real submission deadline? **TA answer 2026-11-17 (email): yes, Dec 3, 23:59 Beijing time.**
- [ ] Do your teammates have Claude plans of their own, and which modules would each take?
- [ ] Which device is the main one for the unseen task, and is it the one with the RTX 3070?

* [ ] What are the course GPU's details: model, memory, operating system, access method, allowance, and whether storage persists?

### Sources

The evidence, measurements and prices behind this plan are in the Combined Strategy Playbook and the Nov 6 architecture and build plan. The detached-job test result is from your run today. Statements about Claude plans and Claude Code behaviour come from these pages, read as search extracts:

- [Use Claude Code with your Pro, Max, or Ultra plan](https://support.claude.com/en/articles/11145838-use-claude-code-with-your-pro-max-or-ultra-plan)
- [How do usage and length limits work?](https://support.claude.com/en/articles/11647753-how-do-usage-and-length-limits-work)
- [Keep Claude working toward a goal](https://code.claude.com/docs/en/goal)
- [Best practices for Claude Code](https://code.claude.com/docs/en/best-practices)
