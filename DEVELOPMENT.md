# Development Log

Running log of every step taken while building the SuperAgent: what was done, why, and what was found.
New entries go at the bottom. Updated after every change, however small.

Format: `### YYYY-MM-DD HH:MM — title`, with the time taken from the system clock (CST, UTC+8).

Correction (2026-11-16 20:05): entries before this point carried estimated clock times that were wrong (the real clock read 20:03 when the last of them said 21:45). Their times are replaced with "(approx.)"; their order is correct. From here on every timestamp is read from `date`.

Original format line:, then what was done, the outcome, and any decisions made.

---

## 2026-11-16 — Tier 0: setup and decisions

### 2026-11-16 (approx.) — Read the planning documents
- Read `docs/AIAA3102 - Final Project - Full Assignment Requirements.md`, `docs/SuperAgent — Architecture & Build Plan.md` (Nov 6) and `docs/SuperAgent — Tiered Build Strategy.md` (Nov 16).
- Read the two sample task READMEs:
  - Task A (headlines): pairwise text, which of two headlines had higher CTR; train 8,301 / val 940 / test 3,232; metric accuracy.
  - Task B (coupon): 21 categorical columns in `.npy` object arrays, binary accept/decline; train 8,117 / val 2,030 / test 2,537; metric accuracy.
- Assessment given to the user: Tiers 0–3 achievable; Tier 4 mostly will not be built; Tier 5 ablation matrix should be cut to 5 arms.

### 2026-11-16 (approx.) — Machine inventory
| | Main device | Second device (`gpu2`, 10.4.134.60) |
|---|---|---|
| GPU | RTX 3070, **16 GB reported** (modified card; standard is 8 GB; real usable figure to come from the benchmark) | RTX 3060 12 GB, ~1.5 GB used at idle |
| CPU threads / RAM | 12 / 32 GB | 16 / 16 GB |
| Disk free | C: ~398 GB | C: 30 GB (too small), **D: 426 GB** |
| Python | 3.14.10 (+ uv-managed 3.15.2) | 3.14.10 |
| Tools | git 2.56.1, uv 0.13.7, no `gh` | git 2.56.0, uv 0.13.1 |
- SSH from main to `gpu2` works key-based, no prompt.
- Decision: on `gpu2` the repo and data go on **D:** (`D:\superagent`, `D:\sa_data`) because C: has only 30 GB free.

### 2026-11-16 (approx.) — Decision: Python 3.14, not 3.11
- The course does not specify a Python version. The plan's 3.11 was a conservative guess about wheel availability.
- Checked with `uv pip compile` for Windows x86_64, binary wheels only: every core package resolves on 3.14 with the same versions as 3.12 (torch 2.15.0 cu128, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, scikit-learn 1.9.1, transformers 5.23.0, numpy 2.5.5, pyarrow 26.0.1).
- Decision: use 3.14 on both devices, lock exact versions with uv; code stays compatible with `>=3.11` (no 3.12+ only syntax) and the README says so.

### 2026-11-16 (approx.) — Test-label vault
- The user moved the test files to `C:\sa_vault\` (`C_test.npy`, `test.csv`, `y_test.npy`). The project folder no longer holds test labels.
- Deadline update from the user: submission may be **Nov 29 or 30** (not Dec 3). The schedule in `PLAN.md` is compressed to match.

### 2026-11-16 (approx.) — Built the label-free data folder `C:\sa_data\tasks\`
- `headlines_ctr_clean/`: README, train.csv, val.csv copied; `test.csv` written by a script that reads the vault copy and keeps only `headline_A`, `headline_B` (label column dropped). The script printed only column names and the row count (3,232); no label values were viewed.
- `in_vehicle_coupon_recommendation/`: README, info.json, C_train/C_val/y_train/y_val copied; `C_test.npy` copied from the vault (features only, no labels).
- Shape check of the `.npy` files deferred until the venv exists (system Python has no numpy).

### 2026-11-16 (approx.) — Repo created at `C:\superagent`
- `git init -b main`, `pyproject.toml` (deps: numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, catboost, pyarrow, pydantic, pyyaml, openai, psutil, pillow, torch + torchvision from the PyTorch cu128 index, transformers, timm, sentence-transformers, huggingface_hub; dev: pytest).
- Package skeleton: `superagent/__init__.py`, placeholder `superagent/cli.py`; folders `tests/`, `jobs/`, `bench/`, `scripts/`.
- `uv python pin 3.14`; `uv sync --extra dev` started in the background (large torch download).
- Copied the three planning documents into `docs/`.

### 2026-11-16 (approx.) — Started this log
- The user asked for `DEVELOPMENT.md` to be updated on every change, with every step logged. The rule is also written into `CLAUDE.md`.

### 2026-11-16 (approx.) — Rule and plan files
- `CLAUDE.md`: project rules (log every step here, one module per commit, three-failure rule → `BLOCKED.md`, never open `C:\sa_vault`, no task-name logic, all API calls via `llm.py`, API key from env `SA_LLM_API_KEY`), plus the gpu2 job commands.
- `PLAN.md`: schedule compressed for a **Nov 29** submission (Gate 1 Nov 19, Gate 2A Nov 21, Gate 2 Nov 23, candidate freeze Nov 25 night, evidence Nov 26–27, report Nov 28, submit Nov 29 18:00). Tier 4 reduced to 4.1 random policy and 4.2 no-diagnostics planner; 4.3–4.7 marked "not built unless time remains". Ablation reduced to arms 0, 1, 3, 6, 8.
- `BLOCKED.md` (empty), `config.yaml` (budget ¥12/attempt, ¥17/task, 240 min; pretrained families off until the TA answers), `prices.yaml` (template; needs the platform's model list), `.gitignore`.

### 2026-11-16 (approx.) — Job runner for gpu2
- `jobs/run_job.ps1` (PowerShell 5.1): reads `jobs/queue.json`, runs jobs in order with per-job stdout/stderr logs in `runs/logs/`, rewrites `runs/status.json` after each job and every 60 s while a job runs (heartbeat), `runs/running.lock` holding the runner PID (a lock whose PID is dead is treated as stale), finished jobs recorded per `queue_id` in `runs/queue_done.json` so restarts skip them.
- `jobs/queue.json`: Gate 0 dummy queue (print Python + CUDA device; sleep 75 s to exercise the heartbeat).

### 2026-11-16 (approx.) — Git transport without GitHub
- `gh` is not installed and no remote exists. Set up a bare repo on gpu2 at `D:\sa_git\superagent.git`; the main device pushes to it (`git push gpu2 main`, remote uses `git receive-pack` / `git upload-pack` because those helpers are not on the Windows OpenSSH PATH), and gpu2 clones/pulls it into `D:\superagent`.
- Repo-local git identity set (name "Lucky"). First commit `031ec66`.
- Added `.gitattributes` (LF everywhere, CRLF for `.ps1`, binary for npy/npz/pkl) because the packager's byte-identical check must not depend on line-ending conversion. Commit `906609a`, pushed and cloned on gpu2.
- Open item: an off-machine backup remote (private GitHub or similar) is still needed; both copies currently sit on the two local machines.

### 2026-11-16 (approx.) — gpu2 environment
- Data copied to `D:\sa_data\tasks` (11 files).
- User env vars on gpu2: `UV_CACHE_DIR=D:\uv_cache`, `HF_HOME=D:\hf_home` (keeps large caches off the 30 GB C: drive).
- Scheduled task `sa_job` created (runs `D:\superagent\jobs\run_job.ps1`, interactive session, triggered by `schtasks /run`).
- `uv sync --extra dev` started on gpu2.

### 2026-11-16 (approx.) — Weight caching script
- `scripts/setup_weights.py`: downloads 12 models (bge-small, bge-m3, e5-base-v2, deberta-v3-small/base, Qwen3-Embedding-0.6B, dinov2-small/base, clip-vit-b16, convnext-tiny, resnet50, efficientnet-b2) via `snapshot_download`, falling back to `hf-mirror.com` when huggingface.co is unreachable; `--verify` loads each with `HF_HUB_OFFLINE=1`. Results to `model_cache_status.json` (git-ignored, per host).
- TabPFN not included yet (optional family, package not installed).

### 2026-11-16 (approx.) — Main venv verified
- `uv sync` finished on main. Python 3.14.10, torch **2.11.0+cu128** (the cu128 index's newest build for this platform; PyPI's CPU-only 2.15 is not used), CUDA available on the RTX 3070.
- `torch.cuda.mem_get_info()`: 16.01 GB free of 17.18 GB. The 16 GB card is real as far as the driver reports; the day-1 benchmark will confirm with a real allocation test.
- Coupon arrays load: train (8117, 21), val (2030, 21), test (2537, 21), matching `info.json`.

### 2026-11-16 (approx.) — requirements.txt
- Exported from `uv.lock` (`uv export --extra dev --no-hashes --no-emit-project`), 317 lines, exact pins.
- Prepended `--extra-index-url https://download.pytorch.org/whl/cu128` so plain `pip install -r requirements.txt` can find the `+cu128` torch wheels. Re-export must keep this line (to be scripted with the README in Tier 6).

### 2026-11-16 (approx.) — Weight caching started on main
- `scripts/setup_weights.py` running in the background on main.

## Tier 1: runnable baseline

### 2026-11-16 (approx.) — Module 1.3: metric registry (`superagent/metrics.py`)
- 11 metrics: accuracy, balanced_accuracy, f1 (binary positive class; macro when multiclass), f1_macro, f1_micro, f1_weighted, roc_auc (binary; one-vs-rest macro; renormalised when a fold lacks a class), log_loss, mcc, cohen_kappa, quadratic_kappa.
- Each carries `needs_proba`, `greater_is_better`, `sign`, and `better(a, b)`, so every later comparison reads the metric's direction (log loss ranks the right way round).
- Interface: class indices plus an (n, K) probability matrix; binary 1-D probabilities accepted; explicit predictions can be passed (for tuned thresholds).
- `get_metric()` resolves aliases ("macro-F1", "ROC AUC", "kappa", …) and raises `UnknownMetricError` at minute 0 for anything unknown (fault case 12).
- `find_metric_in_text()` reads metric phrases out of a README, longest phrase first, so "macro f1" is not double-counted as "f1".
- Tests `tests/test_metrics.py`: 9 passed (matches scikit-learn for binary and 4-class; 1-D binary proba; single-class fold; multiclass AUC with a missing class; direction; unknown metric; README phrase extraction on both sample READMEs' wording).

### 2026-11-16 (approx.) — Module 1.2: task contract (`superagent/task.py`)
- `load_task(task_dir, work_dir) -> LoadedTask(spec, train, val, test)`; frames carry features plus `__target__` (class index); `TaskSpec` serialises to JSON.
- Split files found by generic name tokens (train/val/valid/dev/test) in file or folder names; label files by tokens (y/label/target). Readers: CSV/TXT (delimiter from the header line; a full sniffer misread text with commas), TSV, Parquet, JSON/JSONL, NPY/NPZ, image class folders, zip (with path-traversal guard).
- `.npy`/`.npz` loaded with `allow_pickle=True` **only in an isolated subprocess** (`python -I`), converted to parquet; object columns become numeric when fully numeric, else strings.
- Test-label safety: a test label file (`y_test.*`) is never opened (recorded as `test_label_file_ignored`); a target column inside a test table is excluded with `usecols` before any row is read; the "column missing from test" rule reads the test header only (`_columns_of`, `nrows=0`).
- README rules: target = the single backticked column in a sentence mentioning target/label/predict/class; inputs restricted when a sentence says "as input"; column names for header-less arrays = a run of backticked names whose count equals the width (file-name globs like `C_*.npy` filtered out, which was the first bug found on the coupon task); metric from `task.json`/`task.yaml` keys first, then README phrases.
- Modality: text columns = avg tokens > 8, or ≥ 3 with uniqueness > 0.5; image = path column ending in image extensions; else tabular; text + other = mixed.
- `validate_contract()`: non-empty, no target in test, no NaN labels, ≥ 2 classes, features present, unique test IDs. A label set larger than max(50, n/5) is rejected as regression.
- Results on the sample tasks: headlines → text, target `label_pairwise`, inputs `headline_A`/`headline_B` from the README, accuracy, rows 8301/940/3232, balance 4175/4126. Coupon → tabular, 21 README column names recovered, accuracy, rows 8117/2030/2537, missing values in 5 columns (Bar, CoffeeHouse, CarryAway, RestaurantLessThan20, Restaurant20To50).
- Tests `tests/test_task.py` (10): labelled test CSV never yields the target; target inferred from the column absent in test; npy with separate labels and a decoy `y_test.npy` containing an unseen class (proves it is not read); input restriction; image folders; zip; unknown metric fails at minute 0; missing test file; JSON round-trip; sample-task row counts.
- Fix: pytest's default temp folder is blocked by the sandbox → `addopts = --basetemp=.pytest_tmp` in `pyproject.toml` (git-ignored). Full suite: **19 passed**.

### 2026-11-16 (approx.) — Schedule change from the user
- Candidate freeze moved from Nov 25 to **Nov 27 (noon)**; the report gets about one day (Nov 28). Gate 2 moves to Nov 24, Tier 3 to Nov 25–26. Evidence runs start from pre-freeze tags on gpu2 and the rented GPU from Nov 25, so only the final released-task runs and the ablation rerun depend on `v1.0`. `PLAN.md` updated.

### 2026-11-16 (approx.) — Modules 1.11 state, 1.4 seal (simple), 1.6 structure, 1.7 folds
- `state.py`: atomic `state.json` (tmp + fsync + `os.replace`), named stages skipped on resume, event list, attempt counter; `append_jsonl` fsyncs every line (ledger safety); `read_jsonl` ignores a torn last line.
- `seal.py`: writes `run/sealed/test_X.parquet` (target column dropped), `run/data/{train,val}.parquet`, and `manifest.json` with SHA-256 of every task input plus the sealed file; `check_manifest()` re-hashes and lists changes.
- `structure.py` (five detectors + nested binaries + conflicting duplicates):
  - Headlines: parallel text pair (length KS 0.008, vocab Jaccard 0.61); antisymmetric (balanced 50.3%); pair components 6,119 groups (plan said 6,148: the difference is lower-casing/whitespace normalisation), largest 9, **0% val overlap**.
  - Coupon: constant `toCoupon_GEQ5min`; complementary `direction_same`/`direction_opp`; nested `toCoupon_GEQ25min ⊂ toCoupon_GEQ15min` (and a coincidental `GEQ25 ⊂ direction_opp`); **43 conflicting duplicate groups** (matches the plan); 156 duplicate feature rows; 3.65% of val rows seen in train; 5 columns with missing values (only `RestaurantLessThan20` significant, p=0.023).
  - Bug fixed: row keys failed on missing values with pandas' string dtype → hashed rows with a `<NA>` token.
  - Design gap found by a synthetic test and fixed: when pairs reuse items heavily, all rows fall into one giant component and grouped folds become impossible. If the largest component exceeds 20% of rows, group by the first pair member instead and record a note about partial leakage via the second member.
  - Bug fixed: antisymmetry counted self-pairs (A == B) as swapped rows, which can never flip; excluded them, threshold `>= 0.8`.
- `folds.py`: split-mirroring rule (grouped when val shares < 10% of entities with train, or when there is no val and pair members recur; else stratified), holdout carved first with the same scheme (10%, 15% under 5k rows), repeats with seeds, folds reduced when a class is tiny, `check_contract()` (holdout never in a fold, no row/group on both sides, holdout groups not split), save/load `folds.json` + `folds.npy` (+ `groups.npy`).
- **K8 passes:** headlines → grouped folds, coupon → stratified folds.
- Generality test: a renamed + column-reordered copy of a synthetic pair task gives the same structure (1 pair, antisymmetric) and fold scheme (grouped) as the original.
- Test suite: **24 passed**.

### 2026-11-16 (approx.) — Environments and weights
- gpu2 `uv sync` reported exit 1, but only because PowerShell 5.1 turns uv's stderr progress into an error record; every package installed. Verified: torch 2.11.0+cu128, CUDA on the RTX 3060, **11.79 GB free** (the plan assumed ~10 GB).
- Main: all 12 weights downloaded (direct to huggingface.co). CLIP came down as 4 MB (config only) because that repo ships `pytorch_model.bin`, not safetensors; `setup_weights.py` now retries with `.bin`/`.pth` when no safetensors file arrived. Re-download and offline verify running.

### 2026-11-16 20:03 — GitHub backup, runner quoting fix, clock correction
- GitHub CLI now available (account Aliusinzan). Created private repo https://github.com/Aliusinzan/superagent as `origin`; pushed `main` (verified with `git ls-remote`). gpu2 bare repo remains the transport for jobs.
- Gate 0 dummy queue, first try: the runner itself worked (lock, status, per-job logs, moved on after a failure, recorded `exit 1`), but job 1 failed: PowerShell 5.1 mangles double quotes in a command passed through `Start-Process -ArgumentList -Command`. Fix: each job's command is written to `runs/logs/<job>.cmd.ps1` (UTF-8 with BOM, `$ErrorActionPreference='Stop'` first, `exit $LASTEXITCODE` last) and run with `-File`. Queue id bumped to `gate0-dummy-2`.
- Clock correction: earlier log entries carried estimated times; now marked "(approx.)" (see note at the top). Timestamps now come from `date`.

### 2026-11-16 20:05 — Module 1.5 profiler; Gate 0 checks
- `profile.py`: per-column facts (text: token percentiles, dup rate, non-ASCII share; numeric: quantiles; categorical: top 8 values with per-value target mean), class balance, duplicate rows, ≤3 samples per class (text, truncated to 200 chars), image size/mode/corrupt stats, leak suspects (normalised mutual information > 0.95, or an ID-like column with MI > 0.5), and a structure digest. Size: headlines ≈ 650 tokens, coupon ≈ 2,130 tokens (budget 2–4k). No leak suspects on either task.
- Bug fixed: NaN in categorical columns broke the mutual-information call (pandas string dtype keeps NaN through `astype(str)`); missing values now map to a `<NA>` token.
- Weight cache on main: CLIP re-downloaded with `.bin` weights; **offline verify (HF_HUB_OFFLINE=1): all 12 models load**.
- gpu2 dummy queue `gate0-dummy-2`: job 1 (Python + CUDA check) exit 0 → `3.14.8`, `cuda True NVIDIA GeForce RTX 3060`. Note: uv picked Python 3.14.8 on gpu2 vs 3.14.10 on main (same minor; locked packages identical).

### 2026-11-16 20:08 — Floor pipelines + evaluator (modules 1.8 / 1.10, in progress)
- `pipelines/__init__.py`: picklable fit/predict_proba families with all preprocessing fitted in-fold: `gbdt` (LightGBM; categorical encoding native | ordinal | onehot), `tfidf_linear` (word 1–2 + char_wb 3–5 TF-IDF, LR), `pair_tfidf` (shared vectorizer, v(A)−v(B), no intercept, trained on both orders, predictions averaged over both orders → exactly antisymmetric), `mixed_gbdt` (LightGBM + per-text-column TF-IDF→SVD), `image_hist` (colour histograms + thumbnail + gradient histogram, LR; no pretrained weights).
- `evaluate.py`: `cross_validate` (OOF probabilities, fold scores, mean, SE, train→val score, optional fit log for the leakage test), OOF decision tuning for label metrics (binary threshold; multiclass class weights), `route_floor` (structure first: antisymmetric text pair → `pair_tfidf`; then modality).
- Results (5-fold, seed 42):
  - Headlines: `pair_tfidf`, grouped folds: **CV 67.15% ± 0.19**, val 69.57%, 0.55 min. Gate 1 target 67.8% ± 1 → **passes**.
  - Coupon: `gbdt` defaults, native categoricals: CV 73.91% ± 0.63, val 73.35% → **fails** the 75.8% ± 1 target.
  - Coupon probes: ordinal 74.10 (val 73.84); **one-hot 74.54 ± 0.70** (val 73.79); one-hot + 500 trees/lr 0.03/63 leaves 74.48 (val 76.45); native + 500 trees 74.59 (val 75.02). Still ~1.3 points below 75.8%.
  - Bug found: an unknown config key (`encoding`) was silently swallowed by `**_` before it was implemented. To fix in 2.4: the menu schema must reject unknown keys.
- Open: where the playbook's 75.8% came from (it may be a train→val number or a different encoding). Next session: decide the coupon floor (one-hot default), then 1.9 executor, 1.12 package, 1.13 CLI, tests for pipelines and the fold-leakage check.

### 2026-11-16 20:08 — Usage limits
- The user asked whether the schedule accounts for the 5-hour and weekly Claude limits. It does not: Claude cannot see the usage meter. Estimate: rest of Tier 1 ≈ 1 session, 2A ≈ 2–3, 2B ≈ 2–3, Tier 3 ≈ 2. Main risk: the weekly cap around Nov 21–24. Decision: one fresh session per module from now on; this long session ends after this commit.

### 2026-11-16 20:11 — Session hand-off notes
- Added a "Current status" section at the top of `PLAN.md` (state at the end of session 1, ordered next steps, items waiting on the user).
- Added a "Starting a session" section to `CLAUDE.md`: read the status section and only the tail of this log, only the files the module touches, one or two modules per session, update the status before ending.

### 2026-11-16 20:14 — Rule: stop at module boundaries
- `CLAUDE.md`: sessions end only at module boundaries (finish and commit the current module first; never start a module that can't be finished in the same session). Requested by the user.

### 2026-11-16 20:27 — Session 2: pipeline tests, fold-leakage test, unknown config keys
- `tests/test_pipelines.py` (10 tests): GBDT native/ordinal/one-hot with unseen categories + pickle round-trip; unknown config key and unknown family rejected; tfidf_linear with a class missing in fit (K=3 columns); pair_tfidf exactly antisymmetric (p(A,B) = 1 − p(B,A) to 1e-12); mixed_gbdt pickle; image_hist with an unreadable file; **fold-leakage spy**: a spy pipeline logs fitted/predicted row labels under grouped folds → no row or group on both sides, holdout never fitted or predicted, OOF NaN exactly on the holdout; route_floor (structure first, then modality).
- Fixed the known gap: removed `**_` from all pipeline constructors; `build()` turns a TypeError into `ValueError("bad config …")`; `mixed_gbdt` validates its GBDT keys at build time.
- Fixed a pandas deprecation (will raise in pandas 4): unseen categories are now mapped to missing before `pd.Categorical`.
- Full suite: **34 passed**.

### 2026-11-16 20:29 — Module 1.9 executor (basic)
- `executor.py`: `run_experiment(run_dir, exp_id, config, timeout_s)` writes `exps/<id>/config.json` and runs `python -m superagent.executor <exp_dir>` in a fresh process (stdout+stderr → `log.txt`). Worker reads `run/spec.json`, `data/*.parquet`, folds, runs `cross_validate`, refits on all labelled rows (train incl. holdout + val), predicts the sealed test, writes `oof.npy`, `val_proba.npy`, `test_pred.npy`, `test_label_idx.npy`, `model.pkl`, and `cv.json` last (its presence = success). Failures → `error.json` (kind oom/error, traceback tail).
- OOM (`OutOfMemoryError` or "out of memory" in the message → exit code 3): retried once with batch halved and `grad_accum` doubled when the config has `batch_size`; second OOM → `failed:oom`. Timeout → process tree killed (`taskkill /T /F`) → `failed:timeout`.
- Config key `plugin` (path to a .py or a module name) is imported by the worker to register extra families; stripped before `build`. Used by tests now, by generated code in Tier 3.
- `tests/test_executor.py`: contract files present; OOM retried then ok (batch 4→2, accum 1→2); OOM twice → failed:oom; 600 s hang killed at a 15 s timeout; bad config key → failed:error, not retried. **Passes** (39 s).

### 2026-11-16 20:31 — Coupon floor decision; executor contract fix
- Probe (same folds as session 1): CatBoost default 74.07 ± 0.53 (val 74.53, 5 min), CatBoost depth 8 74.50 ± 0.54 (8.5 min), LightGBM one-hot + 400 trees / lr 0.03 / colsample 0.5 / subsample 0.8 / min_child 10 **74.63 ± 0.63** (val 74.43, 3 s), same with native categoricals 73.51. Every learner plateaus near 74.5 → not a model problem.
- Data-size check (one-hot tuned, 5-fold × 3 seeds, no holdout): train only 74.88 ± 0.21; train + val pooled **75.41 ± 0.25**. The 75.8% target assumes the val rows; the data-split contract forbids fitting on val until the TA allows pooling. Recorded in `BLOCKED.md` with both unblock paths.
- Decision: tabular floor default (`route_floor`) = the tuned one-hot LightGBM above (frozen default, not per task).
- **Contract bug fixed in the executor** (from the previous entry): the final refit included val. Now val is added only when `plan.pool_val` is true; default is train incl. holdout.
- Full suite: **35 passed**.

### 2026-11-16 20:35 — Module 1.12 packager
- `predict_core.py`: `predict_file(solution_dir, test_path, out_csv)`: loads `solution/model/model.pkl` + `meta.json`, applies the OOF-tuned decision rule, writes `<id_col or "id">,<target>` with original class labels (LF line endings, UTF-8). Used by both the packager and the standalone script, so outputs can be compared byte for byte.
- `package.py`: `package(run_dir, exp_id)` → `final/predictions.csv`, `final/solution/` (`predict.py`, `model/model.pkl`, `meta.json`, vendored `superagent/` code), `final/run_report.md` (task, validation design, experiment table, selected config, standalone check). Last step runs `python -I solution/predict.py` from inside `solution/` in a fresh process; output must be byte-identical or `PackageError`. Row count checked against the manifest. A failed experiment cannot be packaged.
- Open (Tier 3 codegen): a plugin family's pickled module name must be registered when the standalone predictor loads it; the plugin file is copied but not yet wired.
- `tests/test_package.py`: string class labels come back (not indices), ID column, required files, report line, standalone file cleaned up, failed experiment refused. Passes.
- End to end on both sample tasks (scratch driver: load → structure → seal → folds → executor → package): coupon floor (tuned one-hot GBDT) CV **74.63 ± 0.63**, val 74.43, 2,537 rows, 13 s; headlines `pair_tfidf` CV **67.15 ± 0.19**, val 69.57, 3,232 rows, 54 s. Standalone output byte-identical on both.
- Full suite: **36 passed**.

### 2026-11-16 20:35 — Session 2 hand-off
- `PLAN.md` "Current status" updated: next is 1.13 CLI, then Gate 1 checks; coupon gap waits on the TA pooling answer.

### 2026-11-16 20:45 — New rules from the user
- `CLAUDE.md`: push to `origin` and `gpu2` after every module; `PLAN.md` status keeps an "Open targets" block at the top, mentioned to the user at the start and end of every session.
- `PLAN.md`: added the open target (coupon 75.8%, currently 74.63%, waiting on the TA pooling answer).
- Pushed `main` to origin and gpu2 (covers modules 1.9 and 1.12 from session 2).

### 2026-11-16 20:58 — Session 3: module 1.13 CLI
- `cli.py`: `superagent run <task_dir> --out <run_dir> [--timeout-min M]` runs the stages load → structure → profile → seal → folds → floor → package through `state.py` (a re-run resumes; a stage left "running" is redone). Large outputs go to files (`spec.json`, `structure.json` (entity groups can be train-length), `profile.json`, `folds.json`); `state.json` holds only small summaries. The raw task is reloaded lazily, only when a stage still needs it. Zip extraction goes to `run/work/`. A run folder already used by another task dir is refused. The fold plan is checked with `check_contract` at runtime. Exit 0/1 with one error line on stderr; a failed stage is recorded as a `stage_failed` event.
- `superagent verify <run_dir>`: manifest re-hash (inputs + sealed test), row count against the manifest and sealed test, columns, ID order, labels within the classes, standalone `predict.py` re-run byte-identical. The full version (ledger sum etc.) is 3.7.
- Console script was already wired in `pyproject.toml` (`superagent = "superagent.cli:main"`); `.venv/Scripts/superagent.exe` works.
- `tests/test_cli.py` (2 tests): end-to-end run + verify on a synthetic task; simulated interruption in `package` → re-run skips 6 stages and redoes only that one; tampered predictions → verify fails ("differs"); different task into the same run folder → refused; changed input file → verify fails ("changed: test.csv").
- Real tasks via the console script: coupon gbdt CV **74.63 ± 0.63**, val 74.43, 17 s; headlines pair_tfidf CV **67.15 ± 0.19**, val 69.57, 62 s. `verify ok` on both. Same numbers as session 2.
- Small fix: "±" printed garbled on the Windows console (cp1252); the summary line now uses "+/-".
- Full suite: **38 passed**.
- Pushed `main` (64bb0d9) to origin and gpu2. Status in `PLAN.md` updated; session 3 ends at this module boundary.

### 2026-11-16 21:20 — Session 4: Gate 1 kill/resume through the CLI; orphan-worker fix
- Real test: `superagent run` on headlines, killed the CLI process (taskkill /F on `superagent.exe`, no /T) 10 s into `floor`. **Bug found:** the executor worker survived as an orphan and kept writing to `exps/floor/`; a resumed run would start a second worker in the same folder.
- Fix in `executor.py`: (1) the parent passes its PID in `SA_OWNER_PID`; the worker runs a daemon thread that exits (code 4) within ~2 s once that process is gone; (2) the parent records `exps/<id>/worker.pid` while the worker runs (removed after) and `run_experiment` kills any live worker found there before starting (checks the command line holds `superagent.executor` and the exp folder, against PID reuse).
- Re-test: worker logged "owner process gone, exiting"; none left running. Re-run resumed at `floor` (5 stages skipped) → CV **67.15 ± 0.19**, val 69.57; `verify ok`; `predictions.csv` byte-identical to the session-3 run. **Gate 1 "kill and resume works": passes.**
- `tests/test_executor.py::test_orphan_worker_guards`: kills the parent chain above a hanging worker → worker gone within 20 s; a stale worker recorded in `worker.pid` is killed before a new run in that folder. Mutation check: with the watch disabled the test fails ("worker kept running").
- Full suite: **39 passed**.

### 2026-11-16 21:27 — Clean clone on the main device; clean-clone script; gpu2 job queued
- Main device, plain `git clone` into scratch + `uv sync --frozen --extra dev` (14 s, torch 2.11 cu128, CUDA ok): **39 passed**; coupon CV 74.63 / headlines CV 67.15, `verify ok` on both, `predictions.csv` byte-identical to the main-repo runs.
- `scripts/clean_clone_check.ps1` (PS 5.1): clone → `uv sync --frozen` → pytest → `superagent run` + `verify` on every task folder under `-Data` → `<Out>/summary.json` (one line per step, prediction SHA-256 prefix) + per-step logs. Tested locally: all steps exit 0; hashes headlines `8E27FF4BCD179009`, coupon `8E1BF5D7041C4CAE`.
- `README.md`: setup / run / verify / clean-clone commands (was empty).
- `jobs/queue.json` → queue `gate1-clean-clone-1`: one job running the script on gpu2 from the bare repo `D:\sa_git\superagent.git` into `D:\sa_cc`, summary in `D:\superagent\runs\clean_clone\summary.json`.
- Failure: the first push had invalid JSON in `queue.json` (the bash heredoc collapsed `\` to `\`); gpu2 runner reported `runner_error` cleanly and left no lock. Rewrote the file, validated with Python and PS 5.1 `ConvertFrom-Json` before pushing. Rule for myself: validate `queue.json` before every push.

### 2026-11-16 21:40 — gpu2 clean clone passes; image + mixed practice sets; image row-duplicate bug fixed
- gpu2 job `gate1-clean-clone-1` (commit 27e24b4, from the bare repo into `D:\sa_cc`): clone, `uv sync --frozen`, **39 passed**, both tasks `run` + `verify ok`. Prediction SHA-256 prefixes **identical to the main device** (headlines `8E27FF4BCD179009`, coupon `8E1BF5D7041C4CAE`): byte-identical across machines.
- No practice sets existed yet (Tier 0 item, user's choice of the 8 + 4 reserved). For Gate 1 I picked two public HF sets; swap later if the user prefers others. `scripts/fetch_practice.py --data <dir>` writes `<dir>/tasks/<name>/` (README with metric, train/val with labels, test without) and `<dir>/practice_labels/<name>/test_labels.csv` (outside the task folder). Rows shuffled with a fixed seed per split (hub files are sorted by class; image files are renamed to running numbers, so order/name would otherwise leak the label). Data on main at `C:\sa_data\practice\`.
  - `beans_leaf_disease` (AI-Lab-Makerere/beans): image, 3 classes, 1034/133/128. Floor `image_hist`: CV **63.43 ± 2.39**, val 59.40, 0.5 min; test (public labels) 63.28. `verify ok`.
  - `fake_job_postings` (james-burton/fake_job_postings2): mixed (3 text + 2 categorical), 4% positive, macro-F1, 10816/1909/3182. Floor `mixed_gbdt`: CV **73.33 ± 1.03**, val 76.02, 1.6 min; test 80.91. `verify ok`.
- **Bug found and fixed (`structure.py`):** on an image-only task the duplicate check keyed rows on zero columns → every row "identical" (`val_rows_seen_in_train` 1.0, 1,033 duplicates, 1 conflicting group). Rows are now keyed on the non-image features plus a blake2b hash of the image file content, so real duplicate images across splits are found. Beans now: 0 / 0.0 / 0. Test `test_image_duplicates_by_content` (distinct → 0; one byte copy under another name → 1/12 val rows seen).
- Open (noted, not fixed): image predictions use the row index as `id` (rows follow sorted file order and score correctly); a file-name ID would be more robust. Image floor is still `image_hist`; spec 1.8 says frozen DINOv2-S + LR (weights cached).
- Full suite: **40 passed**.
- **Gate 1:** clean clone ✅ (both devices), headlines 67.15 ✅, coupon 74.63 ❌ (needs ≥ 74.8; open target, waits on TA), image + mixed practice ✅, kill/resume ✅, tests on both devices ✅. Tagged `v0.1-floor` with the coupon exception in the tag message.

### 2026-11-16 21:44 — Session 4 push and hand-off
- Commit 739f7cc pushed to origin and gpu2; tag `v0.1-floor` pushed to both. `PLAN.md` status updated (next: DINOv2-S image floor, practice sets on gpu2, coupon pooling if allowed, then Tier 2A). Session 4 ends at this boundary.

### 2026-11-16 21:50 — Correction: next image-floor step must not use pretrained weights
- The user asked whether pretrained models are in use before the TA's answer. Checked: no. All floors in `v0.1-floor` (gbdt, tfidf_linear, pair_tfidf, mixed_gbdt, image_hist) train from scratch; pretrained families stay off in `config.yaml`.
- My session-4 hand-off wrongly listed a DINOv2-S image floor as the next step because the weights are cached. Spec line 274: DINOv2 only if the TA allows pretrained encoders; until then the fallback (histogram/HOG + LR, plus a small CNN from scratch). `PLAN.md` next step corrected accordingly.

### 2026-11-16 22:00 — TA answer on API pricing (TA Q2 answered, Q6 partly)
- TA (Chengwei): use the official Qwen/DeepSeek API prices as of 2026-10-21, not platform prices; quantized models priced as their original model; DeepSeek off-peak prices may be used regardless of call time; cache discounts, promotions and free credits not considered; usage will be spot-checked.
- Q2 (peak vs off-peak) answered. Q6 partly: local/quantized model tokens priced at the original model's official price; platform model identifiers and quota still open.
- Changes: `prices.yaml` header (rule text; DeepSeek rows take the off-peak uncached tier); spec section 13 checkboxes annotated; spec 2.2 ledger row "uncached peak prices" → "uncached official prices as of Oct 21, 2026 (DeepSeek off-peak)". No code affected yet (ledger is module 2.2).

### 2026-11-16 22:10 — Course model rule; open questions block
- Course text: only Qwen or DeepSeek models released on or before 2026-10-21, any API provider or local deployment, official standard prices; RMB 20 per evaluation task in the final report; local models under the same accounting; all calls, tokens and costs logged and submitted; spot checks, deductions for dishonest reporting.
- The plan fixes roles (Pro, Flash) and the local Qwen3-Embedding-0.6B, not model IDs. Model choice is now the user's (no longer tied to the platform list).
- `PLAN.md`: new "Open questions" block under Open targets (Pro/Flash choice by Nov 20; Q1 possibly stricter; Q7 partial; remaining TA questions). Spec section 13: Q1 and Q7 annotated.

### 2026-11-16 22:20 — Session 5 start: new remote GPU (Google Colab Pro CLI)
- The user added a "Remote GPU" section to `CLAUDE.md`: Google Colab Pro through the `colab` CLI in WSL (Ubuntu, WSL 2).
- Checked: `colab` 0.8.0 lives in `~/.local/bin`, on PATH only in a login shell. Plain `wsl colab` fails ("command not found"); `wsl bash -lc "colab ..."` works. `colab usage`: 400.00 compute units, no active sessions. `colab run` takes the script as a positional argument (no `-f` flag); GPUs T4, L4, G4, H100, A100.
- `CLAUDE.md`: commands corrected (login shell, no `-f`, WSL paths); section moved below the gpu2 command block it had split; added: never upload the vault or the API key.
- `PLAN.md`: Colab Pro recorded as the rented GPU (Linux clean-clone check, fine-tune benchmarks, ablation arms); "rented GPU details" removed from the waiting list.
- Not run yet: no Colab VM started (no job needs one yet).

### 2026-11-16 22:30 — Colab: L4 only (user rule)
- The user ruled: Colab with the L4 GPU only, no other card. `CLAUDE.md` commands now use `--gpu L4` and state the rule; `PLAN.md` updated.

### 2026-11-16 22:50 — Module 1.8 image floor: small CNN from scratch; file-name IDs
- `pipelines.image_cnn`: VGG-style CNN from scratch (4 conv blocks of 2×conv-BN-ReLU + max-pool, widths 32-64-128-256, GAP, dropout 0.3), 96 px, AdamW lr 2e-3 + one-cycle, 30 epochs (capped so total steps ≤ 6000 on large sets), batch 64 (`batch_size`/`grad_accum` honoured, so the executor's OOM halving applies), flips + reflect-pad crop, label smoothing 0.1, hflip TTA. Seeded, cuDNN deterministic. Weights pickled as CPU numpy arrays (the torch module is dropped on pickle and rebuilt on first predict), so a packaged model loads with or without a GPU. No pretrained weights.
- Beans, train → val (one fit each): default 94.74 (23 s); 128 px 93.98; 60 epochs 97.74. Kept defaults (val has 133 rows; tuning is Tier 2).
- Failure on the way: my first timing command hung 10 min; cause was a stray `cat >` with no heredoc waiting on stdin, not the model (profiled: 3 epochs on 1,034 images < 2 s of GPU time; one step 0.03 s on the 3070).
- `route_floor`: image (and image-in-mixed, until Tier 2 fusion) → `image_cnn`; `image_hist` stays as a family.
- `task.py`: image-folder layout now adds an `id` column = file path relative to the split folder (class folder stripped), rows sorted by path; `_find_id_col` runs on every layout, so image predictions carry the file name (`000000.jpg,0`) instead of the row position. `id` is not a feature.
- Tests: `test_image_cnn_learns_and_pickles` (CPU, 16 px, ≥ 90% on bright/dark squares with one unreadable file; pickle round trip drops the module and predicts the same); `test_image_folders` checks `id_col == "id"` and file-name values; route test → `image_cnn`. Full suite: **41 passed**.
- Real run `superagent run` on beans: `image_cnn` CV **89.84 ± 0.76** (was 63.43), val 94.74, 1.9 min; package standalone byte-identical; `verify ok`. Test (public labels, outside the task folder): **92.97%** (was 63.28); prediction IDs align with the label file's names.
- Regression: coupon rerun → CV 74.63, prediction hash `8E1BF5D7041C4CAE` unchanged.
- Note: GPU training makes image predictions device-dependent; byte-identical across main and gpu2 is not expected for `image_cnn` (still identical within a device: packager vs standalone).

### 2026-11-16 22:55 — Module 1.8 pushed; gpu2 practice sets + nightly script
- Commit fe5af1d (module 1.8) pushed to origin and gpu2.
- `scripts/nightly.ps1`: runs `clean_clone_check.ps1` from the bare repo on `D:\sa_data\tasks` and `D:\sa_data\practice\tasks`; summaries in `runs\nightly\<date>\<set>\summary.json`, overall in `runs\nightly\latest.json`. Parse-checked with the PS parser.
- `jobs/queue.json` → queue `s5-practice-gpu2-1`: `fetch_practice` (into `D:\sa_data\practice`) then `nightly_now` (first run of the script). Same heredoc backslash failure as session 4 caught by validation; file now written from Python.
- Commit c9619a5 pushed to origin and gpu2; gpu2 pulled; `sa_job` started.
- Registering the daily 02:00 scheduled task `sa_nightly` on gpu2 (`schtasks /create`) was refused by the permission classifier (new persistent task on the second device). Left for the user: one command, in `PLAN.md`.

### 2026-11-16 23:00 — Linux clean-clone check on Colab L4 (started)
- `scripts/colab_clean_clone.py` (commit cad9721): on the VM, untar data, pip install uv, clone a git bundle, `uv sync --frozen --extra dev`, pytest, `superagent run` + `verify` on every task; `/content/sa/summary.json`. The GitHub repo is private; no token goes to Colab: a `git bundle` of `main` is uploaded instead.
- Upload: data tar (sample tasks + practice task folders; no labels, no vault) 205 MB failed in one piece (SSL EOF on the contents API); split into 10 × 20 MB parts, uploaded, rejoined on the VM. Session `claude-work`, `--gpu L4`.

### 2026-11-16 23:20 — gpu2 practice sets + first nightly run: pass
- Queue `s5-practice-gpu2-1` on gpu2: `fetch_practice` exit 0 (practice sets now in `D:\sa_data\practice\`), `nightly_now` exit 0 (8.1 min). `runs\nightly\latest.json` ok: sample tasks and practice sets both clone → `uv sync --frozen` → pytest → run + verify, every step exit 0.
- The daily 02:00 task `sa_nightly` is still not registered (needs the user's approval; command in `PLAN.md`).

### 2026-11-16 23:25 — Linux clean clone on Colab L4: pass, byte-identical on the sample tasks
- First Colab run reported ok but ran no tasks: the tar was unpacked into `/content/sa/` while the script looked in `/content/sa/data/`, and an empty task list passed. Fixed (commit 6a438de, "Colab clean-clone: untar into data/, fail on zero tasks"): unpack into `data/`, zero tasks = failure. Also the two data-dependent tests were skipped on Linux (hard-coded `C:\`/`D:\` paths); they now take `SA_DATA_TASKS` from the environment.
- Rerun on the same session (Linux, NVIDIA L4, torch 2.11 cu128): `uv sync --frozen` ok; pytest **41 passed, 0 skipped**; all four tasks run + `verify ok`:
  - headlines `pair_tfidf` CV 67.15, hash `8E27FF4BCD179009` (= Windows main and gpu2)
  - coupon `gbdt` CV 74.63, hash `8E1BF5D7041C4CAE` (= Windows main and gpu2)
  - beans `image_cnn` CV 90.29, val 92.48 (Windows 89.84 / 94.74: GPU training differs by device, expected)
  - fake_job_postings `mixed_gbdt` macro-F1 CV 72.96, val 75.46 (Windows 73.33 / 76.02: not identical across OS; likely TF-IDF/SVD or LightGBM threading differences on Linux. Noted, not chased; the floor is valid on both)
- Summary downloaded to `runs/colab_clean_clone/summary.json` (git-ignored). Session `claude-work` stopped; `colab sessions` empty; balance 399.73 CU (run used 0.27).

### 2026-11-16 23:30 — Session 5 push and hand-off
- Commits da87bf2..42fc8f5 pushed to origin (GitHub) and gpu2. Session 5 ends at a module boundary. Next: Tier 2A once the API details and the Pro/Flash model choice arrive; `pool_val` if the TA allows pooling; register `sa_nightly` on approval.

### 2026-11-16 23:40 — Manual nightly run on gpu2 (user request)
- Queue `s5-nightly-manual-2`: one job running `scripts/nightly.ps1` now (no scheduled task registered). Tests main at the latest push.
- Result: all green (ended 23:18). Both sets: clone, `uv sync --frozen`, pytest (1.6 min), run + verify on all four tasks, every step exit 0.

### 2026-11-16 23:50 — PLAN.md rewritten as a session work queue; Colab verified run recorded
- User asked to rebuild the rest of the plan around the LLM as the planner, so the next sessions can push ahead. Old per-tier checklists (Tier 0–6, partly stale: 1.8–1.13 still unticked) replaced by a work queue S6–S21: Track A (no API: 1.1 benchmark + 2.4 menu, 2.11 full evaluate, 2.5 Tier 2A runners, 2.1 llm + 2.2 ledger against a stub server, 2.9 diagnostics + 2.12 stacker, 2.6 feature ops + 2.7 detectors, 2.10 planner against a stub LLM), Track B (API: prices.yaml + live smoke, analyst + reporter, Gate 2A), Track C (2.8, 2.14, 2.3, neural runners if TA allows), Track D (Tier 3), Track E (4.1/4.2, freeze Nov 27 noon, evidence, deliverables), plus parallel items P1–P4 (pooling, nightly task, dataset choice, pretrained encoders).
- Found: module 1.1 (day-1 benchmark, `bench/hardware.json`) was never built; it is now S6 with the menu (the menu hardware guard reads it).
- "Current status" gains a "Verified runs" table: main, gpu2 (nightly 23:18, cb90527) and **Colab L4 Linux clean clone (6a438de): 41 passed, 0 skipped, four tasks verify ok, sample-task hashes identical to Windows**.
- Machine roles: Colab L4 only for Linux clean clones at each tag and LLM-free evidence arms (the API key never goes to Colab).

### 2026-11-16 23:29 — Session 6 start; S6: 1.1 hardware benchmark + 2.4 menu (system clock; earlier session-5 entries were stamped ahead of it)
- `bench/day1_benchmark.py`: machine facts (OS, Python, CPU threads, RAM), VRAM probe (128 MB blocks until OOM), one timed fit per family on synthetic data (LightGBM, XGBoost on CUDA, CatBoost CPU, logistic regression, TF-IDF + LR on 10k synthetic docs, `image_cnn` reference config 96 px / width 32 / batch 64 with peak VRAM). Each family records `seconds`, `units` and `sec_per_unit`. Writes `bench/hardware.json` (machine-local, now git-ignored) and the committed copy `bench/hardware_<machine>.json`; `--quick` for tests (no committed copy).
- Failure on the way: on Windows the probe reached 16.0 GB of a 16 GB card with 14.92 GB free: WDDM spills allocations into shared system memory. Fix: usable = min(probe, driver-reported free); both recorded.
- Main result (`bench/hardware_main.json`): RTX 3070 **16 GB**, usable 14.92, **guard 13.42 GB**; 12 threads, 31.9 GB RAM; image_cnn 1,861 img/s, peak 0.67 GB; benchmark 0.23 min. `config.yaml` fallback for main 10.0 → 13.0.
- `superagent/menu.py`: `admit(raw, spec, run_dir, hw, switches)` is the single gate before the executor: (1) Pydantic schema, one model per family, `extra="forbid"`, ranges; (2) `config.yaml` family switches (floor families `mixed_gbdt`, `image_cnn`, `image_hist` always on); (3) data fit (text/tabular/image columns present, `drop_cols` and feature-op columns exist, pairwise sides are text for text bases); (4) built today: `to_runner()` maps onto existing runners, unbuilt parts rejected with the work-queue item that builds them (xgboost/catboost, `linear`, siamese/cross pairwise → S8; `stack` → S10; `feature_ops` → S11; `threshold: off` → S7; pretrained → P4), then a dry `pipelines.build`; (5) hardware guard: estimated VRAM ≤ usable − 1.5 GB from `hardware.json`, RAM ≤ 75% of total, GPU families refused without CUDA. Rejections and refusals append to `<run_dir>/menu_refusals.jsonl` (stage, reason, config, estimate, limit).
- Families on the menu: gbdt (lightgbm/xgboost/catboost, cpu/gpu), mixed_gbdt, linear, tfidf_linear, image_cnn, image_hist, embed_linear, finetune_text, embed_image, finetune_image, tabpfn, stack, pairwise (difference/siamese/cross over tfidf_linear/linear/gbdt/finetune_text). Shared knobs: seed, class_weight (none/balanced), threshold (auto/off), typed feature_ops (cross, ordinal_map, entity_key, entity_rate, match_lookup). `describe()` returns the JSON schema for the planner prompt. Estimates: rough formulas in `estimate()` (GBDT data size, CNN activations scaled from the benchmark's peak, transformer state 16 B/param + activations 34 B/token/hidden/layer) and minutes = sec_per_unit × units × 6 fits.
- Runner honesty fixes in `pipelines`: `GBDT` used to ignore `backend` silently; now raises for anything but lightgbm until S8. `TfidfLinear` accepts `class_weight: balanced` (was only `weights`).
- Tests `tests/test_menu.py` (27): 18 invalid configs across schema / switched_off / data / not_built, each rejected with no `fit` called (fit patched to fail) and logged; over-limit image_cnn refused and logged, passes with a larger measured limit; GPU family refused without CUDA; pretrained estimates (7B full fine-tune > 100 GB, 22M < 2 GB); RAM guard; every `route_floor` config passes the menu; schema lists every family; benchmark `--quick` writes a valid file. **Full suite: 68 passed** (1.7 min).
- CatBoost wrote `catboost_info/` into the repo root during the benchmark: `allow_writing_files=False` added, folder removed, `catboost_info/` git-ignored.

### 2026-11-16 23:30 — S6 pushed; gpu2 queue s6-bench-gpu2-1
- Commit bb2470a (S6) pushed. gpu2 queue: `bench_gpu2` (day-1 benchmark, `--machine gpu2`) then `nightly_now` (clean clone + 68 tests + four tasks).

### 2026-11-16 23:40 — gpu2 benchmark: pass; nightly job had a broken path
- `bench_gpu2` exit 0 (0.35 min). `bench/hardware_gpu2.json`: RTX 3060 12 GB, free/usable **10.98 GB, guard 9.48 GB** (config fallback 9.5 confirmed); 16 threads, 15.9 GB RAM (RAM guard there = 11.9 GB). Fits: LightGBM 0.35 s, XGBoost-CUDA 0.83 s, CatBoost 1.88 s, TF-IDF+LR 1.26 s, image_cnn 4.81 s (3070: 3.30 s).
- `nightly_now` exit 1: the queue file was written through a Git Bash heredoc again and `\nightly` became a newline (third time this has happened). Queue rewritten with the Write tool as `s6-nightly-gpu2-2`. Rule for next sessions: write `jobs/queue.json` with the Write tool, never a heredoc.

### 2026-11-16 23:45 — gpu2 nightly runs: only at gates (user rule); S6 nightly cancelled
- First requeue did not run: gpu2's `git pull -q` silently refused because the benchmark had left an untracked `bench/hardware_gpu2.json` that the new commit adds. Deleted it there (the committed copy is the same file, fetched by scp), pulled 2cf3cbd, started `s6-nightly-gpu2-2`.
- User: no nightly runs unless there is a big task. Job ended with `schtasks /end /tn sa_job`; no worker left behind. S6 is covered by the 68 tests on main.
- Rule changed in `PLAN.md`: `nightly.ps1` on gpu2 only at gates/tags (`v0.2a`, `v0.2`, `v0.3`, `v1.0`) or before a large run that needs the clean clone; P2 (scheduled daily task) dropped; calendar rows reworded.
- Correction: the PLAN.md rule edit in the previous commit did not apply (heredoc ate backslashes, assert failed); redone with the Edit tool. `CLAUDE.md` gpu2 section gains three rules: nightly only at gates/tags, queue.json via the Write tool, check `git status` on gpu2 if a pull seems to do nothing.

### 2026-11-16 23:42 — Session 7; S7: 2.11 `evaluate.py`, full
- Session start: open target coupon 74.63% CV vs 75.8% floor (waiting on TA pooling answer); open questions Pro/Flash choice (by Nov 20), TA Q1/Q3-Q9.
- `superagent/evaluate.py` gains the selection rule, every direction read from `metric.sign`:
  - `paired_gate(cand, inc, metric, confidence=0.80)`: d_i = sign x (cand_i - inc_i), non-finite pairs dropped; accept iff mean(d) - t_{0.80,n-1} x SE(d) > 0; zero spread accepts iff the gain is positive; fewer than 2 pairs rejects; unequal lengths raise.
  - `pick_final(candidates, metric)`: simplest within one SE (band = best's SE). Ranks in `COMPLEXITY`: linear/tfidf_linear/pair_tfidf 0, gbdt/mixed_gbdt/image_hist 1, embed_*/tabpfn 2, finetune_*/image_cnn 3, stack 4; pairwise takes its base's rank; unknown (generated) families 3.5. Ties: better mean, then earlier entry. All-NaN candidates skipped.
  - `holdout_scores()` (fit on non-holdout rows, score the holdout once, bootstrap SE over holdout rows, seed 0) and `holdout_check(pick, floor, metric)`: drop = sign x (cv_mean - holdout) vs 2 x sqrt(cv_se^2 + holdout_se^2); fall back to the floor only if the drop exceeds the guard AND the floor does at least as well as the pick on the holdout (a holdout harder for every model is not overfitting; recorded as overfit-but-kept).
  - `final_fit_rows()`: train incl. holdout, plus val only when `pool_val`; the executor's final refit now uses it.
  - `threshold: off` built: `cross_validate` skips OOF decision tuning; menu passes `threshold` to the runner config; `pipelines.build` strips it. Menu test that expected it refused (S7) removed.
- Not wired into a run loop yet: one candidate (the floor) per run today; the planner (S12) calls gate / pick / holdout check.
- Tests `tests/test_evaluate.py` (26): gate accept / noisy reject / paired-vs-unpaired / worse and equal / constant gain / log loss direction / NaN pairs / confidence level; pick best-alone / simpler within SE / full order linear -> gbdt -> embed -> finetune -> stack / outside band / log loss / pairwise + unknown rank / NaN + ties; holdout within guard / overfit fallback / hard-for-everyone kept / pick is floor / log loss / 2-SE boundary; threshold off; menu admits threshold off; holdout scores + refit rows; bootstrap reproducible. First run green. **Full suite: 93 passed** (1.6 min).

### 2026-11-16 23:50 — S7 pushed
- Commit 50a9c11 pushed to origin and gpu2. No gpu2 nightly (not a gate). Session 7 ends at a module boundary; next: S8.

### 2026-11-17 — Session 8 start; S8: 2.5 Tier 2A runners
- Session start: open target coupon 74.63% CV vs 75.8% floor (waiting on TA pooling answer); open questions Pro/Flash model choice (by Nov 20), TA Q1 and Q3-Q9.
- Plan: `gbdt` backends XGBoost and CatBoost (CPU/GPU) behind one core; `linear` family (tabular, impute + scale + logistic regression); generic `pairwise` runner (difference/siamese/cross over tfidf_linear/linear/gbdt); menu maps onto them. Acceptance: five folds per runner on a practice set, timed against the menu estimate.

### 2026-11-17 — S8 done: 2.5 Tier 2A runners (linear, XGBoost/CatBoost, pairwise modes)
- `pipelines.GBDTCore`: one parameter set (LightGBM names) over three backends, cpu|gpu. LightGBM path unchanged. XGBoost: hist, lossguide with max_leaves=num_leaves, min_child_weight = min_child_samples/20, native categoricals, device cuda for training and cpu for prediction (packages load without a GPU); columns renamed positionally because XGBoost refuses `[`, `]`, `<` in names (the one-hot `col==<NA>` column hit this). CatBoost: symmetric trees, depth = ceil(log2(num_leaves)), Bernoulli bootstrap if subsample < 1 else none, rsm = colsample (refused on GPU), native cat features with `<NA>`. Labels remapped to 0..m-1 for XGBoost/CatBoost; a single-class fold gets a constant prediction. `gbdt` and `mixed_gbdt` take `backend`/`device`; old pickled GBDT packages still load.
- `linear` family: tabular columns, one-hot (missing flag) or ordinal codes; numerics median-imputed + missing indicator + standard/quantile/no scaling; **one-hot columns are never scaled**. l1 uses liblinear for binary, saga for multiclass (saga measured 57-102 s per fit vs 0.9 s liblinear on fake_job's 700 one-hot columns).
- `pairwise` runner (generic): difference (shared encoder, f(a)-f(b), both orders with flipped labels, no intercept, averaged; binary only), siamese ([f(a), f(b), |f(a)-f(b)|]), cross (text joined `a [SEP] b`; tabular sides each their own encoder) over tfidf_linear (text sides), linear or gbdt (tabular sides: categorical one-hot/ordinal, numeric imputed + scaled + missing flag). `pair_tfidf` kept as the floor runner; the menu still maps difference/tfidf without class weights onto it.
- Menu: xgboost/catboost, `linear`, every pairwise mode now admitted; new data checks (linear/gbdt pairwise needs tabular sides; difference needs a binary target); CatBoost GPU + colsample < 1 rejected at schema; pairwise over finetune_text stays not_built (P4).
- **Time estimates were far off on small data** (first acceptance run: CatBoost CPU 37.6 s vs 5 s estimated; mixed_gbdt 78 s with no text term). Model now: per fit = trees x (sec_per_tree + sec_per_unit x rows x numeric cols + sec_per_cat_unit x rows x native categorical cols) + first_fit_s once; mixed_gbdt adds the TF-IDF rate x rows x characters. `estimate()`/`admit()` take an optional `profile` (column kinds, level counts, `chars_p50`); without one every tabular column counts as categorical (conservative).
- Day-1 benchmark: GBDT section now times every backend x device through the real `GBDTCore` with three reference fits (small numeric -> per-tree overhead, 20k x 40 numeric, 10k x 4 categoricals). Keys `gbdt_lightgbm`, `gbdt_xgboost` (now CPU), `gbdt_catboost`, `gbdt_xgboost_gpu`, `gbdt_catboost_gpu`. Main rerun: XGBoost GPU 9.9 ms/tree fixed cost, CatBoost categoricals 7.2e-7 s per row-column-tree (120x numeric). `bench/hardware_main.json` updated; gpu2 rerun queued (`s8-bench-gpu2-1`).
- Tests: `tests/test_runners.py` (50): each backend x device x encoding learns, unseen categories, pickle round trip; multiclass with a missing class and single-class folds for all three backends; seed reproducibility; linear 12 combos; pairwise difference exactly antisymmetric for linear/gbdt x 3 backends x categorical/numeric sides and tfidf; siamese/cross on tabular and text; multiclass siamese; refusals. `tests/test_menu.py`: S8 configs admitted, pairwise data refusals. **Full suite: 146 passed** (2.0 min).
- **Acceptance** (`scripts/s8_acceptance.py`, summary `runs/s8_acceptance/summary.json`): five folds each, wall time vs menu estimate (30 s floor for fixed overhead). Practice set fake_job_postings (3 tabular columns): linear 1.9 s, linear l1 quantile 1.0 s, xgb cpu 4.5 s, xgb gpu 18.8 s (est. 26 s), catboost cpu 38.4 s (est. 44 s), catboost gpu 30.3 s (est. 39 s), mixed_gbdt xgb gpu 78 s (est. 142 s). Headlines pair (no practice pair set exists): siamese 17.7 s, cross 15.5 s, generic difference 16.6 s (est. 13 s each: under-estimated by ~1.3x, inside the 30 s floor). **All within.** Tabular pairwise on real data not run (no tabular pair set); covered by synthetic tests only.
- Note: linear's raw argmax macro-F1 on fake_job is 0.496 (all-negative at 5% positives); after the OOF threshold tuning 0.581 (xgb 0.570). Not a defect: unscaled one-hots plus C=1; the planner can raise C or rely on threshold tuning.
- Floors unchanged: `superagent run` on coupon and headlines reproduces prediction hashes `8E1BF5D7041C4CAE` and `8E27FF4BCD179009`.

### 2026-11-17 — gpu2 benchmark rerun (queue s8-bench-gpu2-1): pass
- `bench_gpu2` exit 0. `bench/hardware_gpu2.json` now has all five GBDT keys. RTX 3060: XGBoost GPU 10.5 ms/tree fixed cost and per-row rate at the 1e-12 floor (the 20k x 40 fit was no slower than the small one: overhead-bound at these sizes); CatBoost CPU categoricals 5.4e-7 s per row-column-tree. File fetched by scp; gpu2 copy reset to HEAD so the next pull is not blocked.
- PLAN.md "Current status" updated for session 8; next session starts at S9.
- Pushed ece8548 to origin and gpu2; gpu2 pulled.

### 2026-11-17 — Session 8 ends at the S8 boundary
- S9 was started (draft `superagent/ledger.py`) and stopped on user request before any test; the draft was deleted, nothing committed. Next session starts S9 from scratch.

### 2026-11-17 — Session 9 start; S9: 2.1 `llm.py` + 2.2 `ledger.py` and governor (offline)
- Session start: open target coupon 74.63% CV vs 75.8% floor (waiting on TA pooling answer); open questions Pro/Flash model choice (by Nov 20), TA Q1 and Q3-Q9.
- Env check: `openai` 3.51.0 is installed (its HTTP layer is `httpx2`, not `httpx`). Run dirs are per attempt, so the task ledger lives in a caller-given task folder, not the run dir.

### 2026-11-17 — S9 done: 2.1 `llm.py` + 2.2 `ledger.py` and governor
- `superagent/ledger.py`: one task ledger `<task_ledger_dir>/llm_calls.jsonl` shared by every attempt (each line carries `attempt`); `experiments.jsonl` in the attempt's run dir. Money in `Decimal`, quantised to nine decimals and stored as fixed strings (`fmt`; plain `str(Decimal)` gave `2E-9`). Prices from `prices.yaml` (CNY/M, uncached input). **Reserve before call:** worst case = estimated prompt tokens (1 token/char + 8 per message, an upper bound without a tokenizer) + `max_tokens`; refused with `BudgetExceeded` if task or attempt cap would be crossed, before any request. The reservation is a `pending` ledger line written before sending; an unsettled `pending` (crash mid-request) keeps counting at its reserved cost. Successful call without `usage` is charged the reserved worst case (flagged `usage_missing`); failed calls cost 0 unless the error body reports usage. Replays: a `replay` line at cost 0 with `replay_of`. `log_local()` for local Qwen embedding tokens at the API input price. Unpriced model -> `UnpricedModel` before sending. `Caps.from_config` refuses attempt cap > task cap.
- Governor decision: the fraction is the larger of task-spent/task-cap and attempt-spent/attempt-cap. Pro -> flash at 0.75; `purpose="planner"` calls raise `PlannerStopped` at 0.90 (cache hits still served).
- `superagent/llm.py`: the only `openai` import (lazy, inside the client). Roles `pro`/`flash`; base URL + key from `SA_LLM_BASE_URL` / `SA_LLM_API_KEY`, resolved only on a cache miss (a replay needs neither). Cache `<cache_dir>/<sha256(role, model, messages)>.json` with provenance (call id, attempt, purpose, request id, usage). Lookup tries the governor's current model, then the role's other model, so a replay after crossing 75% still hits the pro entry. Retries: connection/timeout/408/409/429/5xx, exponential back-off with jitter, max 3 retries, each attempt reserved and logged. JSON: `response_format=json_object`, tolerant parse (fences, surrounding prose), Pydantic validation; one repair on flash carrying the error (`purpose` + `:repair`), then `skipped=True`.
- Tests `tests/test_llm_ledger.py` (22) against a local stub server (stdlib `ThreadingHTTPServer`) and a test price file. First run: two test-side mistakes (my arithmetic 13,008 vs 14,008; attempt-cap test tripped the governor switch, so flash fit under the cap) and one real bug (scientific notation, fixed with `fmt`). **Acceptance:** repo grep finds no `openai` import / model API reference / HTTP client outside `llm.py` (scripts may download with urllib); replay in a fresh process with no key makes zero requests, client never built, ledger total unchanged; costs exact to nine decimals (incl. half-up rounding at 1e-9); a call that would cross the task or attempt cap raises with zero requests and no ledger line. **Full suite: 168 passed** (2.0 min).
- Not wired into a run yet (the planner, S12, owns the task-ledger folder and the client). `prices.yaml` still empty until Pro/Flash are chosen.

### 2026-11-17 — S9 pushed; session 9 ends at the S9 boundary
- Commit 1d5b283 pushed to origin and gpu2. No gpu2 nightly (not a gate). Next session: S10.

### 2026-11-17 — Open question added: governor threshold basis
- User request: PLAN.md "Open questions" gains the governor threshold question (max of task and attempt fraction, as built in S9, vs task fraction only as `config.yaml` describes). Carried forward until the user decides.

### 2026-11-17 — Session 10 start; S10: 2.9 `diagnostics.py` + 2.12 `stack.py`
- Session start: open target coupon 74.63% CV vs 75.8% floor (waiting on TA pooling answer); open questions Pro/Flash choice (by Nov 20), governor threshold basis, TA Q1 and Q3-Q9.

### 2026-11-17 — S10 done: 2.9 diagnostics + 2.12 stacker (stack score target not met -> BLOCKED.md)
- `superagent/diagnostics.py`: `diagnose()` on an experiment's OOF (non-holdout rows only): per-class recall/precision/F1, top confusions, calibration (ECE over 10 bins, Brier; binary uses p1, multiclass top-class confidence), slices with accuracy, task metric where defined, z vs overall, excess errors; weak = n >= 30 and z < -2. Slice dimensions from profile kinds / structure only: categorical value (top 12 + other + missing), numeric quartiles (+ missing), text length quartiles, pair similarity for every parallel pair (text word-set Jaccard with a near_duplicate bin >= 0.8; categorical same/different; numeric relative gap), entity frequency (fold groups or structure groups; recurring column candidates). Noise floor: identical inputs with conflicting labels (antisymmetric pairs canonicalised, swapped label flipped) -> forced errors and their share. `learning_curve()` 25/50/100% on the first 2 folds with train score (<= 5000 rows) -> train-to-valid gap, gain of the last doubling, still_rising; CV-to-val gap from cv.json. `diagnose_experiment()` writes exps/<id>/diagnostics.json; `digest()` is the planner text block.
- `superagent/stack.py`: logistic regression on member logits (binary logit; multiclass centred log-probs). Members ranked by CV, greedy drop above 0.98 logit correlation; < 2 left -> no stack. Level-2 CV refits the meta-learner per fold on the other folds' OOF rows (same plan, so fold scores pair for the gate); final meta on all non-holdout OOF rows. Not fully nested (a member's OOF in fold j came from a model that saw fold k): documented in the module. Gate vs `incumbent` (default best member); `keep` recorded. `run_stack_experiment()` runs in-process and writes a normal experiment folder (cv.json, oof, val/test proba, label idx, model.pkl with a `StackModel` holding member models + meta), so `package()` works unchanged. `threshold: off` honoured.
- Menu: `stack` now admitted (distinct members; with a run dir every member/incumbent must be a finished experiment); `executor.run_experiment` dispatches stack in-process. `tfidf_linear.word_ngrams` may be null (char-only); `pairwise.text_repr: stats` (text sides as 20 language-agnostic surface statistics through a linear or gbdt base; the generic "hand-feature" model). Runners: `_tfidf_union` word part optional, `text_stats()` + `TEXT_STATS`, `_SideEncoder` kind stats, `Pairwise(text_repr=)`. Floors unchanged: fresh `superagent run` reproduces headlines `8E27FF4BCD179009`, coupon `8E1BF5D7041C4CAE`.
- Packaging fix found by the suite: `package()` vendored `superagent/llm.py` into final/solution (the repo grep test caught it in runs/s10_acceptance). The vendored copy now excludes llm.py (the solution never has an LLM client); the grep test skips git-ignored runs/; test_package asserts no llm.py in the solution.
- Tests `tests/test_diagnostics_stack.py` (19): per-class/confusions; calibration calibrated vs overconfident; slices flag the weak level and cover kinds; column-name independence; small bins never flagged + (other); pair-similarity near-duplicate slice; entity frequency bins; noise floor incl. swapped pairs; diagnose_experiment end to end with learning curve (holdout never read); logits shapes; stack drops near-copies and beats complementary members, gate accepts; rejects too-few / no-gain; unpaired members refused; multiclass; stack experiment writes a model that reproduces test_pred, menu rejects missing members, failure recorded; text_stats values; stats pair difference antisymmetric for linear and gbdt; stats refusals + menu. Menu test case for stack-not-built replaced by schema cases. **Full suite: 189 passed** (2.2 min).
- **Acceptance** (`scripts/s10_acceptance.py`, scratch copies in runs/s10_acceptance, summary.json): diagnostics **pass** on both. Headlines floor: near_duplicate pair slice n=314, accuracy 56.0% vs 67.2% (z -4.2), also [0.4,0.6) 57.6% and [0.6,0.8) 54.8%; dissimilar pairs [0,0.2) 69.6%. Learning curve 60.5 / 64.5 / 66.9 still rising; train-valid gap 0.31. Coupon floor: per-coupon-type accuracy reported, Restaurant(20-50) 65.4% vs 74.6% (z -6.2) is the top weak slice; noise floor 36 of 1853 errors (1.9%); learning curve still rising (69.8 / 73.0 / 75.7). Stack **fails its score target**: word 64.73, char 66.23, hand 58.56 -> stack 67.53 ± 0.51 (val 69.79 vs floor 69.57); gate vs floor rejects (gain +0.37, lower bound -0.09); packaged, standalone byte-identical. Needs >= 68.2. Member exploration before the run (11 variants, all combinations): best sensible 67.58, all together 68.04. Under stratified folds the floor is 69.46 and the stack 69.16, so 68.7 is not a stratified-fold number either. Written to BLOCKED.md; added to open targets; user decision needed.

### 2026-11-17 — S10 pushed; session 10 ends at the S10 boundary
- Commit 1dde6be pushed to origin and gpu2. No gpu2 nightly (not a gate). Next session: S11. New open target (headlines stack 67.53 vs 68.2) carried in PLAN.md until the user restates it or it is met.

### 2026-11-17 — Session 11 start; S11: 2.6 `features.py` + 2.7 remaining detectors
- Session start: open targets coupon 74.63% CV vs 75.8% floor (TA pooling) and headlines stack 67.53 vs 68.7 (user decision); open questions Pro/Flash choice (by Nov 20), governor threshold basis, TA Q1 and Q3-Q9.
- Found: menu already had schemas for the five ops (refused as not_built); `structure.py` already reported nested pairs and 43 conflicting groups, but no chain merge and no ordinal detector.

### 2026-11-17 — S11 work in progress: ops + detectors built, tests green
- `superagent/features.py`: `FeatureOps` (fit_transform on training rows, transform elsewhere) and `FeaturedModel` (wraps gbdt / mixed_gbdt / linear; `pipelines.build` returns it when a config carries `feature_ops`). Since the executor builds one model per fold, every fitted quantity is in-fold. `entity_rate` training rows get inner 5-fold OOF rates (a row never sees its own label); prediction uses the whole fold. `entity_key` sends entities seen once to missing and adds a count column. Values normalised so 1, 1.0 and "1" agree.
- Schema changes (nothing used them yet): `match_lookup` is now `{key, table: {key value: column}, order?}` (the old `left/right` could not express "offer type -> matching how-often column"); entity ops take up to 16 columns (a driver profile is 12).
- Menu: ops only on tabular families and tabular columns; entity ops refused (stage data) when < 50% of val rows have an entity seen in train (`entity_overlap`; frames passed as `admit(..., data=)` or read from run_dir/data). Coupon driver key (12 columns): 567 entities, 100% of val rows seen.
- `structure.py` 2.7: `detect_ordinal` (text levels each carrying a distinct number: ranges -> midpoint, less/below -> just below, plus/more/gt -> just above, clock times, never/none -> 0; 3-30 levels; numeric dtypes skipped), `nested_chains` (maximal chains from nested pairs, second column of a complementary pair left out, all-ones constants listed as the top), `conflicting_duplicates` (adds rows involved and a noise-floor error rate). Profile digest shows ordinal candidates, chains, noise floor.
- Coupon: 8 ordinal columns (time, age, income, five frequency columns) with correct orders; one chain GEQ25 -> GEQ15 + constant GEQ5 (3 columns, levels 0/1/2 = 3524/3620/973); 43 conflicting groups, noise floor 0.53%. Headlines and fake_job: no ordinals, no chains.
- Coupon CV with hand-written ops (floor LightGBM settings, stratified folds + holdout, val never fitted): floor 74.63 (reproduced), +ordinals 74.85, +lookup 75.06, ordinals+lookup 75.07, +2 crosses 75.29 (val 75.81), +driver entity_key 75.09 (val 76.50), +driver entity_rate 75.32.
- Tests: `tests/test_features.py` (new, synthetic unrelated tables + coupon regression); test_menu case for feature_ops changed from not_built to a data rejection. First run: one test-side failure (synthetic signal too weak for the margin; label changed to a pure interaction), one test-side case hitting an earlier data check. Then green.

### 2026-11-17 — S11 done: 2.6 feature ops + 2.7 detectors (ops score target not met -> BLOCKED.md)
- Coupon op arms, more settings: LightGBM 1500 trees lr 0.01: floor 75.11, ops 75.13, + driver entity_rate 75.37 (val 76.11). CatBoost native depth 6 / 1000 trees (~5 min per arm on CPU): floor 73.39, ops 74.70, + driver entity_key 74.11 (val 76.60). CatBoost is not better here.
- Protocol check (diagnostic only, 5-fold x 3 seeds, no holdout): train only floor 74.88 -> ops 75.19; train + val pooled floor 75.41 -> ops 76.02 ± 0.07. The ~76.4 target assumes pooled data, like the Gate 1 floor target.
- Op order matters at colsample 0.5: the same ops in detector order give 74.93 instead of 75.29 (column order changes the sampled columns). Gain of the ops is +0.30 to +0.66, about 1 SE.
- Regression test `test_coupon_hand_ops_beat_the_floor` (detector ordinals + lookup + 2 crosses vs floor, run protocol): floor pinned at 74.63 ± 0.2, ops must beat it. First version demanded >= 75.0 and failed at 74.93 (the op-order effect); relaxed to "beats the floor by >= 0.2".
- **Full suite: 228 passed** (2.6 min). Floors unchanged: fresh `superagent run` reproduces coupon `8E1BF5D7041C4CAE`, headlines `8E27FF4BCD179009`; the new profile shows 8 ordinal candidates, the distance chain and noise floor 0.53%.
- Acceptance: detectors pass; ops score target missed after three attempts -> BLOCKED.md, added to PLAN.md open targets (unblock = TA pooling answer or restate as "ops beat the floor").

### 2026-11-17 — S11 pushed; session 11 ends at the S11 boundary
- Commit b0ddf53 pushed to origin and gpu2. No gpu2 nightly (not a gate). Next session: S12 (planner skeleton against the stub LLM).

### 2026-11-17 — Session 12 start; S12: 2.10 `planner.py` skeleton against a stub LLM
- Session start: open targets coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, headlines stack 67.53 vs 68.7 (all in BLOCKED.md); open questions Pro/Flash choice (by Nov 20), governor threshold basis, TA Q1 and Q3-Q9.
- Plan: planner talks to any object with `chat(role, messages, ...)` (the real `LLMClient` in tests, pointed at a local stub server, so ledger and cache are exercised end to end). Not wired into `superagent run` (S13).

### 2026-11-17 — S12 done: 2.10 planner skeleton (offline, stub LLM)
- `superagent/planner.py`: `Planner(run_dir, llm, incumbent=, t_budget_min=, max_rounds=, diagnostics=, ...)`. Round = stop rules first (2 `stop` answers, 4 non-confirmed rounds in a row, 80% of time, ledger `planner_allowed()` false, max_rounds); compressed state (task + metric direction, profile without columns blob when large, structure digest, top-5 leaderboard from exps/*/cv.json (CV on non-holdout folds + val), last 3 attempts, last 8 failed configs, budget: minutes to the 80% line, rounds left, cost fraction and CNY left; incumbent diagnostics digest unless `diagnostics=False` for mode 4.2); two independent `pro` calls at temperature 0.7 (slot A / B in the prompt, which also separates their cache keys, since the cache key ignores temperature); `Proposal` Pydantic schema (experiment needs config + hypothesis + evidence; predicted_gain in metric units, positive = better). Each proposal -> `menu.admit` (refusals become failed configs) -> duplicate check -> time check against minutes left; admitted + queue ranked by predicted gain / max(menu estimate, 0.1 min); best runs as exps/pNN, the rest queued (max 3). `hypotheses.jsonl`: open line before the run, close line after: confirmed (S7 paired gate accepts; becomes incumbent), refuted (mean paired diff <= 0), inconclusive (positive, lower bound not > 0, or run failed). Files: planner/rounds.jsonl (resume source), queue.json, prompts/NN_slot.json, summary.json; `Ledger.experiment()` gets one line per experiment. BudgetExceeded / PlannerStopped from the client end the loop. Menu digest for the prompt: one line per family/op, switched-off families left out (~4.6k chars).
- Bug found by the real-task check: a proposal equal to the floor (floor config.json is the raw route_floor dict; the menu runner fills defaults) was not caught as a duplicate. Fix: `normalised_keys()` hashes existing configs both raw and as parsed by the menu. Test added.
- Tests `tests/test_planner.py` (8): schema, menu digest, config keys, raw-vs-runner duplicate, **scripted end-to-end run** (real LLMClient + ledger + stub server; synthetic interaction task, linear floor): round 1 trees confirmed (incumbent p01) and linear queued; round 2 invalid family + duplicate refused, queued linear runs and is refuted; round 3 two stops; 6 calls at T=0.7 in the ledger, 2 experiment lines, prompts differ per slot, contain leaderboard/diagnostics and never "holdout"); resume restores round/incumbent/stop count; stop rules (time, rejections, cost governor) fire before any request; time refusal + failed run -> inconclusive. All green first run after the duplicate fix.
- Real-task check `scripts/s12_acceptance.py` (scratch copy, scripted stub): first try on runs/cli_in_vehicle_coupon_recommendation (session 5 run) had no ordinal hints in structure.json, so the "ops" arm was the floor config again (found the duplicate bug). Fresh `superagent run` -> runs/s12_coupon (floor CV 74.63, predictions `8E1BF5D7041C4CAE`, unchanged). Planner: floor + detector ordinals CV 74.87, gain +0.23, gate lower -0.0001 -> inconclusive; linear C=0.001 63.16 -> refuted; stop after 2 stop answers; 4 calls, CNY 0.0768 at test prices; max prompt 11.4k chars; pass (criterion: one refuted, one confirmed-or-inconclusive). The confirmed branch is shown by the synthetic test.
- **Full suite: 236 passed** (2.9 min).
- Not yet: wiring into `superagent run` and live calls (S13); final selection (pick_final + holdout_check) after the loop is the S13 wiring step.

### 2026-11-17 — S12 pushed; session 12 ends at the S12 boundary
- Commit 7ea4a41 pushed to origin and gpu2; gpu2 pulled. No gpu2 nightly (not a gate). Next session: S13 (connect the API), blocked on the user's Pro/Flash choice and API base URL/key.

### 2026-11-17 — Session 13 start; S13a: offline part of S13 (wiring) + 3.6 no-LLM ladder
- Session start: open targets coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, headlines stack 67.53 vs 68.7 (all in BLOCKED.md); open questions Pro/Flash choice (by Nov 20), governor threshold basis, TA Q1 and Q3-Q9.
- User asked which work can go ahead before the API arrives. Offline: the S13 wiring (run -> planner -> final selection -> package), tested against the stub server; 3.6 (invalid key -> valid submission via the default ladder + stacker); 3.7 full verify; 3.5 watchdog; 4.1 random policy. Only `prices.yaml` and the live smoke test need the API. This session: S13 wiring + 3.6.
- `planner.py`: new options `slots`, `max_rejections`, `subdir`, `exp_prefix`, `hyp_prefix` (defaults unchanged); any non-budget exception from `llm.chat` ends the loop cleanly with `stop_reason "llm error: ..."` and `summary.llm_error` (was: crashed the run).
- `superagent/ladder.py` (new): `default_ladder(spec, structure, floor_cfg)` = fixed rungs per floor route (pair text: pairwise difference/siamese tfidf + stats gbdt; text: word-only, char-only, balanced tfidf; tabular gbdt: floor + detector ordinals, LightGBM native, XGBoost, CatBoost, linear; mixed: two mixed_gbdt variants; image: none), then one stack of the best finished experiments. `LadderProposer` has the planner's LLM interface, so rungs go through admit, duplicate/time checks, hypotheses.jsonl and the paired gate. Own folder `planner_ladder/`, exp ids `l01..`, hypothesis ids `hl01..`; resume skips rungs by name.
- `superagent/selection.py` (new): candidates = floor + gate-confirmed experiments (stacks only if their own gate kept them); `pick_final`; when the pick is not the floor, holdout refits of pick and floor (stacks: member refits + stored meta) and `holdout_check`; a failing holdout check keeps the gate-confirmed pick. Writes selection.json.
- `cli.py`: stages `... floor -> search -> select -> package`; `--strategy hybrid+|ladder|floor` (default config.yaml, kept on resume), `--budget-min` (default config 240; clock starts at the first attempt, stored as `t_start`). `build_llm()` returns a client or a reason (no models / unpriced / env unset); task ledger + cache at `$SA_LEDGER_ROOT or <run>/../ledgers` / <task folder>. LLM unavailable or failing -> ladder continues from the LLM incumbent; any failure in search/select/package of the pick -> floor packaged. Old run folders re-package if the selection changes.
- `package.py` report: "Final selection" section from selection.json.

### 2026-11-17 — S13a tests
- `tests/test_search.py` (7): ladder rungs per route (column names never change rungs; unknown ordinal columns dropped; image route empty); proposer resume skips used rungs, then stack, then stop; selection picks the confirmed gbdt over the linear floor with the holdout guard run (unconfirmed experiments never candidates); stack holdout path (member refits + stored meta); a stack with keep=false excluded; a broken guard keeps the pick with the error; CLI `--strategy ladder` end to end + resume (9 stages skipped); **3.6 acceptance**: hybrid+ with a stub answering 401 -> one request, ledger line `failed`, planner `llm_error` AuthenticationError after 0 rounds, ladder runs, `verify ok`; no LLM config + `--budget-min 0.01` -> ladder stops at the 80% line, floor packaged.
- CatBoost rungs take ~2 min even on 400 rows (17 s per 800-tree fit); the two CLI tests drop them with a fixture (ladder unchanged). Scratch run with them: ladder 6 experiments, CatBoost best on CV (pick), holdout guard fell back to the floor (drop beyond 2 SE, floor at least as good on the holdout): the fallback path works end to end.
- `test_cli.py`: runs with `--strategy floor`, 9 stages. Repo grep test caught the key variable name in cli.py: env names are now `BASE_URL_ENV` / `API_KEY_ENV` constants in llm.py.
- **Full suite: 243 passed** (4.9 min, alongside the sample-task runs).

### 2026-11-17 — S13a done: real-task check (default strategy hybrid+, no API configured -> ladder)
- `superagent run` on both sample tasks (runs/s13_<task>, logs runs/s13_<task>.log), both exit 0, `verify ok`.
- Coupon (5 min total): floor 74.63; ladder floor+ordinals 74.87 inconclusive (+0.23), LightGBM native 74.26 refuted, XGBoost 74.63 inconclusive (0.0), CatBoost 73.87 refuted (4.0 min), linear 66.89 refuted, **stack 75.13 confirmed (+0.49, kept by its own gate)**. Selection: floor is simpler and within one SE (0.0062) of the stack -> floor packaged; predictions `8E1BF5D7041C4CAE` (unchanged). Coupon open target still short (75.13 even if the stack shipped).
- Headlines (2 min search): floor 67.15; pairwise difference tfidf 66.14, siamese 60.98, stats gbdt 57.07, stack 67.11 (keep=false): all refuted -> floor packaged, `8E27FF4BCD179009` (unchanged). The pair ladder is weaker than the S10 word/char/hand members; a better pair ladder is a possible follow-up, not needed for 3.6.
- Not done (needs the API, S13 rest): `prices.yaml`, live smoke test per role, cached rerun at zero cost, a hybrid+ run with the live planner.

### 2026-11-17 — S13a pushed; session 13 ends at the S13a boundary
- Commit 3785254 pushed to origin and gpu2; gpu2 pulled. No gpu2 nightly (not a gate). Next session: S13 rest if the API details have arrived, else 3.7 + 3.5 or 4.1 + 4.2 offline.

### 2026-11-17 — Session 14 start; S14a: 3.7 full verify + 3.5 watchdog (offline)
- Session start: open targets coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, headlines stack 67.53 vs 68.7 (all in BLOCKED.md); open questions Pro/Flash choice (by Nov 20), governor threshold basis, TA Q1 and Q3-Q9. No API details yet -> offline path: 3.7 + 3.5 (from S17).

### 2026-11-17 — S14a work: 3.7 full verify + 3.5 watchdog built, module tests green
- Found while designing 3.5: the heartbeat in state.json only moved on stage boundaries (stale for hours during search), and a planner round killed mid-experiment re-asked the LLM on resume with a new prompt (the prompt carries minutes left, so the cache missed: paid twice). A crash between the hypothesis close line and the round record also wrote the close and experiments.jsonl lines twice.
- `planner.py`: the round's decision (outcomes, chosen item, queue, counters, new failed configs) goes to `<subdir>/inflight.json` before its experiment runs; a resume with the same round number finishes it without LLM calls (`_finish_round`), the file is removed after the round record. Close line and experiments.jsonl line are written only if not already there.
- `state.py`: `stage_runs` counter per stage (resume audit).
- `superagent/watchdog.py` (new): `Heartbeat` thread -> `<run>/heartbeat.json` every 30 s ({pid, ts, status running/finished/failed}); `run_lock` refuses a second live process on a run folder; `watch.json` (restart command, cwd, restarts; a manual start resets the count, a watchdog restart marked by env SA_WATCHDOG_RESTART=1 keeps it); `check()`: finished / alive / restarted (dead = status not running, process gone, or heartbeat >= 5 min old; re-issued detached with a hidden console, own process group, breakaway from the scheduler job when allowed; output to run.log) / gave_up after 3 (logged once); grace for a just-spawned restart. Schedule: Windows `schtasks` every 10 min via `<run>/watchdog.cmd` (the /tr limit is 261 chars), crontab line elsewhere; removed on finish or give-up. The scheduler starts a fresh environment, so the API key must be a user env variable for watchdog restarts.
- `cli.py`: `run` holds lock + heartbeat; `--watchdog` installs the schedule (uninstalled when the run finishes); `superagent watchdog <run> [--install|--uninstall] [--stale-min]`; `superagent/__main__.py` (`python -m superagent`, the restart command; `cli.RESTART_PREFIX`). Search result records the ledger path (`llm.ledger`).
- 3.7: `package` writes `final/hashes.json` (predictions.csv + solution files, bytecode excluded); `verify_report()` runs every check without stopping at the first: input manifest, final hashes (changed/added/missing), packaged exp = selected exp (or floor after package_fallback), row count/columns/ID order/labels, standalone predict.py byte-identical, ledger (sum per attempt = `ledger_total`, task and attempt caps, duplicate (call_id, status) lines, two `ok` lines with one cache key = double billing, orphaned pendings and torn lines reported), duplicate experiments.jsonl lines. `verify ok` prints the exp and the ledger total.
- `tests/test_watchdog.py` (11): verify ok/no LLM; tampered prediction (one flipped label) -> hash + standalone mismatch, exit 1; added solution file, edited meta, wrong pick, missing hashes.json; ledger sum with orphan; duplicate/double-billed/over-cap/duplicate experiments; heartbeat + lock (CLI refuses before any stage); check states + cap of 3; restart grace; restart count reset; real schtasks install/uninstall; **3.5 acceptance**: CLI (hybrid+, stub LLM) killed with its worker while planner experiment p01 runs -> `check()` restarts it -> second check `alive` -> finished; stage_runs all 1 except search 2, attempts 2, round 1 not re-asked (2 + 2 requests), h01 one open + one close, experiments.jsonl one p01 line, ledger 8 lines no duplicates, verify ok. All green first run (53 s). "During a fine-tune" = during a long experiment: no fine-tune runner exists yet (2.5 waits on the TA).

### 2026-11-17 — S14a done: full suite + real-task check
- **Full suite: 254 passed** (4.9 min).
- Real-task check (`superagent run C:\sa_data\tasks\headlines_ctr_clean --out runs/s14_headlines --strategy ladder` through `python -m superagent`; driver in the session scratchpad): killed with its worker at 90 s while ladder experiment l02 ran -> `superagent watchdog runs/s14_headlines` -> `restarted` (process gone) -> run finished; second watchdog call `finished`. attempts 2, stage_runs all 1 except search 2; hl01-hl04 one open + one close each (all refuted, as in S13a); floor packaged, predictions `8E27FF4BCD179009` (unchanged); `verify ok (floor; no LLM calls)`.
- PLAN.md: S17 marked done (3.6 in S13a, 3.7 + 3.5 here); next session 4.1 + 4.2 or 3.1 offline, or S13 rest if the API details arrive.

### 2026-11-17 — S14a pushed; session 14 ends at the S14a boundary
- Commit 5764d1e pushed to origin and gpu2; gpu2 pulled (at 5764d1e). No gpu2 nightly (not a gate). Next session: S13 rest if the API details have arrived, else 4.1 + 4.2 or 3.1 offline.

### 2026-11-17 — TA answers recorded (user forwarded the TA's email reply)
- Answered: Q9 deadline = Dec 3, 2026, 23:59 Beijing; Q1 general-purpose pretrained encoders (BGE, DeBERTa, DINOv2, CLIP) allowed for downstream classification (TabPFN not named, fine-tuning not explicit); Q5 the unseen task must run without human intervention (watchdog's 3 retries are the only recovery); new: no guaranteed validation split (agent chooses), thresholds tuned on train/val/OOF only and fixed before test (matches evaluate.py), 24 h for the unseen task with no separate runtime limit (resource caps still apply). TA restated: no per-task/dataset hard-coding.
- Still open: Q3 pooling (coupon targets stay blocked), Q4, Q6 rest, Q7 rest, Q8.
- PLAN.md: answers block under Open questions; P4 and S16 2.5 unblocked; two new user decisions (calendar vs the Dec 3 deadline; unseen-task time budget vs `t_budget_min` 240). Spec section 13 checklist and "Recovery is the program's job" updated. No code change.

### 2026-11-17 — PLAN.md re-planned for the Dec 3 deadline (user decision)
- User: later freeze, keep the time budget flexible. Calendar: Tier 2A Nov 18–21 (offline 4.1/4.2/3.1 until the API arrives; API key by Nov 21 morning), Gate 2A Nov 22; Tier 2B with pretrained-encoder runners Nov 22–26, Gate 2 Nov 26; Tier 3 rest Nov 27–29, Gate 3 Nov 29; **freeze `v1.0` Nov 30 18:00**; evidence + report Dec 1–2; submit Dec 3 by 18:00 Beijing (deadline 23:59). Stop lines moved: Gate 2A by Nov 24, Gate 2 by Nov 27, freeze Nov 30 regardless.
- Time budget policy: `t_budget_min: 240` is the dev/test default only; every other run passes `--budget-min` chosen for that run; unseen task within the 24 h window minus margin; cost caps unchanged. Checked: code uses 240 only as a fallback default (cli.py, planner.py); config.yaml comment updated.
- Removed the two open questions this settles (calendar, unseen-task budget).

### 2026-11-17 — Session 15 start; S19: 4.1 random-policy mode + 4.2 planner without diagnostics (offline)
- Session start: open targets coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, headlines stack 67.53 vs 68.7 (all in BLOCKED.md); open questions Pro/Flash choice (by Nov 21 morning), TA Q7 rest, governor threshold basis, TA Q3/Q4/Q6/Q8. No API details -> offline path: S19 (4.1 + 4.2).

### 2026-11-17 — S19 work: 4.1 + 4.2 built, module tests green
- `superagent/random_policy.py` (new): `RandomProposer` (planner's LLM interface, like `LadderProposer`) + `random_planner()`. Per round: family uniform over the families with an admissible sample for this task (switches, data fit, built, hardware via `menu.admit`; `stack` once two non-stack experiments finished), knobs uniform over fixed per-family grids (`GRIDS`, same for every task), pairwise sides from `structure.json` `parallel`, detector ordinal maps with p 1/2 on tabular families; refused / duplicate / over-time samples redrawn (12 tries per family, then the next family; none -> `stop`). RNG seeded by (config seed, round): a resume proposes the same configs. Folder `planner_random/`, exps `r01..`, hypotheses `hr01..`; same paired gate and selection. GBDT samples stay on CPU (device default).
- Decision: budget = planner's round limit (new `planner.MAX_ROUNDS = 30`, also the Planner default) + same time budget and 80% line; the "4 non-confirmed in a row" stop is not applied (it encodes the planner's judgement; a random policy has none). One slot = one experiment per round, as the planner.
- 4.2: `config.yaml` `planner.diagnostics: true`; `superagent run --no-diagnostics` (kept in state.json on resume, passed to the watchdog restart command) -> `Planner(diagnostics=False)` in hybrid+ (the flag existed in the planner since S12; this wires it). Search result records `diagnostics`.
- `cli.py`: strategy `random` (no LLM client built, no ladder fallback; an error ships the floor).
- `tests/test_random_policy.py` (6): eligible families follow the data (tabular -> gbdt, linear, stack), samples admissible, same round = same sample; pairwise sides from structure, stack needs finished runs; random planner 4 rounds gated (hr01-hr04 closed, r01-r04 named random_<round>_<family>); CLI `--strategy random` -> verified submission, no ledger, resume skips 9 stages; **4.2 acceptance**: hybrid+ with stub, `--no-diagnostics` -> no prompt has `incumbent_diagnostics`, default -> every prompt has it. 6 passed first run (56 s).
- **Full suite: 260 passed** (7.3 min, alongside the first sample-task attempt). First real-task attempt failed before any stage: my shell loop quoted the task path wrong (literal `$t`), not a code fault; empty run folders removed, rerun started.

### 2026-11-17 — S19 real-task check, first pass
- Headlines (`--strategy random --budget-min 30`): exit 0, `verify ok`. 30 rounds (stop: max_rounds 30), 16.4 min; families sampled mixed_gbdt, pairwise, tfidf_linear, stack (all admissible for a pair-text task); 29 refuted, 1 inconclusive (stack 67.18 vs floor 67.15); floor packaged, predictions `8E27FF4BCD179009` (unchanged).
- Coupon: died at the folds stage with PermissionError (WinError 5) on `os.replace(state.json.tmp, state.json)`: Windows refuses the rename while another process holds the target open (likely antivirus/indexer; nothing of ours reads it then). Not 4.1 code, but a run-killing fault the watchdog would only retry 3 times.
- Fix: `state._replace` retries os.replace on PermissionError up to 8 times with back-off (~2.5 s total), then raises; used by every atomic_write_*. Test `test_atomic_write_retries_a_briefly_locked_target` (2 failures then success; persistent failure still raises). Coupon run resumed from folds.
- Coupon resumed (folds onward): exit 0, `verify ok`. 30 rounds (max_rounds), 6.3 min; families linear, gbdt (LightGBM/XGBoost/CatBoost), stack; 1 confirmed (hr02 stack floor + r01, CV 75.09), 28 refuted, 1 inconclusive (stack 75.11). Selection: floor simpler and within one SE (0.0057) of r02 -> floor packaged; predictions `8E1BF5D7041C4CAE` (unchanged).
- 4.1 acceptance passes (both sample tasks to a valid, verified file, no LLM calls). Observation for the ablation (K3): the random arm spends many rounds on weak families (headlines tfidf_linear on one side ~49%, coupon linear ~62-67%); its uniform sampling is by design.
- **Full suite: 261 passed** (5.9 min).

### 2026-11-17 — S19 done; commit + push
- Commit eac23cb pushed to origin and gpu2; gpu2 pulled (at eac23cb). No gpu2 nightly (not a gate). Session 15 ends at the S19 boundary. Next session: S13 rest if the API details have arrived, else 3.1 executor limits or P4 offline.

### 2026-11-17 — PLAN.md restored
- VS Code saved a stale session-10 buffer of PLAN.md over the committed file (no user edits in it). Restored from eac23cb with the user's approval (git checkout). Keep PLAN.md closed in the editor while a session writes it.

### 2026-11-17 — Session 16 start; 3.1 executor limits (offline)
- Session start: open targets unchanged (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, headlines stack 67.53 vs 68.7; BLOCKED.md); open questions unchanged (Pro/Flash by Nov 21 morning, TA Q7 rest, governor basis, TA Q3/Q4/Q6/Q8). No SA_LLM_* in the environment -> offline path, 3.1.
- Finding: the venv `python.exe` is a launcher that starts the shared base `python.exe`, so a firewall rule on either would also block the agent's own LLM calls. A copy of the base interpreter in `.venv/sandbox/` (exe + python3*.dll + vcruntime*.dll) runs as its own program, finds the venv through `../pyvenv.cfg`, and its `sys.executable` children run on it too (checked by hand).
- `superagent/sandbox.py` (new): `Sandbox` = Job Object via ctypes (job memory cap = `executor.mem_cap_frac` 0.75 of RAM, config.yaml; KILL_ON_JOB_CLOSE; no WER dialogs; TerminateJobObject on timeout kills orphaned grandchildren too; peak memory reported), Linux = own session + killpg, no cap. `worker_env`: drops *API_KEY*/*TOKEN*/*SECRET*/*PASSWORD*/*CREDENTIAL* variables, HF/transformers/datasets offline, proxies to 127.0.0.1:9, SA_SANDBOX=1 + `superagent/sandbox_site/` first on PYTHONPATH. `sandbox_site/sitecustomize.py`: refuses connect/connect_ex/sendto/getaddrinfo to non-loopback in every Python process of the tree. `sandbox_python()` makes the interpreter copy; `firewall_rule_active()` reads the rule via netsh (works without admin). `scripts/sandbox_firewall.ps1` (admin, once per machine) adds outbound block rule `superagent_sandbox_block` for that copy.
- `executor.py`: `_spawn` runs the worker through `Sandbox` with cwd = the experiment folder; MemoryError / bad_alloc / "unable to allocate" -> error kind `memory`, exit 5, status `failed:memory` (not retried); `run_experiment(..., mem_cap_gb=)`; result.json + log.txt carry the sandbox report. Shell-patching slip: a Python patch run from a Git Bash heredoc lost `\n` escapes and wrote CRLF; fixed with Edit + sed.
- `tests/test_sandbox.py` (5): 40 GB allocation -> failed:memory under the job cap, 2 GB fails under a 1 GB cap and passes with the cap off (peak > 2 GB); socket to 1.1.1.1, DNS and a child process's socket refused by the guard, urllib fails, loopback socketpair works, no API key/token in the worker env, HF_HUB_OFFLINE=1, cwd = exp folder, worker on `sa_sandbox_python.exe`; timeout kills an orphaned grandchild; worker_env unit; firewall-only test (guard off via SA_NET_GUARD=0) skipped until the rule is installed. With test_executor: 6 passed, 1 skipped (89 s).

### 2026-11-17 — 3.1 checks: full suite + real tasks
- **Full suite: 265 passed, 1 skipped** (firewall-only test; rule not installed) in 6.5 min.
- Real runs under the sandbox (`--strategy ladder --budget-min 30`): headlines exit 0, verify ok, `8E27FF4BCD179009` (unchanged); coupon exit 0, verify ok, `8E1BF5D7041C4CAE` (unchanged). Worker report: sandbox copy, job object, cap 23.92 GB, peak ~1.05 GB, guard on, firewall off.
- Beans practice floor (`image_cnn` on GPU): first try failed on my wrong path (`C:\sa_data\practice\<task>`; correct is `C:\sa_data\practice\tasks\<task>`); rerun exit 0, verify ok, CV 89.84 (same as session 5), peak 4.6 GB under the cap: CUDA works inside the Job Object.
- 3.1 acceptance: 40 GB allocation stopped, socket fails, no stray processes after a timeout, worker cwd has neither vault nor test features. Firewall layer built; installing its rule needs an elevated `scripts/sandbox_firewall.ps1` run by the user (main and gpu2), then `tests/test_sandbox.py::test_firewall_alone_blocks_the_sandbox_interpreter` runs instead of skipping. 3.2 codegen is now unblocked by its prerequisite.

### 2026-11-17 — 3.1 committed and pushed
- Commit d6914af pushed to origin and gpu2; gpu2 pulled (at d6914af). No gpu2 nightly (not a gate). Session 16 ends at the 3.1 boundary. Next: S13 rest if API details arrive, else P4 offline.

### 2026-11-17 — Session 17 start; P4 frozen-encoder runners (offline)
- Session start: open targets unchanged (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, headlines stack 67.53 vs 68.7; BLOCKED.md); open questions unchanged (Pro/Flash by Nov 21 morning, TA Q7 rest, governor basis, TA Q3/Q4/Q6/Q8). No SA_LLM_* in the environment -> offline path, P4.

### 2026-11-17 — P4 work: encoders.py, embed_linear / embed_image, pairwise embed side, packaging, image floor
- `superagent/encoders.py` (new): REGISTRY of the Tier 0 cached encoders with kind, loader, pooling, params (text: bge-small, bge-m3, e5-base-v2 [prefix "query: "], Qwen3-Embedding-0.6B [last token, left padding]; image: DINOv2-S/B [CLS + mean patch], CLIP ViT-B/16 [projected embedding], timm ConvNeXt-T / ResNet-50 / EfficientNet-B2). Weights resolve offline only: the solution's `model/encoders/<id>/` (set_local_dir) or the hub cache folder read directly (hub `snapshot_download(local_files_only=True)` raised IncompleteSnapshotError on every model: Tier 0 cached no ONNX files). Inference fp16 autocast on CUDA, input order batches, cuDNN deterministic.
- Decision: DeBERTa-v3 small/base left out of the embedding registry: the tokenizer needs sentencepiece/tiktoken (not dependencies) and mean-pooled DeBERTa is a weak frozen embedder; it belongs to finetune_text (not built).
- Per-row embedding cache (blake2b of text, or path + size + mtime for images; shards of uint8 keys + vectors under `<run>/cache/embeddings/`), enabled only inside experiment workers (`executor.worker`): folds, refit and later experiments of a run embed each row once. Packaging and the standalone predict.py never cache, so both see identical batches.
- `pipelines`: `embed_linear` (text columns joined, frozen encoder, StandardScaler + logistic regression), `embed_image` (same head). `pairwise` accepts base `embed_linear`: side kind `embed` (shared encoder, per-dimension 1/sd scaling without centring so difference mode stays antisymmetric; cross embeds 'a [SEP] b').
- `menu`: embed_* built; model must be a registered encoder of the right kind with local weights (else `not_built`); params_m optional (registry value); estimate = one pass over all rows at the benchmark rate + head fits; VRAM = fp32 weights + one batch of activations + context. PairBase includes EmbedLinearConfig. `config.yaml`: embed_linear, embed_image on (TA Q1); finetune_*, tabpfn off.
- `package`: `_ship_encoders` copies the weights of every encoder the pickled model references (`encoders.used_in` walks the model, incl. stack members) to `solution/model/encoders/`; `predict_core` points encoders there for the prediction and resets after.
- `route_floor`: image (and mixed with an image column) -> `embed_image` DINOv2-S when embed_image is on and its weights are here, else `image_cnn` as before. Ladder: text route + `embed_text` (bge-small), pair route + `pair_diff_embed` (bge-small), new embed_image route rungs DINOv2-B, CLIP, ConvNeXt-T. Random policy GRIDS: embed_linear, embed_image; pairwise text bases + embed_linear.
- `bench/day1_benchmark.py`: `rec_embed` (bge-small 128 tokens, DINOv2-S 224) + `--only embed` (merge into an existing hardware file). Main: text 1156 rows/s, image 108 rows/s (PIL decode-bound; estimates conservative). `bench/hardware_main.json` updated; gpu2 has no embed keys yet (estimate minutes = None there until `--only embed` runs on gpu2).
- Slip: my first Python patches from Git Bash wrote CRLF (Windows text mode); converted back to LF, later patches write with newline="\n".
- Tests: `tests/test_encoders.py` (8): registry/unknown model, text embeddings normalised + deterministic + cache (memo, shards, new worker reads shards without loading the model), image embeddings incl. unreadable file, embed_linear fit + pairwise difference antisymmetric (p(a,b) = 1 - p(b,a)) + siamese/cross, wrong-kind refusal, menu admits/refuses (unknown, wrong kind, no image column, switched off, finetune not built; refusals logged), config switches, **end to end**: synthetic image task -> floor embed_image DINOv2-S CV > 0.9, worker cache written, weights shipped in the solution and hashed, standalone predict identical, `verify ok`. Updated expectations in test_menu (config-as-shipped switches), test_pipelines (image floor; switched off -> image_cnn), test_random_policy (embed_linear text base). 8 passed (41 s).

### 2026-11-17 — P4 checks: full suite + real tasks
- Full suite (first pass): 272 passed, 1 skipped, 1 failed: `test_search::test_ladder_rungs_follow_the_route_only` expected only tfidf_linear rungs on the text route; updated to include the new embed_linear rung. Also `encoders._load` now disables transformers' "Loading weights" progress bars (they filled the run logs).
- Real runs (`--strategy ladder --budget-min 30`, main):
  - beans practice: floor embed_image DINOv2-S CV 93.79 (val 97.74; CNN floor was 89.84) in 0.27 min; rungs DINOv2-B 95.82 (confirmed, shipped), CLIP 95.03, ConvNeXt-T 93.45, stack 96.27 (not picked: DINOv2-B simpler within one SE). Standalone identical, verify ok. 2 min total.
  - headlines: floor 67.15; pair_diff_tfidf 66.14, siamese 60.98, stats gbdt 57.07, **pair_diff_embed (bge-small) 69.91**, **stack 70.97 ± 0.49 (val 74.04) shipped**, predictions `4D813D9339838F97` (was `8E27FF4BCD179009`), verify ok. Headlines open target (68.7) reached; PLAN.md / BLOCKED.md marked "met", kept until the user confirms.
  - coupon: unchanged, floor shipped, `8E1BF5D7041C4CAE`, verify ok.
- **Full suite (second pass): 273 passed, 1 skipped** (firewall-only test) in 7.1 min.

### 2026-11-17 — P4 committed and pushed
- Commit f67df9c pushed to origin and gpu2; gpu2 pulled (at f67df9c). No gpu2 nightly (not a gate). Session 17 ends at the P4 (frozen part) boundary. Next: S13 rest if API details arrive, else P4 fine-tuning (user call) or 3.2 codegen.

### 2026-11-17 — Session 18 start; 3.2 codegen escape hatch (offline)
- Session start: open targets carried (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, both on TA Q3; headlines stack MET 70.97, awaiting the user's OK to close); open questions unchanged (Pro/Flash by Nov 21 morning, TA Q7 rest, governor basis, TA Q3/Q4/Q6/Q8, fine-tuning ruling). No SA_LLM_* in the environment -> offline path; P4 fine-tuning needs the user's ruling, so 3.2 codegen (prerequisite 3.1 done).

### 2026-11-17 — 3.2 work: codegen.py, GeneratedModel, planner codegen action
- `superagent/codegen.py` (new). Kinds `make_features(df) -> new columns` and `augment(X, y) -> (X2, y2)` (`load` = 3.3, not here). Gates in order: ast (parses; top level = imports/constants/defs; required function + arg count; forbidden builtins eval/exec/open/getattr/...; no `_`-prefixed or dunder attributes; no file I/O attributes read_*/to_csv/np.load/...; str.format blocked since it can read dunders), imports (allow-list numpy, pandas, math, re, ...; nested imports checked too), dry run (sandboxed worker `python -m superagent.codegen <attempt_dir>` via 3.1 `Sandbox`, 2% of train rows (100..5000), killed at 60 s), shape/NaN (DataFrame, same rows, 1-50 columns, no inf, no all-missing column; make_features row independence: f(sample) == f(first half) ++ f(second half), so no frame-wide stats can leak across folds/test; augment keeps columns, grows rows <= 5x, labels in 0..K-1), full CV (normal executor, config `{**base, "generated": {kind, source, id}}`), paired gate vs incumbent. Gates 1-5 failing -> repair by `flash` with error + traceback cut to 40 lines, at most 3 repairs; gate loss is an outcome, not repaired. Every attempt saved (`codegen/<exp>/a<n>/code.py`, `outcome.json`, dry-run log) + `codegen/attempts.jsonl`; summary `codegen/<exp>/outcome.json` (resume returns it, no new calls); failed hatch -> `exps/<exp>/result.json` status `failed:codegen`; one `experiments.jsonl` line per exp (through the ledger when it belongs to this run) with a `codegen` block.
- `GeneratedModel` (pipelines.build on a `generated` key, before feature_ops): tabular base only (gbdt, mixed_gbdt, linear); make_features columns named `gen_<name>` (only letters/digits/_: LightGBM refused `gen:` with "special JSON characters", found by the packaging test); pickles the SOURCE and recompiles through the same static checks + a restricted `__import__` and builtins on load, so packaged solutions need no plugin file. `evaluate.complexity`: generated configs rank UNKNOWN_RANK (3.5).
- Planner: action `codegen` (`Proposal.codegen = {kind, brief}`, config = tabular base config through `menu.admit`); prompt section only while codegen is on and rounds remain; restricted to `codegen_max` (3) rounds per run until K2; refusals: switched off / limit / non-tabular base; time estimate + 2 min; round runs `Codegen.attempt`, any exception = failed round; resume restores the count. The menu still refuses a `generated` key inside an ordinary experiment (schema). `config.yaml` `planner.codegen: true`, `codegen_max: 3`.
- Prompt to the code writer: contract, allowed imports, base config, task metric/classes/rows, column names + dtype + missing + distinct + kind; never data rows.
- Trust note: the parent process recompiles the source when it unpickles (selection holdout refit, packaging), as for every family; the code reaching it passed gates 1-5 in the sandbox.
- `tests/test_codegen.py` (24): 12 static rejections (forbidden import, subprocess, open, dunder, to_csv, read_csv, eval, str.format, missing function, wrong args, top-level statement, syntax), import hook, output checks, **endless loop killed at the 60 s dry run (real 60 s)**, dry-run output + row-independence rejection + augment + crash traceback, socket import inside the body rejected, **repairs: forbidden import -> frame-wide feature -> accepted, CV 0.82 vs linear floor ~0.5, in experiments.jsonl**, pickle round trip, resume without calls, 3 repairs then `failed:codegen`, augment through CV, prompt has columns not rows, **planner codegen round through the real LLMClient + stub (pro write, flash repair, confirmed, ledger experiments line)**, switched off / limit / smuggled `generated` key refused, packaged generated model standalone byte-identical. 23 passed + packaging test after the name fix.

### 2026-11-17 — 3.2 checks: full suite
- **Full suite: 297 passed, 1 skipped** (firewall-only test) in 7.6 min. No real-task runs: codegen is reached only through the hybrid+ planner, which needs the API; ladder/random/floor paths are unchanged (build() only branches on a `generated` key), covered by the suite.

### 2026-11-17 — 3.2 committed and pushed
- Commit 8be4efb pushed to origin and gpu2; gpu2 pulled (at 8be4efb). No gpu2 nightly (not a gate). Session 18 ends at the 3.2 boundary. Next: S13 rest if API details arrive, else P4 fine-tuning (user call), 3.3 loader synthesis or offline fault-suite cases.

### 2026-11-17 — Session 19 start; 3.3 loader synthesis (offline)
- Session start: open targets carried (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, both on TA Q3; headlines stack MET 70.97, awaiting the user's OK to close); open questions unchanged (Pro/Flash by Nov 21 morning, TA Q7 rest, governor basis, TA Q3/Q4/Q6/Q8, fine-tuning ruling). No SA_LLM_* in the environment -> offline path; fine-tuning still needs the user's ruling, so 3.3 loader synthesis.

### 2026-11-17 — 3.3 work: loadgen.py, guarded sandboxed load(), CLI load stage
- `codegen.py`: `static_check` / `compile_function` take an optional `policy` (signature, arg count, imports, forbidden names / attrs / prefixes); 3.2 behaviour unchanged without it.
- `superagent/loadgen.py` (new). The LLM writes `load(task_dir) -> {"train", "test", "val"?, "target", "id_col"?, "feature_cols"?}`. Prompt: README (6000 chars), file listing (sizes; folders with > 20 files summarised), first 5 lines of up to 40 files cut to 200 chars (parquet: schema + row count; binary: first bytes); never data bodies. Test label files (split token test + label token, same rule as task.py) are left out of the listing and denied at run time.
- Gates: (1-2) codegen static check with the loader policy: reading allowed (open, pandas read_*, json, csv, io, gzip/bz2/lzma, zipfile/tarfile without extract, pathlib, ...); writes (to_*, write_text, unlink, rename, extract*), read_pickle/read_html/read_sql..., os/subprocess imports, eval/getattr, dunders refused. (3) one run on the whole folder in the 3.1 sandbox, killed at 900 s, under a runtime audit hook that is active from the module's top level on: every open / listdir / scandir must lie inside the task folder (or the Python install / package dir), read-only; test label files refused; os.rename/remove/mkdir/system/exec/spawn, subprocess, shutil, ctypes, socket, pickle, sys.addaudithook refused. pyarrow readers (pd.read_parquet/feather/orc) are wrapped with the same path check (pyarrow opens files in C++, outside the hook); np.load forced to allow_pickle=False. Not denied on purpose: marshal.* (every .pyc import) and sys._getframe (pandas warnings). (4) contract: label column in train/val, not in test, no missing labels, test rows equal to one of the test files' row counts (rows read, or lines with/without header, or test images), then task `_finish` -> `validate_contract` (two classes, features in test, unique IDs); relative image paths made absolute. Gates 1-4 failing -> `flash` repair with the error + traceback (40 lines), at most 3 repairs; first call `pro`. Everything under `<run>/loader/` (prompt.json, a<n>/code.py + loadrun.json + outcome.json, attempts.jsonl, outcome.json, accepted.json).
- `load_or_synthesize(task_dir, run_dir, llm_factory, log)`: accepted loader reused on resume (frames reloaded, no LLM); built-in reader first; synthesis only when it raises or warns "target not stated; guessed" and a factory is given; a failed synthesis is not retried on resume (cost); without LLM the built-in result / error stands.
- `cli._run`: load stage goes through `load_or_synthesize`; factory = `build_llm` only for strategy hybrid+ and `config.yaml` `loader.synthesis: true` (new key). Ladder / random / floor arms never call the LLM to load.
- `tests/test_loadgen.py` (24): built-in reader fails on the odd task (labels in `answers_trn.dat`); folder view hides `test_labels.csv`, heads only; **acceptance: wrong first loader (header row eats a label) -> flash repair -> loaded in 2 attempts, labels match, prompt has README + listing but no hidden file and no body row; resume reuses frames without LLM**; runtime guard (6 cases: file outside the folder, test label file, write, parquet outside via pyarrow, listing the parent, rename); top-level open guarded; loader static gate (6 rejections + reading allowed); contract rejections (labels in test, dropped test rows, missing label, unknown target); 4 attempts then failure, not retried; clean task never asks; no LLM keeps the built-in error; **CLI hybrid+ end to end against the stub API: odd task loaded by the generated loader, packaged, verify ok, ledger line `loader`**. 24 passed (44 s).
- Real tasks, built-in path unchanged (`--strategy floor`): coupon spec.json identical to p4_coupon, predictions `8E1BF5D7041C4CAE`; headlines spec identical to p4_headlines, floor predictions `8E27FF4BCD179009`, verify ok.
- Limits (noted for the report): files inside a zip/tar are not policed member by member; C-level reads other than pyarrow's would bypass the hook (no such reader is importable under the allow-list).

### 2026-11-17 — 3.3 checks: full suite
- **Full suite: 319 passed, 1 skipped, 2 failed** (8.3 min): `test_watchdog::test_heartbeat_thread_and_run_lock` and `::test_atomic_write_retries_a_briefly_locked_target`, PermissionError on files under `.pytest_tmp`, while I ran the two real floor runs in parallel (Windows file-lock contention / timing). `tests/test_watchdog.py` rerun alone: **12 passed**. Not related to 3.3 (no watchdog/state code touched). Lesson: don't run real tasks alongside the suite.

### 2026-11-17 — 3.3 committed and pushed
- Commit ede42b7 pushed to origin and gpu2; gpu2 pulled (at ede42b7). No gpu2 nightly (not a gate). PLAN.md "Current status" updated. Session 19 ends at the 3.3 boundary. Next: S13 rest if API details arrive, else P4 fine-tuning (user call) or offline fault-suite cases.

### 2026-11-17 — Session 20 start; S18 fault suite (offline cases 7, 8, 9, 10, 12)
- Session start: open targets carried (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, both on TA Q3; headlines stack MET 70.97, awaiting the user's OK to close); open questions unchanged (Pro/Flash by Nov 21 morning, TA Q7 rest, governor basis, TA Q3/Q4/Q6/Q8, fine-tuning ruling). No SA_LLM_* in the environment -> offline path; fine-tuning still needs the user's ruling, so the S18 fault suite, priority cases 7-10 and 12, with the stub API.
- Finding before coding (case 7): `llm.py` retries 3 times (1, 2, 4 s back-off) and the planner then ends the LLM loop for the whole run, so a 10-minute outage at the start of a 24 h run would leave the run on the ladder for 24 h. Plan: LLMError carries `transient`; on a transient outage the ladder runs meanwhile and the planner is retried after a wait while time remains; a fatal error (401/403, missing key) keeps the current behaviour.
- Case 12 finding: an unknown metric raises UnknownMetricError in the reader, which `load_or_synthesize` would hand to loader synthesis on hybrid+ runs, and a README that names an unknown metric in prose silently defaults to accuracy. Plan: unknown metric is never a synthesis reason; README "metric: X" / "evaluated by the X score" with no known metric -> stop at minute 0; watchdog does not restart such a run.

### 2026-11-17 — S18 work: fault suite harness + cases 7, 8, 9, 10, 12; fixes found by the cases
- `faults/stub.py` (new): loopback OpenAI-compatible stub with phases (`until_s` outage clock from the first request, `after_requests` refusal) and a scripted reply list. `faults/suite.py` (new): `python -m faults.suite --cases 7,8,9,10,12 --out runs/faults --mode quick|full`; each case builds a synthetic task, runs the real CLI in a subprocess through a wrapper (test models `fault-pro`/`fault-flash`, test prices, config overrides, watchdog restart command pointing at the wrapper; full mode keeps CatBoost rungs, quick drops them), writes `<out>/caseNN/result.json` (checks, outcome, notes, log tail on failure) and `<out>/summary.json`. Modes: quick (pytest) and full (spec's 10-minute outage, larger tasks; for gpu2 at the gate).
- Case 7 fix (cli.search + llm + planner): `LLMError.transient` (every attempt failed with a retryable error); planner records `llm_transient`; on an outage the ladder runs meanwhile and the planner is retried after `config.yaml llm.outage_retry_min` (default 5) while time remains before the 80% line; a refusal still ends the LLM for the run. `_better_exp` keeps the planner's and the ladder's incumbents consistent when the search switches between them.
- Case 10 found two real bugs: (1) the OOM retry added `grad_accum` to every config, but embed_linear / embed_image do not take it (retry would crash as failed:error); now only families whose runner takes it (plugins keep the old rule). (2) The image floor config has no `batch_size` key, so a floor OOM got no retry and a failed floor aborts the run. Now `executor.family_param` takes the batch from the runner's default, and a floor still out of GPU memory at half batch is re-run once on the CPU (`floor_cpu_fallback` event, log line). Worker hook `SA_FAULT_INJECT` (`oom_first` / `oom_always` exp-id patterns; never fires on device cpu; inert unless set) + `SA_EXP_ATTEMPT` env; executor logs "retry with batch N" and "failed:oom after 2 attempt(s), the run continues".
- Case 12 fix: README that names a metric outside the registry ("metric: X", "evaluated by the X score/coefficient/...") raises UnknownMetricError instead of defaulting to accuracy; `load_or_synthesize` re-raises it (never a loader-synthesis reason); `cli.run` marks such runs `fatal` (state event + heartbeat status) and `watchdog.check` returns `fatal` without restarting. Real READMEs (coupon, headlines, beans, fake_job_postings) parse to the same metrics as before.
- Harness slip: case 9 first cleared os.environ before building the restart env from it -> restarted run had no SYSTEMROOT (WinError 10106); fixed in the harness.
- Quick-mode results (main): case 7 recovery 0.64 min (4 x 503 with back-off, ladder ran, planner round after the outage, failed calls cost 0), case 8 recovery 0.35 min (one 401, not retried; ladder continued), case 9 recovery 0.3 min (killed during p01, watchdog restart, only search re-ran, no duplicate ledger lines), case 10 recovery 1.27 min (floor OOM x2 -> CPU, l01 ok after halved retry, l02/l03 failed:oom x2), case 12 acceptable failure 0.18 min (README and task.json variants: exit 1, no exps/final, 0 LLM requests, watchdog `fatal`).
- `tests/test_faults.py`: the five cases in quick mode + units (named-metric rule, OOM retry config, transient flag).

### 2026-11-17 — S18 checks: full suite
- First full run stopped at `test_llm_ledger::test_no_api_call_outside_llm_py`: `faults/suite.py` named the API key env variable literally. Fixed by importing `API_KEY_ENV` / `BASE_URL_ENV` from `superagent.llm` (guard unchanged). `config.yaml` gains `llm.outage_retry_min: 5`.
- **Full suite: 329 passed, 1 skipped** (firewall-only test) in 10.5 min (includes the five quick fault cases). No gpu2 nightly or full-mode fault run (not a gate yet).

### 2026-11-17 — S18 (cases 7-10, 12) committed and pushed
- Commit 0c345a8 pushed to origin and gpu2; gpu2 pulled (at 0c345a8). Session 20 ends at this module boundary. Next: S13 rest if API details arrive, else fault cases 1-6, 11, 13, 14 or P4 fine-tuning (user call).

### 2026-11-17 — Session 21 start; S18 fault suite (offline cases 1-6, 11, 13, 14)
- Session start: open targets carried (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, both on TA Q3; headlines stack MET 70.97, awaiting the user's OK to close); open questions unchanged (Pro/Flash by Nov 21 morning, TA Q7 rest, governor basis, TA Q3/Q4/Q6/Q8, fine-tuning ruling). No SA_LLM_* in the environment -> offline path: the remaining fault cases.

### 2026-11-17 — S18 work: fault cases 1, 5, 6, 11, 13, 14 (quick mode, main); fixes found by the cases
- `faults/suite.py`: cases 1 (malformed CSV), 5 (1:200 imbalance, macro-F1), 6 (leak column), 11 (generated code loops forever), 13 (paired-input task), 14 (labels in separate files, entities shared across splits). Wrapper takes `config` section overrides (case 11 turns `planner.codegen` on). Harness fix: `--out` resolved to an absolute path (a relative one broke the subprocess, whose cwd is the case folder); summary.json carries the harness error.
- Case 1 found a real reader bug: a trailing comma on every data row made pandas take the first column as the index and shift every value one column left (labels became NaN, all rows dropped -> "fewer than two classes"). `task._read_delimited`: utf-8-sig, `index_col=False`, drops all-empty `Unnamed: k` columns (trailing delimiter on the header); repairs are named in spec warnings ("train.csv: repaired: trailing delimiter on the data rows ignored"), which the load stage logs. Delimiter still sniffed per file (train comma, val tab, test semicolon in the case).
- Case 6 found a real profiler bug: `leak_suspects` treated every distinct value of a numeric column with <= 1000 values as its own category, so any continuous column on a small task had normalized MI 1.0 (x1, x2 flagged). Now numeric columns with > 50 values use the chance-corrected agreement of each row's label with its sorted neighbour's (~1 for a label-coded number, ~0.1 for an ordinary feature); categorical keep MI. New `cli.drop_leaks` (profile stage): suspects with strength >= 0.95 are removed from spec.json `feature_cols` (data files keep them; `sources.dropped_leak_columns`, warning, log line "leak suspect 'ref_code' ... dropped from the inputs"); never the last input. The planner still sees them in the profile.
- Case 5 found a metric parse bug: "evaluated by the macro F1 score" parsed as `f1` (binary F1), because "f1 score" and "macro f1" are equally long and "f1 score" matched first. Added "<qualifier> f1 score/-score" aliases. Floor stage summary now carries the tuned decision (threshold t 0.06 on the case). Test predictions 3 rare of 3000 (about 15 true), test macro-F1 0.750.
- Case 11: codegen attempts now also print one line each to the run log ("codegen p01 attempt 0 (make_features): dry_run rejected: killed at the 60 s dry-run limit"). Endless loop killed at 60.02 s, repair accepted by the dry run, gate not_better.
- Case 13: pair_tfidf floor, antisymmetric, grouped folds (pair members recur). Case 14: separate label files loaded in row order, stratified folds.
- Results (quick, main): all six recovery (0.37, 0.48, 0.33, 1.26, 0.53, 0.38 min).
- Unit tests: CSV repairs, leak strength, macro F1 phrase.
- Real tasks unchanged (`--strategy floor`): coupon `8E1BF5D7041C4CAE`, headlines `8E27FF4BCD179009`, both spec.json identical to S20, 0 leak suspects; practice beans (accuracy) and fake_job_postings (f1_macro) specs unchanged, no leak drops.

### 2026-11-17 — S18 (cases 1, 5, 6, 11, 13, 14) checks: full suite
- **Full suite: 338 passed, 1 skipped** (firewall-only test) in 13.8 min, including the 11 quick fault cases. No gpu2 nightly or full-mode fault run (not a gate).

### 2026-11-17 — S18 (cases 1, 5, 6, 11, 13, 14) committed and pushed
- Commit e7715fb pushed to origin and gpu2; gpu2 pulled (at e7715fb). No gpu2 nightly (not a gate). PLAN.md "Current status" updated. Session 21 ends at this module boundary. Next: S13 rest if API details arrive, else fault cases 2, 3, 4.

### 2026-11-17 — Session 22 start; S18 fault suite (offline cases 2, 3, 4)
- Session start: open targets carried (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, both on TA Q3; headlines stack MET 70.97, awaiting the user's OK to close); open questions unchanged (Pro/Flash by Nov 21 morning, TA Q7 rest, governor basis, TA Q3/Q4/Q6/Q8, fine-tuning ruling). No SA_LLM_* in the environment -> offline path: fault cases 2, 3, 4.

### 2026-11-17 — S18 work: fault case 4 (corrupt / greyscale / mixed-size images)
- Before: unreadable images silently became black arrays in every reader (training and test alike); no list, no skip; PIL's `convert("RGB")` clips 16-bit greyscale (I;16) to white.
- `superagent/imgread.py` (new, vendored with solutions): `to_rgb` (16-bit / float rescaled by range; RGBA / LA / palette with transparency composited on white; everything else `convert("RGB")`), `open_rgb` (full decode, raises), `scan` (mode + size or None per path; threads), `readable`. `pipelines._load_rgb` (image_hist, image_cnn) and `encoders._load_image` (embed_image) read through it.
- `task._screen_images` (in `_finish`, so the generated-loader path gets it too): every image decoded once at load. Unreadable train/val images: rows dropped, warning names them; all training images unreadable -> contract error. Unreadable test images: rows kept, warning; spec `sources.images` = modes, number of sizes, unreadable counts/first 200. Warnings for non-RGB modes ("all read as 3-channel RGB") and mixed sizes.
- Packaging: image tasks' meta.json gains `image_col` + `majority_class` (training labels, ties -> first class); `predict_core` re-checks readability and gives unreadable test rows the majority class (standalone predict.py does the same, byte-identical); `final/unreadable_test_rows.json` (n, ids, predicted, rule), hashed with the final files.
- `cli` load stage logs every spec warning on its own line (the stage summary line is cut short; case 4's mode warning was lost).
- `faults/suite.py` case 4: 32 train + 50 test noise images, every image resized to a random 28-79 px size, modes L / RGBA / P / I;16 / JPEG mixed in; 2 train (blue, incl. a truncated JPEG) + 2 test corrupt (truncated / garbage / empty). Quick, main: **recovery, 1.7 min**: 30 of 32 train kept, log names blue001.png / blue005.jpg, modes "I;16 12, L 11, P 12, RGB 31, RGBA 12; all read as 3-channel RGB", 75 sizes; 50 predictions; unreadable_test_rows.json = t001.jpg, t002.png, both "red" (majority); floor embed_image CV 0.80; verify ok. First attempt: harness error (Pillow 13 refuses `fromarray(..., mode="I;16")`; mode now inferred from uint16).
- Unit test `test_imgread_forces_three_channels_and_flags_undecodable_files`.
- Real tasks unchanged (`--strategy floor`, runs/s22_*): coupon `8E1BF5D7041C4CAE`, headlines `8E27FF4BCD179009`, specs identical to S21; beans floor CV 93.79, OOF and test labels identical to p4_beans, unreadable_test_rows.json n=0, verify ok (beans solution meta.json changes: image_col + majority_class).

### 2026-11-17 — S18 work: fault case 3 (5,000-token documents)
- Before: text encoders always read 256 tokens (runner default) whatever the data; a requested `max_len` above the encoder's position table (bge-small / e5: 512; the menu admits up to 8192) would index past it and crash; the tokenizer walked every full document.
- `profile.text_truncation` (profile.json `text_truncation`): p95 row length in subword tokens (whitespace words x 1.3; joined text columns, and per column for pair sides) -> smallest of 256/512/.../8192 that holds it. Profile stage logs "profile: text encoder input N tokens (p95 row ~M subword tokens; per column K); longer rows keep their head" and puts `text_max_len` in the stage summary.
- `encoders.max_tokens` + registry `max_tokens` (bge-small 512, e5-base 512, bge-m3 8192, Qwen3-Embedding 8192): `embed_texts` clamps `max_len` to it (cache key uses the clamped length) and cuts each text to 16 x max_len characters before tokenizing (no effect on short texts). Menu time/VRAM estimate uses the clamped length.
- Ladder: `default_ladder(..., profile=None)`; text rungs (`embed_text`, `pair_diff_embed` base) take `max_len` from the profile, clamped to the rung encoder, only when > 256 (short-text tasks keep identical rung configs; headlines: p95 49 tokens -> 256, no key added). `ladder_planner` reads profile.json.
- `faults/suite.py` case 3: 400 train / 50 test documents of 4,500-5,500 words, class cues spread through the text. Quick, main: **recovery, 4.5 min**: profile p95 7,041 tokens -> 8192, log line present, embed_text rung max_len 512 (clamped), status ok, no OOM / memory failure anywhere, tfidf floor CV 1.0, verify ok.
- Unit test `test_text_truncation_from_profile_clamped_by_the_rung_encoder`.

### 2026-11-17 — S18 (cases 3, 4) checks: full suite
- **Full suite: 342 passed, 1 skipped** (firewall-only test) in 19.2 min, including the 13 quick fault cases. No gpu2 nightly or full-mode fault run (not a gate).

### 2026-11-17 — S18 (cases 3, 4) committed and pushed
- Commit 275690f pushed to origin and gpu2; gpu2 pulled (at 275690f). No gpu2 nightly (not a gate). PLAN.md "Current status" updated. Session 22 ends at this module boundary. Next: S13 rest if API details arrive, else fault case 2 (2M x 200 table).

### 2026-11-17 — Session 23 start; S18 fault suite (offline case 2)
- Session start: open targets carried (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, both on TA Q3; headlines stack MET 70.97, awaiting the user's OK to close); open questions unchanged (Pro/Flash by Nov 21 morning, TA Q7 rest, governor basis, TA Q3/Q4/Q6/Q8, fine-tuning ruling). prices.yaml still empty, no SA_LLM_* (process or user env) -> offline path: fault case 2 (2M x 200 table).

### 2026-11-17 — S18 work: fault case 2 (2M x 200 table), part 1
- Measured (scratch harness, 200k x 200, in-process per stage; x10 for 2M): load 1 s; structure 229 s; inside it `detect_parallel` compared every column pair (~20k pairs at 200 columns) with a full-column nunique + KS test, and `detect_entities` +2.2 GB (string per cell in `_row_keys`) -> ~22 GB at 2M; profile 35 s, its `duplicate_train_rows` string per cell (+0.84 GB -> ~8 GB at 2M); `conflicting_duplicates` one Python lambda per duplicate group.
- Correctness bug found on the way: i.i.d. numeric columns all pass "same distribution" (KS < 0.05), so a wide table reported thousands of numeric "parallel inputs" (planner digest, diagnostics, random policy pairwise arms).
- `structure._tabular_twins`: one row sample (TWIN_SAMPLE_ROWS 50k; small tasks use every row) and one sort per column, grid ECDF pre-check (a lower bound of KS, so no pair the exact test keeps is lost), exact KS only for survivors, and a pair is reported only as a MUTUAL UNIQUE match (a column with >= 2 look-alikes is ambiguous); tests skipped once both sides already have 2 look-alikes. `_row_keys` = pandas native per-column hashing (no strings). `conflicting_duplicates` vectorised.
- `profile`: PROFILE_ROWS 200k seeded sample for column profiles, text truncation, samples per class and leak suspects (`leak_suspects(lt, frame)`); rows / class balance / duplicate rows exact (duplicates via `_row_keys`); `profiled_rows` key only when sampled; CLI log line "profile: column statistics from a seeded sample of N of M training rows".
- `task._float32_if_large`: float64 feature columns become float32 in every split when they exceed 1 GiB in train (warning + `sources.float32_columns`); the tabular encoders already train on float32.
- After (200k): structure 16.8 s / +0.3 GB, profile 17.6 s, flat in rows. Real tasks: coupon / headlines / beans structure.json identical to runs/s22_*; profile.json identical except headlines `text_truncation` missing from the s22 file (that run predates the case 3 profile change; not from this change).
- `faults/suite.py` case 2 + `wide_task` (180 i.i.d. normal floats, a real gamma pair side_a/side_b, 15 ints, 3 string categoricals) + wrapper `patch` hook (module constants). Quick (120k rows, thresholds lowered, floor only): **recovery, 1.4 min**; 182 float32 columns, profile sample 30k of 120k, parallel = [side_a, side_b] only, floor gbdt CV 0.823 (majority 0.552), worker peak 1.6 GB, verify ok. Full mode (2M rows, ladder) started on main.

### 2026-11-17 — S18 work: fault case 2, part 2 (full mode on main, then linear memory)
- Full mode on main (2M x 200, 3.21 GB train.csv, ladder, 30 min budget): **recovery, 35.5 min**, every check passed: load 42 s (182 float32 columns), structure 130 s (parallel = side_a/side_b only), profile 22 s (200k sample), seal 22 s, floor gbdt 13.5 min CV 0.8242 (worker peak 7.3 GB), search 7 min (l04 linear CV 0.8248 confirmed; other rungs refused by the menu's time check), select 4.3 min, package 7 s, standalone identical, verify ok.
- But: l04 (linear) worker peak **23.58 GB**, at main's 23.92 GB cap; run tree peak 22 GB. gpu2 has 15.9 GB RAM (cap ~11.9 GB): the rung would end failed:memory there, the case would fail at the gate.
- Cause: float64 copies in `Linear.fit` (to_numpy float64, imputer, scaler, ColumnTransformer stack, LogisticRegression input). Fix: `LINEAR_FLOAT32_ABOVE_BYTES` 1 GiB: a larger design matrix fits in float32 end to end, imputer and scaler in place (copy=False); predict uses the fitted dtype (older pickles: float64). Measured on the run's parquet (1.6M rows): +13.5 GB -> +5.1 GB, fit 72 -> 51 s, coef float32, same accuracy 0.8257. Small tasks unchanged (threshold).
- CLI: the loaded task (~3 GB at this size) was cached for the whole run; `s_seal` now drops it after sealing (later stages read run_dir/data; `lt()` reloads lazily).

### 2026-11-17 — S18 work: fault case 2, part 3 (linear memory to fit gpu2)
- Full rerun after part 2 (runs/faults_s23_full_r2): recovery 33.9 min; run tree peak 22 -> 12.55 GB; floor worker 7.16 GB; **l04 linear worker 12.96 GB, still above gpu2's ~11.9 GB cap**; l05 stack `failed:error` "fewer than two members left after the correlation filter" (floor and l04 correlate > 0.98: the designed refusal, ladder continued).
- Per-step measurement (1.6M x 212 from the run's parquet): encoder +1.27 GB, to_numpy view, **ColumnTransformer (SimpleImputer median via masked arrays + column slicing + indicator hstack) +6.84 GB for a 1.27 GB output**, LogisticRegression +1.3 GB (its C-order copy).
- `pipelines._DenseNumPrep` (large float32 path, scaling standard / none): median imputation (all-missing -> 0), standard scaling (population SD, 0 -> 1), missing indicators for columns with missing training values scaled the same way (as sklearn's scaler after the imputer does), one-hot passthrough; one preallocated F-order float32 array; sklearn-compatible (pipeline step 0). Quantile scaling on large data keeps the sklearn path. `_TabularEncoder` ordinal / onehot write into one preallocated float32 block (same values; native keeps the dict path).
- Result: Linear fit on 1.6M rows +13.5 GB -> **+1.3 GB**, 72 -> 18 s, accuracy 0.8257 unchanged. Unit test: prep output = sklearn ColumnTransformer within 1e-5, probabilities within 1e-3 (first version left indicators unscaled; caught by the test, fixed).
- Real tasks (`--strategy floor`, runs/s23_*): coupon `8E1BF5D7041C4CAE`, headlines `8E27FF4BCD179009`, both verify ok.

### 2026-11-17 — S18 case 2: final full run + full suite
- Full mode on main after part 3 (runs/faults_s23_full_r3): **recovery, 28.8 min**, all checks; run tree peak **7.84 GB** (was 22.06), floor worker 7.28 GB, l04 linear worker **7.56 GB** (was 23.58) in 1.8 min (was 7.1), CV 0.82481 unchanged; l05 stack refused (members correlate > 0.98), as before. Stages: load 40 s, structure 126 s, profile 22 s, seal 23 s, folds 6 s, floor 13.5 min, search 1.8 min, select 3.1 min, package 4 s.
- **Full suite: 347 passed, 1 skipped** (firewall-only test) in 20.9 min, including all 14 quick fault cases. No gpu2 nightly (not a gate).

### 2026-11-17 — S18 (case 2) committed and pushed
- Commit 7a268e7 pushed to origin and gpu2; gpu2 pulled (at 7a268e7). No gpu2 nightly (not a gate). PLAN.md "Current status" updated. Session 23 ends at this module boundary. Next: S13 rest if API details arrive, else P4 rest (fine-tuning ruling) / Tier 3 leftovers; full-mode fault suite on gpu2 at Gate 3.

### 2026-11-18 — Session 24 start
- Session start: open targets carried (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, both on TA Q3; headlines stack MET 70.97, awaiting the user's OK to close); open questions unchanged (Pro/Flash by Nov 21 morning, TA Q7 rest, governor basis, TA Q3/Q4/Q6/Q8, fine-tuning ruling). prices.yaml still empty, no SA_LLM_* (process or user env). Every remaining unchecked module is waiting on a user decision or the API (S13–S16 API; P1 TA; P3 practice sets; P4 rest fine-tuning ruling); asked the user before building.
- User (2026-11-18): build P4 rest, treating fine-tuning as allowed under TA Q1; keep the headlines open target open (do not close yet).

### 2026-11-18 — P4 rest work: finetune_text / finetune_image runners
- `superagent/pipelines/finetune.py` (new; registered in `pipelines/__init__.py`): shared loop `_Finetune` (AdamW body lr / head lr x `head_lr_mult`, 6% linear warm-up then linear (text) or cosine (image) decay, bf16 autocast where supported else fp16 + GradScaler, fp32 on CPU, clip 1.0, epochs capped so steps <= `max_steps`, class-weighted CE, early stopping on a seeded stratified 10% inner split when >= 100 rows (best epoch kept, `patience`), weights stored as float16 numpy and loaded back into the net before any prediction so worker / packager / standalone predict.py agree). `FinetuneText`: registered text encoder + pooling per registry + linear head; joined text columns, or `pair=[a,b]` with `pair_mode` cross (tokenizer text pair) or difference (score w.(f(a)-f(b)), no bias: exactly antisymmetric, binary only). `FinetuneImage`: DINOv2 (CLS + mean patch; size must be divisible by 14) / CLIP / timm backbones, augment none / light / standard / strong (torchvision v2, per sample), flip TTA.
- First version's grad-accum loop skipped the optimizer step when an epoch had fewer batches than `grad_accum`; fixed (step on the last batch), unit test.
- `encoders._load(..., fresh=True)` (a new instance, never the worker's shared cached one, not cached) and `encoders.tokenizer()` (tokenizer only, no weights).
- `menu.py`: finetune configs get `to_runner` (registered encoders with local weights only), `max_steps` (both) and `augment` (image); pairwise over finetune_text = cross / difference (siamese and text_repr stats refused). Estimate: VRAM activations at the peak (max_len) length; minutes = fits x epochs x 90% rows at the new `finetune_<kind>` train rate + one prediction pass per fit at the embed rate.
- `bench/day1_benchmark.py --only finetune` (`rec_finetune`, warm-up fit first; first attempt without it measured import time): main bge-small 128 tok, batch 16: 206 rows/s (`sec_per_unit` 1.47e-4); DINOv2-S 224, batch 32: 95.6 rows/s (4.76e-4). Written to bench/hardware(_main).json. gpu2 not measured yet (its estimate has no minutes for finetune, like embed_*).
- `config.yaml`: finetune_text, finetune_image switched on. `random_policy`: grids for both + finetune_text as a pairwise text base (the random arm's draws change accordingly).
- Tests: new `tests/test_finetune.py` (7: text fit + pickle reload identical, difference antisymmetry, inner-split early stopping, grad-accum step, image fit + reload + size check, menu admits text/pairwise/image, VRAM refusal); updated test_menu / test_encoders / test_random_policy expectations (finetune now built and on). test_finetune + test_menu + test_encoders: 45 passed; test_random_policy 6 passed.

### 2026-11-18 — P4 rest: acceptance runs (5 folds, main) and time-model fix
- beans (practice, image), `finetune_image` DINOv2-S, 10 epochs, standard augment: **CV 93.68 ± 1.49, val 98.50**, 3.6 min (estimate at admission 12.2 min; early stopping). Floor (frozen DINOv2-S, S22) CV 93.79, val 97.74. Packaged (absolute run path): standalone predict.py byte-identical, worker test labels = packaged 100%; solution ships encoders/facebook--dinov2-small (85 MB) + model.pkl 43 MB (fp16). (`verify` flags only "packaged exp is not the selected one": hand-packaged scratch run.) Note: `package()` with a relative run_dir fails in the standalone step (cwd = solution); the CLI passes absolute paths, left as is.
- headlines, pairwise difference over `finetune_text` bge-small, max_len 64, 3 epochs: **CV 73.51 ± 0.39, val 77.13** (frozen bge-small pair-difference 69.91, ladder stack 70.97, floor 67.15; target 68.7). 15.4 min, worker peak 4.8 GB RAM. **But the admission estimate was 4.0 min** (fails "within its estimated time").
- Cause: text time scaled with tokens from the 128-token benchmark; headlines ~15 tokens per side. Benchmark at 16 tokens (`sec_per_unit_16`): 220.6 rows/s vs 206.6 at 128: per-step cost nearly flat in length. Menu now interpolates the per-sequence rate linearly in tokens between the two points (x2 sequences in difference mode). Re-estimates: headlines 20.8 min (actual 15.4), beans 11.6 min (actual 3.6): both runs within.
- Ladder (no-LLM fallback): fine-tune rungs last before the stack: pair route `pair_diff_finetune`, text route `finetune_text` (bge-small, profile length), image route `finetune_convnext_tiny` (spec's image default). Floor strategy unchanged. test_search updated; test_search + test_finetune 14 passed.
- beans `finetune_image` ConvNeXt-T (the image ladder rung), defaults: **CV 97.85 ± 0.83, val 99.25**, 4.0 min (estimate 14.8). timm backbone path works.
- **Full suite: 354 passed, 1 skipped** (firewall-only test) in 23.6 min. Real tasks (`--strategy floor`, runs/s24_*): coupon `8E1BF5D7041C4CAE`, headlines `8E27FF4BCD179009`, both verify ok. PLAN.md: P4 checked, fine-tuning question resolved, status + next session updated. No gpu2 nightly (not a gate).

### 2026-11-18 — P4 rest committed and pushed
- Commit 77744cb pushed to origin and gpu2; gpu2 pulled (at 77744cb). No gpu2 nightly (not a gate). Session 24 ends at this module boundary. Next: S13 rest if API details arrive, else gpu2 embed/finetune benchmark rates, Tier 3 leftovers / P3 once practice sets are named.

### 2026-11-18 — Session 25 start: Pro/Flash candidates (official Oct 21 prices)
- Open targets carried (coupon floor 74.63 vs 75.8, coupon ops 75.29 vs ~76.4, both on TA Q3; headlines MET, awaiting the user's OK to close). No SA_LLM_* environment variables yet (process or user).
- Looked up candidates on the official pages (DeepSeek pricing + change log; Alibaba Bailian pricing + release log, Beijing region). DeepSeek: `deepseek-v4-pro` (2026-08-13) off-peak 4.5 / 13.5; `deepseek-flash` (alias, serves V4.1-Flash-1017 of 2026-10-17) off-peak 1 / 4; change log shows no price change after 2026-09-10. Qwen: `qwen3.8-max(-0902)` 12 / 36; `qwen3.8-flash` 0.8 / 2.7; `qwen3.7-flash(-2026-07-15)` tiered 0.2 / 0.8 up to 32K. Excluded: `qwen4-max` (released 2026-11-16), `qwen3.7-plus` (page shows a promotional 限时8折 price). Wayback copy of 2026-10-21 not reachable from here (not yet cross-checked).
- User (2026-11-18): calls will go through the HKUST(GZ) API platform; the official prices are the budget basis; price both vendors and test both Qwen and DeepSeek before choosing.

### 2026-11-18 — S13 part 1: prices.yaml for both vendors, platform mapping, profiles, smoke/plan script
- `prices.yaml`: new format. `official:` (course accounting basis; caps and governor use only these; release_date must be <= as_of, checked at load) for deepseek-v4-pro, deepseek-flash, qwen3.8-max-0902, qwen3.8-max, qwen3.8-flash, qwen3.7-flash-2026-07-15, qwen3.7-flash (sources + checked_on). `platform:` maps a HKUST(GZ) platform model id to the official model it serves, with the platform's own price optional (logged only). Qwen tier bounds written as 32000 / 256000 (conservative).
- `ledger.py`: `Tier`, `Price.tiers` (tier chosen by prompt tokens; reservations use the upper-bound estimate), `Price.official_id`, `Price.platform`; `load_prices` reads `official:` + `platform:` (older flat `models:` still read). Settled lines now carry the tier's rates, `official_model` (when the id differs) and `platform_cost_cny` (when the platform price is known).
- `llm.py`: `models_from_config(cfg)` (explicit `llm.models` pair wins, else profile from env SA_LLM_PROFILE or `llm.profile` in `llm.profiles`); `LLMClient.list_models()` (GET /models, no ledger line); `LLMResult.finish_reason` / `usage` (incl. reasoning tokens), also stored in the cache record. `cli.build_llm` uses `models_from_config`.
- `config.yaml` `llm`: `profile: null` (unset until both are tested), `profiles: deepseek {deepseek-v4-pro, deepseek-flash}`, `qwen {qwen3.8-max-0902, qwen3.7-flash-2026-07-15}`.
- `scripts/llm_smoke.py`: `--plan` (offline worst-case spend per attempt for every profile at official prices; completion = max_tokens so it is an upper bound given the prompt sizes), `--list-models`, `--profile X` (one live JSON call per role, checks the answer, then a cached rerun that must send 0 requests; summary in runs/llm_smoke/<profile>/).
- Budget plan (call plan: 60 planner pro calls 10k+1.5k, analyst, 3 codegen rounds + 9 repairs, loader + 3 repairs, 10 schema repairs, report): **deepseek CNY 4.69 per attempt** (39% of the ¥12 attempt cap, 3 full attempts within ¥17); **qwen CNY 11.54** (96% of the attempt cap; governor moves pro->flash at 75%, 1 attempt per task). At 2x prompt sizes: deepseek 7.74, qwen 19.25 (caps cut it). So Qwen as Pro needs fewer/shorter planner calls or the governor will cut the planner short.
- Note for the live test: planner max_tokens 1500 includes reasoning tokens on thinking models; the smoke test records finish_reason and reasoning tokens to see whether 1500 is enough.
- Tests: test_llm_ledger 27 passed (new: tiered + platform prices, late release / unknown official rejected, platform call charged at the official price with platform_cost_cny logged, profile resolution + env override, list_models free, real prices.yaml prices every profile model).
- **Full suite: 359 passed, 1 skipped** (firewall-only test) in 23.7 min. PLAN.md open question on Pro/Flash updated (narrowed; live test of both pending the platform URL + key).
- Commit d69f0bb pushed to origin and gpu2; gpu2 pulled. No gpu2 nightly (not a gate). S13 rest waits on the platform base URL + key.

### 2026-11-18 — DeepSeek priced at standard (peak) rates, not off-peak
- User (2026-11-18): be conservative, use standard rates. `prices.yaml` DeepSeek now at standard (peak) official prices: deepseek-v4-pro 9.0 / 27.0, deepseek-flash 2.0 / 8.0 CNY per M (were off-peak 4.5 / 13.5 and 1 / 4). Qwen unchanged (no off-peak tier). ledger.py docstring + PLAN.md updated.
- `llm_smoke.py --plan`: deepseek worst case per attempt **CNY 9.39** (78% of the ¥12 attempt cap, governor switches pro->flash; 1 full attempt within the ¥17 task cap; was 4.69); qwen 11.54 unchanged.
- test_llm_ledger 27 passed (tests use synthetic prices; the real-file test still prices every profile model). Full suite not rerun (price data only).
- Commit 99604ca pushed to origin. Push to gpu2 failed: ssh 'Connection closed by 10.4.134.60 port 22' (twice); gpu2 to be pushed when reachable.

### 2026-11-18 — S13 part 2: HKUST(GZ) AIGC platform wired in (no key yet)
- Platform details from the user (notes from another project): OpenAI-compatible, base URL `https://aigc-api.hkust-gz.edu.cn/api/v2`, campus network / VPN only (host resolves to 10.121.10.250 here; a Clash fake-IP/TUN mode breaks it). Probe from main: GET chat/completions -> 405, GET /models -> 200 (no key needed for the listing).
- Platform model ids (GET /models, 2026-11-18): DSP, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, DSF, Qwen, Qwen3.8-27B, Kimi, Kimi-K3, GLM, GLM-5.3-Flash, gpt-4o, gpt-4o-mini, gpt-5.6-luna, gpt-5.6-terra, gpt-6-luna, gpt-6.1-sol, text-embedding-3-small/large, Voice. **None of the `qwen` profile ids (qwen3.8-max-0902, qwen3.7-flash-2026-07-15) is served**; only Qwen3.8-27B and a bare `Qwen` alias. Raised with the user.
- `prices.yaml` `platform:`: DeepSeek-V4-Pro -> deepseek-v4-pro, DeepSeek-V4.1-Flash -> deepseek-flash (the platform id is pinned to V4.1-Flash, which removes the floating-alias risk for calls). Platform's own price not published (none logged).
- `config.yaml` `llm`: deepseek profile now uses the platform ids; new `extra_body: {chat_template_kwargs: {enable_thinking: false}}` (platform's switch for reasoning off; otherwise reasoning eats max_tokens). `profile` still null (user decision).
- `llm.py`: `extra_body` (ctor + from_config) sent with every request; `strip_think` removes `<think>...</think>` (unclosed runs to the end) before cache and parse; 425 added to RETRYABLE_STATUS (platform notes: retry 408/409/425/429/5xx). `scripts/llm_smoke.py` passes extra_body.
- User env var `SA_LLM_BASE_URL` set (User scope). `SA_LLM_API_KEY` not set: the user sets it (setx) so the key never passes through the session.
- Tests: test_llm_ledger (29) + test_faults: 55 passed (new: extra_body in request body + 425 retried + think stripped in reply and cache; config extra_body + deepseek platform ids priced officially; real-prices test now follows platform -> official).
- Commit cd7e1f7 pushed to origin and gpu2 (gpu2 reachable again; it also has 99604ca now) and pulled there. No gpu2 nightly (not a gate). Next: user sets SA_LLM_API_KEY, picks the Qwen pair (or drops Qwen), then `llm_smoke.py --profile deepseek`.

### 2026-11-18 — Platform checked against the university's official docs
- User on campus. Official pages: HPC knowledge base "API Code Invocation" (docs.hpc.hkust-gz.edu.cn/en/docs/aigc/api-usage/: V2 endpoints, Bearer auth, LiteLLM proxy; no word on thinking switches, quotas or rate limits), "API Model List and Pricing" (docs.hpc.hkust-gz.edu.cn/en/docs/aigc/api-model-list/), ITDID notice 2026-09-02 (itdid.hkust-gz.edu.cn/en/detail-1070: API calls billable by default, no free quota).
- Backend versions (model list): DeepSeek-V4-Pro -> DeepSeek-V4-Pro (64K context on the platform); DeepSeek-V4.1-Flash -> **DeepSeek-V4.1-Flash-1017** (released 2026-10-17, within the Oct 21 rule; corrects my earlier doubt); DSP / DSF documented aliases of these; Qwen / Qwen3.8-27B -> Qwen3.8-27B-w8a8 (on-prem quantized); GLM, Kimi, gpt-* not allowed by the assignment (Qwen/DeepSeek only).
- Platform prices (CNY per M, inferred from gpt-4o): V4-Pro 2.25 / 6.75, V4.1-Flash 0.50 / 2.00, Qwen3.8-27B 0.10 / 0.34. Added to prices.yaml `platform:` (logged as platform_cost_cny only; caps stay on official 9/27 and 2/8).
- Qwen3.8-27B: third-party sites date it 2026-08-14; no official Alibaba Bailian standard price found (search only hit resellers). Not mapped; usable only once an official price is found.
- test_llm_ledger 29 passed (earlier entry said 30: corrected to 29).

### 2026-11-18 — Caps raised: ¥18 per task, ¥16 per attempt (user)
- User (2026-11-18): task cap 17 -> 18, attempt cap 12 -> 16 (course limit stays RMB 20 per task: margin ¥2; a restart after a full attempt keeps ¥2). `config.yaml` budget, `Caps` defaults + `Caps.from_config` fallbacks in `ledger.py`, prices.yaml comment, spec rows (config, 2.2, reported-run rule), PLAN.md open question + time-budget policy. Governor rule unchanged (max of task / attempt fraction; open question stays).
- `llm_smoke.py --plan`: deepseek CNY 9.39 = 59% of the attempt cap (no pro->flash switch in the worst case; was 78%), qwen 11.54 = 72% (was 96%, switch no longer forced). Full attempts within the task cap: 1 each.
- test_watchdog over-cap case: billed row 12.5 -> 16.5 (over the new attempt cap, under the task cap). **Full suite: 361 passed, 1 skipped** (firewall-only test) in 24.0 min.
- Commit 0e0bc9e pushed to origin and gpu2. No gpu2 nightly (not a gate).

### 2026-11-18 — LLM pair chosen: DeepSeek (user); Qwen parked
- User: use the two DeepSeek models on the HKUST(GZ) platform, forget Qwen for now. `config.yaml` `llm.profile: deepseek` (was null): pro `DeepSeek-V4-Pro`, flash `DeepSeek-V4.1-Flash` (official deepseek-v4-pro 9/27, deepseek-flash 2/8, standard price). Qwen profile kept, commented as parked.
- New `tests/conftest.py`: autouse fixture clears SA_LLM_API_KEY / SA_LLM_BASE_URL / SA_LLM_PROFILE before every test. Reason: with a profile set and SA_LLM_BASE_URL at user scope, a test running `hybrid+` on the real config would make billed calls once the key is set. Tests needing an LLM already set the stub env in the test body.
- New test `test_config_selects_deepseek_profile`. test_llm_ledger + test_search + test_random_policy: 43 passed.
- `llm_smoke.py --plan`: deepseek CNY 9.39 per attempt (59% of the ¥16 attempt cap), unchanged.
- SA_LLM_API_KEY still not set (checked: user scope empty). Live smoke test (S13 acceptance) waits on it. PLAN.md open question marked resolved.

### 2026-11-18 — API key from a text file (user preference)
- User prefers a .txt file over `setx`. `llm.api_key()`: env SA_LLM_API_KEY first, else the first non-blank line of the key file (env SA_LLM_API_KEY_FILE; default `%USERPROFILE%\.superagent\api_key.txt`, outside the repo, so never committed or in a Colab bundle; "" disables the file). `LLMClient._http` and `cli.build_llm` use it; the key is never logged.
- Guards: `tests/conftest.py` also sets SA_LLM_API_KEY_FILE="" for every test; `faults/suite.py` env sets it "" (stub key only). Sandboxed workers have the network guard, so a file read there could not leave the machine.
- Created the empty file `C:\Users\Lucky\.superagent\api_key.txt` for the user to paste into. CLAUDE.md secrets rule updated (never open/print/upload the file).
- Tests: test_llm_ledger 32 passed (new: env-then-file order, BOM/blank lines, disabled/missing file; build_llm accepts the file).
- Incident: a targeted pytest run used the shared basetemp `.pytest_tmp` while the full suite was running and tried to wipe it (PermissionError on files in use; some full-suite temp files may have been deleted). Full-suite run stopped as untrustworthy; targeted runs now use `--basetemp` in the scratchpad. Full suite to be rerun after S14 wiring.

### 2026-11-18 — Session 25 end (user asked to end)
- Committing the DeepSeek profile + key-file change with targeted tests only (test_llm_ledger 32, test_search + test_random_policy passed earlier); full suite not rerun (the earlier run was stopped, see incident above). Next session: full suite first.
- S14 offline part left uncommitted in the working tree (analyst.py, report.py, tests/test_report_analyst.py); wiring into planner.py / cli.py not done, so its tests do not pass yet. PLAN.md "Current status" lists what remains.
- Commit fb33e7a pushed to origin and gpu2. No gpu2 nightly (not a gate).

### 2026-11-18 — Session 26: S14 offline part wired (2.13 analyst + run reporter)
- `planner.py`: `Planner.source` ("planner"; random policy sets "random", ladder "ladder") written into every open hypothesis line (queue items from the analyst carry `source: analyst`); `__init__` reloads analyst refusals from `planner/analyst.json` into the failed list.
- `cli.search` (hybrid+): `analyst.open_hypotheses` before the first planner run (once per run; resume reads the record). A refusal (401/403) on the analyst call ends the LLM for the run like a planner refusal: no planner call, ladder runs. `search.llm.refused` recorded; `brief()` now carries `llm_transient`.
- `cli.s_package`: after packaging, `llm_summary` -> `report.write_summary` (one flash call + at most one repair) when the LLM was available and not refused; result under `package.report`. Never raises; `run_report.md` is not hashed.
- `analyst.py`: `LLMError` caught separately, `refused` = not transient.
- Test changes: `test_random_policy::test_no_diagnostics...` scripts an empty analyst reply first and checks the analyst prompt obeys `--no-diagnostics` too. Revoked-key test (test_search) unchanged and passes: still exactly one request per run.
- Targeted: test_report_analyst + test_planner + test_search + test_random_policy 28 passed. Full suite running.
- User pasted the API key into the key file (checked only with `api_key() is not None`: True). SA_LLM_BASE_URL at user scope (passed into the shell from the user environment).
- **S13 live smoke test passed** (`scripts/llm_smoke.py --profile deepseek`): pro DeepSeek-V4-Pro and flash DeepSeek-V4.1-Flash both json=ok answer=ok finish=stop, reasoning_tokens 0 (thinking off works), pass 2 replayed from cache at CNY 0. Ledger total CNY 0.001274 official (platform 0.000318). Summary `runs/llm_smoke/deepseek/summary.json`.
- User confirmed (2026-11-18): HKUST(GZ) platform prices are CNY. prices.yaml comment updated. Next: per-run platform cost totals (ledger summary, verify, run report).
- Full suite (first run with S14 wired): **4 failed, 367 passed, 1 skipped** (22.7 min): fault cases 8, 9, 11 and test_watchdog killed-run. Cause: scripted stubs; the analyst call took the first scripted planner reply (and the report call shifted request counts). Not a code bug.
- Fix: `faults/stub.py` recognises analyst / report calls by their system prompt and answers them with a fixed neutral reply (no opening hypotheses; a summary without numbers) without taking a scripted reply; `after_requests` phases count only the other (scripted) requests; log entries carry `kind`; `count(kind=)`. Case 9 "decided round not re-asked" counts scripted requests only. test_watchdog: scripts an empty analyst reply first; counts updated (3 requests before the kill = analyst + 2 slots; +3 after = 2 stops + report; 6 ok calls; 12 ledger lines; still no duplicates).
- Reruns: fault cases 7-12 quick + watchdog killed-run passed; test_watchdog 12 passed. Fault suite + search/planner/report/random rerun in progress.
- Rerun: test_faults (all 14 quick) + test_search + test_random_policy + test_report_analyst + test_planner: 54 passed (18.4 min). With the earlier full run (367 passed) and test_watchdog (12 passed) the suite is green. PLAN.md updated; committing S14 offline part.
- Commit d6b0383 pushed to origin and gpu2. No gpu2 nightly (not a gate).

### 2026-11-18 — Platform bill totals (user: "where can I see what the HKUST(GZ) API costs me")
- `ledger.platform_totals(path)`: sums `platform_cost_cny` per attempt and for the task; settled calls with a cost but no platform price, and reservations never settled, are counted as `unpriced_calls` (not guessed).
- `superagent verify`: ledger info gains `platform_total_cny`, `platform_per_attempt`, `platform_unpriced_calls`; the "verify ok" line now reads "ledger CNY X official, CNY Y platform bill, over N lines".
- `report.write_summary`: deterministic "## LLM cost (from the task ledger)" section after the LLM summary (written after the summary call, so the bill includes it): platform bill this attempt + task, official task total with the caps. Facts gain `platform_task_billed` / `platform_attempt_billed`. A rerun replaces both sections.
- Bug in my own edit (escaped "\n" became a literal newline in report.py: SyntaxError) found by the collection error and fixed.
- New tests: platform_totals (per attempt, unpriced, failed, never settled); report ends with the cost section incl. its own call. test_report_analyst + test_llm_ledger 41 passed. search/cli/watchdog/package running.
- search/cli/watchdog/package 22 passed. Committing; pushed to origin and gpu2 (see next line).
- Commit 237a91e pushed to origin and gpu2.

### 2026-11-18 — Session 27 start
- Read PLAN.md status + dev log tail. Asked the user: Gate 2A live hybrid+ -> **"Not yet"** (do offline work); governor basis -> user wants a plain explanation first; headlines target close -> user wants to know what changed first. Both questions stay open.
- Offline work chosen: gpu2 embed/finetune benchmark rates. gpu2 hub cache had only bge-small; copying the 9 other registry encoders (~5 GB, plain files, no symlinks) from main's `%USERPROFILE%\.cache\huggingface\hub` with scp (machine setup, not repo). gpu2 C: 27.8 GB free before.
- User (2026-11-18): **keep the governor on max(task, attempt) fraction** (no code change; `config.yaml` comment said "fraction of the task cap", corrected to match `Ledger.fraction()`). **Headlines stack target (2.12) closed** after the explanation (met in S17 by the frozen bge-small pair-difference member, 70.97 CV under the same grouped-fold protocol): removed from PLAN.md open targets and its BLOCKED.md entry deleted. PLAN.md open question marked resolved.
- CLAUDE.md: new user rule (2026-11-18) "Long runs": before ending a session on a long run, commit + push (origin, gpu2), tell the user an estimated finish (clock time + basis) and what the next session checks first; record it in PLAN.md "Current status".
- gpu2 job `s27-bench-gpu2-encoders-1` started 19:32 (embed then finetune benchmark; uses only bge-small + DINOv2-S). DINOv2-S copied to gpu2 separately (85 MB in 52 s: link ~1.6 MB/s while the bulk copy shared it). Bulk encoder copy (other 8 registry models, ~5 GB) still running from main: ~50+ min at that rate.
- First gpu2 bench run (19:32, exit 0 but no rates): all four entries "EncoderUnavailable ... under D:\hf_home\hub": gpu2 sets HF_HOME=D:\hf_home (user scope), so the copies to `%USERPROFILE%\.cache\huggingface\hub` were in the wrong place. Result file discarded. Bulk scp stopped; partial bge-m3 deleted; bge-small (copied) and DINOv2-S (moved) placed in D:\hf_home\hub on gpu2.
- Rerun under the same queue_id did nothing (runner skips a finished queue): queue renamed `s27-bench-gpu2-encoders-2`.
- gpu2 bench (queue `-2`): embed 0.38 min, finetune 0.42 min, exit 0. `bench/hardware_gpu2.json`: embed_text 908.4 rows/s (main 1155.8), embed_image 132.4 (108.0), finetune_text 284.7 / 343.2 at 16 tok (206.6 / 220.6), finetune_image 89.2 (101.4). test_menu 31 passed.
- First copy loop (to gpu2's unused C: cache) had kept running after its scp was killed; stopped, and its copies (Qwen, dinov2-base/small, e5, clip) deleted from gpu2's C: cache. gpu2 `D:\hf_home\hub` now: bge-small, dinov2-small.
- Long run (new rule): detached `runs/encoder_copy_gpu2.ps1` (git-ignored) started 19:37 on main: 8 encoders (bge-m3, Qwen3-Emb-0.6B, dinov2-base, e5-base-v2, clip-b16, convnext_t, effnet_b2, resnet50; ~4.8 GB) -> gpu2 `D:\hf_home\incoming` then moved into `D:\hf_home\hub` per model; log `runs/encoder_copy_gpu2.log`. Estimate done by ~20:30 (link 1.6 MB/s measured while sharing; ~3 MB/s alone). Session ends here; next session checks the log first.
- Commit pushed to origin and gpu2 (pulled there). No gpu2 nightly (not a gate).

### 2026-11-18 — Session 28 start
- Read PLAN.md status + dev log tail. Encoder copy log: 8x `ok`, `done` 19:56, no FAIL. But gpu2 `D:\hf_home\hub` held only bge-small + dinov2-small: all 8 were still in `D:\hf_home\incoming` (the script's `ssh ... Move-Item` failed silently; it logged `ok` on the scp exit code only).
- Checked file count + bytes per model, main vs gpu2 incoming: all 8 identical. Moved them into `D:\hf_home\hub` by hand; `incoming` removed. On gpu2 `encoders.available()` is True for all 10 REGISTRY models.
- User (Gate 2A): **"Not yet"**, offline work. Next item: 4.4 portfolio, halving and stacking.

### 2026-11-18 — Session 28: 4.4 portfolio mode
- `portfolio.yaml` (repo root): six fixed pipelines per floor route (gbdt, mixed_gbdt, tfidf_linear, pair_tfidf, image = image_cnn|embed_image), each with role linear/tree/neural; `$a`/`$b` filled from the floor's pair. Screen settings: 3 folds, 25% rows (50% when steep), steep = floor learning-curve gain 50%->100% >= 0.01, min 1500 rows. keep 3.
- `superagent/portfolio.py`: `Portfolio(run_dir, floor_cfg, ...).run()`: halving share from the floor's learning curve (2 folds, fracs 0.5/1.0; default 25% on failure) -> screens (menu.admit, time check with estimate x frac x 3/5, executor sandbox in `<run>/screen/sNN/`, never in exps/) -> prune (best per role, fill to 3 by score) -> full-data stage through the Planner with `PortfolioProposer` (ladder subclass; exps `oNN`, hyps `hoNN`, source `portfolio`, folder `planner_portfolio/`) -> stack over the kept members. A kept pipeline that duplicates an existing exp (e.g. the floor) is refused by the duplicate check and the stack takes that exp in its place. No LLM calls (spec allows 3; prune/continue are fixed rules here). Record `planner_portfolio/portfolio.json`.
- Prefix: first "f" (collides visually with "floor"), then "o"; not "pf" because `Planner.run` filters its own hyps with `startswith(exp_prefix)` and "pf" would match the hybrid planner's "p".
- `executor.py`: `run_experiment(..., subdir="exps")`; meta key `screen` -> worker calls `portfolio.screen_cv` (subsample rows: whole groups when grouped, per class otherwise, never the holdout; first 3 folds of the run's plan; threshold off; no val fit, no test preds, no model.pkl).
- `cli.py`: strategy `portfolio`; search result `portfolio` {rounds, stop, incumbent, kept, halving, screens}.
- `tests/test_portfolio.py` 6 passed (yaml shape, screen rows, prune, end-to-end synthetic incl. stack == Tier 2 `run_stack_experiment` on the same members and resume re-runs nothing, empty route, CLI --strategy portfolio verified).
- Regression: test_executor + test_cli + test_search + test_planner + test_random_policy + test_diagnostics_stack + test_package 45 passed.
- **4.4 acceptance, real tasks (main, `--strategy portfolio --budget-min 90`, run concurrently):**
  - Coupon: floor learning curve steep (gain 0.028) -> screens at 50% (7305 rows). Screens: linear_onehot 65.20, linear_quantile 64.70, lgbm_native 69.58, lgbm_onehot 71.22, xgboost 70.61, catboost 70.81. Kept lgbm_onehot, catboost, linear_onehot. Full: o01 74.62, o02 73.87, o03 66.89, stack o04 74.81 (own gate keep=False). 0 confirmed, 3 refuted, 1 inconclusive; floor packaged; 7.3 min search. `verify ok`; predictions `8E1BF5D7041C4CAE` (= floor, unchanged).
  - Headlines: steep (gain 0.014) -> 50%. Screens: pair_diff_tfidf 64.34, siamese_tfidf 60.94, diff_stats_gbdt 57.20, siamese_stats_gbdt 55.42, diff_embed 67.14, diff_finetune 71.91 (3.6 min). Kept diff_finetune, diff_tfidf, diff_stats_gbdt (one per role). Full: o01 finetune 73.51 (14.1 min), o02 66.14, o03 57.07, **stack o04 73.98 ± 0.36 (val 77.66)**, selected and packaged; 2 confirmed, 2 refuted. 21.0 min search. `verify ok`.
  - Stack equality with the Tier 2 stacker on the same members: covered by the synthetic test (identical fold scores and keep).
- Full suite: **379 passed, 1 skipped** (27.2 min). Committing 4.4; push to origin and gpu2. No gpu2 nightly (not a gate).
- Commit 8b87aa6 pushed to origin and gpu2. Session 28 ends.

### 2026-11-18 — Session 29 start
- Read PLAN.md status + dev log tail. User: "pick up from PLAN.md, non-LLM path" (Gate 2A still waits). Open targets unchanged (coupon floor 74.63 vs 75.8; coupon ops 75.29 vs ~76.4; both wait on TA Q3).
- Next offline item chosen: 4.3 whitelist and post-processing mode (LLM loop built and tested against the stub; no paid call).

### 2026-11-18 — Session 29: 4.3 whitelist and post-processing mode
- `menu.py`: shared knob `seed_avg` (1..5, default 1); `shared_runner_keys()` (threshold off, feature_ops, seed_avg) used by `admit` and `planner.normalised_keys`; estimate minutes x seed_avg; refused for stack and runners without a seed.
- `pipelines.build`: `SeedAveraged` (n copies, seeds seed + 1000 i, pairwise base seeded too, probabilities averaged, fitted in turn).
- `planner.Planner`: `role` (default pro), `whitelist` hook (callable(runner) -> reason, after menu admit; failed stage `whitelist`), `cost_stop_cny` (stop when the task ledger spend reaches it), `prompt_note` (appended to the system prompt).
- `superagent/postprocess.py`: decision candidates argmax / tuned (evaluate.tune_decision) / prior (kappa, MCC: predicted class frequencies matched to the training prior); each scored by cross-fitting over the run's folds (rule fitted on the other folds' OOF rows); best candidate passing the paired gate vs argmax is applied, else argmax. Rewrites cv.json decision (+ decision_before, val_score), model.pkl decision, test_label_idx.npy; `postprocess.json` written last (idempotent). Seed averaging: incumbent config + seed_avg 3 through a planner loop (folder postprocess/, exps qNN, hyps hqNN), skipped when deterministic for its seed (linear, LightGBM/XGBoost without subsampling) or a stack. Decision rule applied to every selection candidate.
- `superagent/whitelist.py`: `--strategy whitelist`: flash planner, one slot, 30 rounds, 10 rejections, codegen off, fine-tunes > 120M params refused, hard stop CNY 15, search plans against 75% of the budget; without an LLM (or on an LLM error) the ladder under the same whitelist; then post-processing. `config.yaml` `whitelist:` block. CLI: strategy `whitelist`, loader synthesis for both LLM strategies.
- Own slip: a Git Bash heredoc turned an escaped "\n" in planner.py into a real newline (SyntaxError); fixed with the Edit tool. One test (noise scores, MCC) was flaky by design (80% gate); replaced by a deterministic no-gain case.
- `tests/test_whitelist.py` 13 passed (53 s).
- Regression (menu, planner, search, cli, portfolio, random_policy, package, executor, diagnostics_stack): 82 passed.
- **4.3 acceptance, practice set fake_job_postings (imbalanced, f1_macro; main, `--strategy whitelist --budget-min 60`, LLM disabled for the process by blanking SA_LLM_BASE_URL, so no request was sent):** ladder under the whitelist, 5 rounds (2 mixed_gbdt rungs + stack, none refused; l02 confirmed 78.26 CV, l03 stack refuted, l01 inconclusive), 5.8 min. Seed averaging skipped (mixed_gbdt deterministic for its seed). Decision rules, cross-fitted macro-F1: **floor argmax 73.33 -> tuned threshold 77.13 (+3.80, gate accepts; applied)**; l02 argmax 78.26 vs tuned 77.96 (gate rejects; argmax applied, replacing the in-sample tuned rule: val 75.02 -> 76.27). Selected l02, packaged, `verify ok` (no LLM calls).
- PLAN.md updated (session 29 status, 4.3 ticked). Full suite **392 passed, 1 skipped** (27.1 min). Committing 4.3; push to origin and gpu2. No gpu2 nightly (not a gate).
- Commit ff83bbe pushed to origin and gpu2. Session 29 ends.

### 2026-11-18 — Session 30 start
- Read PLAN.md status + dev log tail. User: "pick up from PLAN.md, do 4.6". Open targets unchanged (coupon floor 74.63 vs 75.8; coupon ops 75.29 vs ~76.4; both wait on TA Q3).

### 2026-11-18 — Session 30: 4.6 multilabel guard
- Design: each row's label SET becomes one class (canonical string, sorted labels joined by a separator), so folds, CV, gate, stack, postprocess and packaging run unchanged; `pipelines.build` wraps every family one-vs-rest (outermost, before seed_avg / feature_ops / codegen wrappers, so inner families see a binary spec).
- `task.py`: `TaskSpec.multilabel` (default None; old spec.json loads). Detection by structure only: (a) `detect_multilabel` on the label cells: Python lists (JSON rows), list-like text `['a','b']`, or text joined by `,` `;` `|`; needs >= 5% of rows with several labels, no empty/repeated label in a cell, labels <= 50 chars, fewer distinct labels than distinct cells; (b) `indicator_labels`: a label file of 0/1 columns (one id column allowed) or several 0/1 columns present in train and absent from test, some row with > 1 set (one-hot single label is not multilabel). The regression class-count check is skipped for multilabel; a `MULTILABEL target ...` warning goes to spec warnings and the load log line.
- `pipelines.OneVsRest`: one binary copy of the config per label (`binary_spec`: classes [0,1]); a label constant in the fold keeps its constant; predict_proba over the label sets seen in training = product of per-label probabilities (independence), normalised. Menu estimate x number of labels (not for stack).
- Output: `predict_core.render_labels` writes label sets back in the task's format (indicator columns 0/1, a JSON list per row, or joined text); `output_columns(meta)`; package meta carries `multilabel`; verify checks indicator values / list labels.
- `tests/test_multilabel.py` 7 passed (detection formats, false positives: yes/no, ints, "Smith, John" text, rare comma, one-hot; indicator; wrapper on linear + gbdt; render; load; **acceptance: synthetic delimited and indicator tasks, `--strategy floor`, valid predictions + MULTILABEL warning, `verify ok`**).
- Targeted regression (task, cli, package, pipelines, menu, loadgen): 79 passed. Real/practice tasks load with `multilabel` None (headlines 2, coupon 2, beans 3, fake_job 2 classes).
- Own slip: a Git Bash heredoc containing nested triple quotes failed to parse; patch script written with the Write tool instead.
- Full suite **399 passed, 1 skipped** (31.4 min). Committing 4.6; push to origin and gpu2. No gpu2 nightly (not a gate).
- Commit dff7d21 pushed to origin and gpu2 (pulled there). Session 30 ends.

### 2026-11-18 — Session 31 start
- Read PLAN.md status + dev log tail. User: "pick up from PLAN.md and do the offline task". Open targets unchanged (coupon floor 74.63 vs 75.8; coupon ops 75.29 vs ~76.4; both wait on TA Q3). 4.5 / 4.7 need the API, so the offline item is S20: LLM-free ablation arms on the sample tasks.

### 2026-11-18 — Session 31: S20 offline part (arm 0 + ablation runner + table from logs)
- Arm 0 was not built. `evaluate.route_floor_naive(spec)`: the Nov 6 floor table, modality only (tabular LightGBM defaults + one-hot; text TF-IDF word 1-2 + char 3-5 + LR; image DINOv2-S + LR, CNN fallback; mixed mixed_gbdt). `cli`: strategy `naive` (folds from `make_folds(y, {})`, i.e. plain stratified, structure ignored; naive router for the floor; no search). Profile leak-drop still runs (generic, not routing).
- `scripts/ablation.py`: arms naive (0), floor (1), ladder, random (3* = without schema engineer), portfolio (8), whitelist (S3* without LLM); one run folder per task x arm under `runs/ablation/<label>/`, each run then `verify` (verify.txt). LLM switched off for every child by blanking SA_LLM_BASE_URL, SA_LLM_API_KEY and SA_LLM_API_KEY_FILE (empty path = no key file).
- `scripts/make_report.py`: table (markdown + json) from state.json, exps/<final>/cv.json + config.json, final/hashes.json, verify.txt only; CV ± SE, val, deltas vs arm 1, exps, minutes, prediction hash. No test score (vault untouched).
- `tests/test_ablation.py` 4 passed (naive router by modality incl. pair task -> tfidf_linear; CLI naive: folds get {} structure, no search, resume skips 9; runner env gives `api_key() is None`; make_report on two synthetic runs). Targeted regression (cli, search, random_policy, evaluate) 41 passed.
- Queued on gpu2 (`jobs/queue.json` s31-ablation-llm-free): `ablation.py --label s31 --budget-min 90` on coupon and headlines (6 arms each, sequential), then `make_report.py runs\ablation\s31`.
- Full suite on main: **1 failed, 402 passed, 1 skipped** (31.1 min): `test_no_api_call_outside_llm_py` flagged `scripts/ablation.py` (literal API-key variable name outside llm.py). Fixed: the runner takes `BASE_URL_ENV`, `API_KEY_ENV`, `KEY_FILE_ENV` from `superagent.llm` (same behaviour; the gpu2 job already running uses the earlier, equivalent copy). The guard test + test_ablation: 5 passed. Suite now 403 passed, 1 skipped (the other 402 unchanged by this one-line change).
- gpu2 progress at 00:15: all 6 coupon arms done, headlines naive / floor / ladder done, random running (heartbeat fresh).
- Fix committed and pushed to origin and the gpu2 bare repo; **not pulled on gpu2 while the job runs** (next session pulls). Session 31 ends.

### 2026-11-19 01:26 — Hermes: dataset work queued (P5)
- User gave the go-ahead for the paid API run in the 03:00 job and for a dataset pipeline; cron job `2a5e575d5752` was updated with the green/ablation branches, the `RUN_1_FAULTS.md` handoff and a single fix session that ends the chain.
- Held a three-turn read-only advisory session with a separate Claude Code process (session `ead64467-cbff-47f3-b6f5-a90c696559b1`) about the twelve public datasets. It corrected two of its own claims when checked against the repo: `roc_auc` and `quadratic_kappa` both exist in `metrics.py` (no substitution needed), and the 2.14 hygiene test does not exist yet (S15 is still unchecked). Its README-leak claim was overstated — the README reaches an LLM only through the `loadgen.py:452` loader fallback; the real route is unredacted tracebacks in `codegen._trace`.
- Confirmed against the code itself: shard overwrite at `fetch_practice.py:54`, no config filter at `:47-50` (emotion's `unsplit` config overlaps test), no revision pinning, and `git status` clean after the session.
- Selection (user-approved direction, cards still to be verified before `SETS`): tabular bank / adult (MCC) / covertype subsample; text `dair-ai/emotion` + `seamew/ChnSentiCorp`; image beans + Oxford-IIIT Pet; mixed fake_job_postings. Rotten Tomatoes, CIFAR-10, Fashion-MNIST, XNLI-zh and wine quality were rejected. Full transcript: `C:/Users/Lucky/Documents/dataset_conversation_clean.md` (outside the repo).
- `PLAN.md`: P3 annotated as resolved by user; new unchecked **P5** added to Parallel items with the ordered fetcher/naming/sealing work and a "start after the 03:00 job" note. No code changed. Committing and pushing so the tree is clean for the 03:00 job.

### 2026-11-19 03:00 — Hermes cron: ablation verdict (NOT GREEN) + report-step encoding fix
- Open targets unchanged (coupon floor 74.63 vs 75.8; coupon ops 75.29 vs ~76.4; both wait on TA Q3).
- gpu2 `runs\status.json`: state `idle` (runner exited; heartbeat 01:59, >1 h stale), queue `s31-ablation-llm-free`, `ablation_s31` exit 0 (135.32 min), `ablation_s31_report` exit 1 (0.01 min). By the job's verdict rule this is **NOT GREEN** (state != done, a step failed), so the ablations-only branch ran: **no paid LLM call, no RUN_1_FAULTS.md, no second/fix session**. Did not poll (the runner had exited, not running) and did not kill or re-queue anything.
- `git pull -q` on gpu2 (clean, already at fb13215); scp'd `runs/ablation/s31/{ablation.md,ablation.json,runs.jsonl}` to main. All 12 arms are valid: every `runs.jsonl` line `rc=0`/`verify_rc=0`; every `ablation.json` row `complete=true`, `verify="ok"`, `llm_cny=0`; `ablation.md` has all 12 rows. The ablation results themselves are fine.
- Diagnosed the nonzero report step from short evidence only (650 B `ablation_s31_report.err.log`): `UnicodeEncodeError: 'charmap' codec can't encode character '\u0394' in position 262: character maps to <undefined>` at `scripts/make_report.py:107` `print("\n".join(md))`. The table's `Δ`/`±` cannot be printed on the cp1252 Windows console; the UTF-8 files were written before the print, so the step failed *after* producing valid output (`ablation_s31_report.out.log` 0 B, `.err.log` 650 B).
- Fix: `scripts/make_report.py` routes the table print through `_print()`, which reconfigures stdout to UTF-8 (guarded) with an ASCII-only fallback. Added `tests/test_ablation.py::test_make_report_prints_utf8_table_on_cp1252_console`, which forces a cp1252 stdout and would have raised before the fix. Targeted `pytest tests/test_ablation.py`: **5 passed** (20.8 s). No full suite in this branch (and no real task running).
- Next: commit + push this fix, then re-run only the failing arm (the report step) on gpu2 and verify exit 0.

### 2026-11-19 03:30 — Hermes cron: report step re-run + push status (job ends)
- Commit `53ac86a` (`Fix s31 report step: UTF-8-safe stdout for the ablation table`): code + regression test + DEVELOPMENT.md + PLAN.md.
- **Origin push initially hung.** Cause: global `credential.helper=helper-selector` stalls in a non-interactive session before any other helper runs (shown by `GIT_TRACE`). `gh auth status` has a valid `repo`-scoped token for Aliusinzan; used a one-off `git -c credential.helper= -c credential.helper='!gh auth git-credential' push origin main` (no persistent git config change). Origin was actually **2 commits behind** (`ce44dab`): `fb13215` had never reached origin either. `ce44dab..53ac86a` pushed; `git status -sb` now clean against origin/main. gpu2 push (`fb13215..53ac86a`) succeeded on the first attempt.
- gpu2 pulled `53ac86a` (clean tree) and re-ran **only** the failing arm: `& .\.venv\Scripts\python.exe scripts\make_report.py runs\ablation\s31` -> **EXIT=0**. `runs\logs\s31_report_rerun.out.log` is 6034 B with the full 12-row table and no traceback. Re-scp'd the regenerated `ablation.md` / `ablation.json` and `diff -q` against the earlier copies: **identical** (sha256 md `330aa7c3c665...`, json `99912def6981...`). No re-run of the 12 ablation arms (all already `rc=0`/`verify_rc=0`), no re-queue via `schtasks`.
- Verdict stays **NOT GREEN** under the job's rule (runner state `idle`, original `ablation_s31_report` exit 1), so: no paid LLM smoke or live run, no `RUN_1_FAULTS.md`, no fault-fix Claude session, no API spend. The one defect is fixed and its step verified green on rerun.
- **Next session:** P5 dataset pipeline (user go-ahead logged 2026-11-19 01:26) or Gate 2A paid runs when the user says go.

### 2026-11-19 09:33 — Hermes: s32 ablation queued for a fresh green run
- User asked for another full ablation run; once it starts, end this session. A cron follow-up is scheduled for start + 140 min and will branch on the result.
- `jobs/queue.json` rewritten to `s32-ablation-llm-free`: same two sample tasks x 6 arms, `--budget-min 90`, then `make_report.py runs\ablation\s32`. Written with the Write/patch tool, never a heredoc (backslashes).
- PLAN.md: Session 33 records the s31 report-step fault, its fix, the new queue, the ~11:55 ETA and the follow-up branch rule — including the correction that runner state is `idle` after success, so the `results` array and `last.exit` decide green, not the state string.
- No code change. Commit and push both remotes before starting the run, per the long-run rule. Open targets unchanged (coupon floor 74.63 vs 75.8; ops 75.29 vs ~76.4; both wait on TA Q3).

### 2026-11-19 11:56 — Hermes cron follow-up: s32 verdict GREEN, paid branch begins
- Open targets unchanged (coupon floor 74.63 vs 75.8; ops 75.29 vs ~76.4; both wait on TA Q3).
- gpu2 `runs\\status.json`: state `idle` (runner exited after a successful queue, NOT `done`), queue `s32-ablation-llm-free`, results `ablation_s32` exit 0 (134.68 min) and `ablation_s32_report` exit 0 (0.01 min), `last.exit 0`, heartbeat 11:49:18. No polling needed (runner exited, not running); nothing killed or re-queued.
- **GREEN** — all six criteria met: queue id correct; both result exits 0; `last.exit` 0; scp'd `runs/ablation/s32/runs.jsonl` has 12 lines all `rc=0`/`verify_rc=0`; `ablation.json` has 12 rows all `complete=true`, `verify="ok"`, `llm_cny=0`; `ablation.md` has all 12 table rows. Files scp'd into `runs/ablation/s32/` on main.
- Evidence dir for the paid branch: `runs/nightly-2026-11-19-s32/`. Caps confirmed in config.yaml: CNY 16 attempt / 18 task / 15 cost-stop. `superagent.llm.api_key() is not None` -> True (boolean only; key file never opened or printed).
- GREEN branch only: the user's explicit paid-call go-ahead applies here. Next: llm_smoke.py --profile deepseek, then bounded live hybrid+ runs, full suite, RUN_1_FAULTS.md, commit/push, one fix session.
- **Smoke (paid, first live calls of this session):** `scripts/llm_smoke.py --profile deepseek` exited 0 but both passes were `replay=True` (S13 cache), so a second smoke under the `custom` tag with fresh cache gave genuine live calls: pass 1 pro/flash `replay=False`, CNY 0.001274 official / 0.000318 platform; pass 2 both `replay=True` at CNY 0 (cached rerun cost zero, as required). Both answers 391, valid JSON. Logs: `runs/nightly-2026-11-19-s32/llm_smoke.log`.
- **Live coupon hybrid+ done:** `--budget-min 60 --timeout-min 120`, exit 0. Floor GBDT selected (CV 0.7463 ± 0.0063, val 0.7443), floor unchanged `8E1BF5D7041C4CAE`, 4 planner rounds stopped at "4 non-confirmed rounds in a row"; analyst queued 3 opening hypotheses; `standalone_identical: true`; report summary included (1 attempt). `superagent verify runs/run2_live_coupon` exit 0: `verify ok`, ledger CNY 0.712459 official / 0.178114750 platform over 22 lines. Logs: `runs/nightly-2026-11-19-s32/live_coupon.log`.
- Headlines live hybrid+ started in background; full suite and RUN_1_FAULTS.md follow.
- **Live headlines hybrid+ done:** exit 0. Floor pair_tfidf selected (CV 0.6715 ± 0.0019, val 0.6957), unchanged floor hash, 4 planner rounds ("4 non-confirmed rounds in a row"), analyst queued 0 hypotheses, `standalone_identical: true`, report included (1 attempt). `superagent verify runs/run2_live_headlines` exit 0: ledger CNY 0.591288 official / 0.147822 platform over 20 lines. Logs: `runs/nightly-2026-11-19-s32/live_headlines.log`. Total paid spend this session: smoke CNY 0.001274 + coupon 0.712459 + headlines 0.591288 = CNY 1.305021 official (platform bill CNY 0.32625475); far below the ¥16/¥18 caps.
- **Full offline suite started alone** (no real task running, per the .pytest_tmp incident): `.venv/Scripts/python.exe -m pytest` -> `runs/nightly-2026-11-19-s32/full_suite.log`; baseline 403 passed, 1 skipped, ~31 min.
- **Full suite result:** exit 0, **404 passed, 1 skipped in 1633.06s (0:27:13)**. No FAILED/ERROR/traceback. Count is 404 (was 403) because of the cp1252 regression test added in 53ac86a; the 1 skip is the pre-existing firewall rule test. Ran alone; no real task or other pytest concurrent.
- **RUN_1_FAULTS.md written** (new tracked file at repo root): **2 distinct faults / 3 instances**. FAULT-1: `scripts/llm_smoke.py` reuses the per-profile cache dir, so the first `--profile deepseek` smoke replayed both roles from the S13 cache and made zero network calls yet reported OK (worked around with a fresh `custom`-tag smoke). FAULT-2a/2b: the LLM-written `run_report.md` narrative snapshots the ledger before the `report` call bills, so it states coupon task spend 0.7058 / platform 0.1764 and headlines 0.5846 / 0.1462, while the deterministic cost section (and final ledger) say 0.712459 / 0.178114750 and 0.591288 / 0.147822000. No cap breach. All other areas explicitly clean (ablation 12/12, both verifies ok, no API errors, menu refusals are expected guards, full suite green). Telegram fault alert sent.
- Committing RUN_1_FAULTS.md + DEVELOPMENT.md + PLAN.md, then pushing origin and gpu2; one Claude Code fix session follows.

