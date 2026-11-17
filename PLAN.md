# PLAN.md — build queue (deadline Dec 3, 23:59 Beijing; freeze `v1.0` Nov 30)

Spec for every module (interface, design choices, acceptance test): `docs/SuperAgent — Tiered Build Strategy.md`, sections 4–10.
**Deadline confirmed by the TA (2026-11-17): Dec 3, 2026, 23:59 Beijing time.** Re-planned 2026-11-17 (user): the candidate freeze moves from Nov 27 to **Nov 30, 18:00**; the extra days go to Tier 2B (pretrained-encoder runners, now allowed) and Tier 3 hardening. Submit Dec 3 by 18:00 Beijing (six hours of margin). Time budgets stay flexible (see "Time budget policy").

## Current status (update at the end of every session)

**Open targets (carry forward every session; mention to the user at session start and end):**
- **Coupon floor 75.8% ± 1 (Gate 1): currently 74.63% CV. Come back to this.** Gap is training-data size, not the model (pooled train + val = 75.41%). Waiting on the TA's pooling answer; see `BLOCKED.md` for both unblock paths.
- **Coupon hand-written ops ~76.4% (2.6): currently 75.29% CV** (floor 74.63; pooled train + val 76.02). Same cause and unblock as the coupon floor (TA pooling, or restate as "ops beat the floor"). See `BLOCKED.md`.
- **Headlines stack within 0.5 of 68.7% (2.12): currently 67.53% CV** (floor 67.15; word + char + hand members; gate keeps the floor). The 68.7 predates grouped folds. User decision: restate relative to the floor, or let Tier 2B members close it. See `BLOCKED.md`.

**Open questions (raise with the user at session start; carry forward until resolved):**
- **Pro and Flash model choice (user, needed by Nov 21 morning for Tier 2A).** Course rule: any Qwen or DeepSeek model released on or before 2026-10-21, any provider or local, priced at official list prices as of that date. Plan defines roles only (`config.yaml` `pro: null`, `flash: null`). Offered: look up candidates with release dates and Oct 21 prices from the official pricing pages, then fill `prices.yaml`.
- **TA Q7, partly answered.** RMB 20 applies per evaluation task in the final report; whether development and ablation runs count is open.
- **Governor threshold basis (user, raised 2026-11-17, S9).** Pro→Flash at 75% and planner stop at 90% currently use the larger of task fraction (spent / ¥17) and attempt fraction (spent / ¥12), so one attempt near its ¥12 cap triggers them even with task budget left. Alternative: task fraction only, as `config.yaml` describes. Confirm or change (`Ledger.fraction()` in `superagent/ledger.py`).
- **TA Q3 (pooling), Q4 (LLM annotation of test inputs), Q6 rest (quota), Q8 (course GPU):** unanswered. Q3 still blocks the coupon open targets (`BLOCKED.md`).

**TA answers received 2026-11-17 (email from the TA, Chengwei; general rule restated: model, algorithm, validation and settings must be chosen by the agent from the task, data and feedback, never hard-coded per task or dataset):**
- **Q9 deadline:** Dec 3, 2026, 23:59 Beijing time.
- **Q1 pretrained encoders: allowed.** General-purpose pretrained encoders such as BGE, DeBERTa, DINOv2 and CLIP may be used for downstream classification. Unblocks P4 and the S16 neural runners (2.5). TabPFN (a pretrained classifier, not an encoder) was not named; treat as unconfirmed.
- **Q5 human restart: no.** The unseen task must be completed without human intervention; clarifications go to all groups. So the watchdog's three automatic retries are the only crash recovery (spec section "Recovery is the program's job"); the operator's "on a crash" step is not allowed.
- **Validation split (new):** no guaranteed split type for the unseen task; the agent chooses from the data. Matches the current structure-driven fold choice (grouped vs stratified in `folds.py`).
- **Threshold (new):** thresholds may be tuned on train/val/OOF predictions, never the test set, and must be fixed before test evaluation. Matches the current design (threshold chosen on OOF, packaged with the model).
- **Runtime (new):** 24 hours for the unseen task, no separate runtime limit; existing resource constraints (RMB 20 per task) still apply.
- Q2 answered earlier (pricing; see `prices.yaml`).

**Decided 2026-11-17 (user):** later freeze (calendar below); time budget kept flexible:

**Time budget policy (flexible, not a fixed number).** The wall-clock budget is a run-time choice, never baked into the plan or keyed to a task:
- `config.yaml` `t_budget_min: 240` stays as the default for development and test runs only.
- Every other run passes `--budget-min` chosen for that run: practice and ablation runs as the calendar allows; final released-task runs and the unseen task set on the day.
- Ceiling for the unseen task: the TA's 24 h window minus margin for download, select, package and `verify` (and up to three watchdog restarts, which continue the same clock from `t_start`). Cost caps (RMB 20 per task; ¥17 task / ¥12 attempt in `config.yaml`) apply whatever the time budget.
- Code keeps the budget a parameter: the planner's 80% stop line, the ladder and the menu's time check all scale with `--budget-min`; nothing may assume 240.

**As of 2026-11-17, session 16:** 3.1 executor limits done (from S18). `superagent/sandbox.py`: every experiment worker runs in a Windows Job Object (committed-memory cap = `config.yaml` `executor.mem_cap_frac` 0.75 of RAM, 23.9 GB on main; kill-on-close; timeout terminates the whole job incl. orphaned grandchildren; peak memory reported), on a private interpreter copy `.venv/sandbox/sa_sandbox_python.exe` (made automatically), with cwd = its experiment folder, no secrets in its env, HF offline, dead proxies, and an in-process network guard (`superagent/sandbox_site/sitecustomize.py`, non-loopback refused in the worker and all its Python children). RAM exhaustion = `failed:memory` (not retried). Firewall layer: `scripts/sandbox_firewall.ps1` (admin, once per machine) blocks outbound for the interpreter copy; **not installed yet** (needs the user). Linux: process-group kill, no cap. Acceptance: 40 GB allocation stopped, socket/DNS/child socket refused, no stray processes after a timeout (test); headlines/coupon ladder runs hashes unchanged + verify ok; beans GPU floor CV 89.84, verify ok. **265 tests pass, 1 skipped (firewall test until the rule exists).**

**Session 15:** S19 done (4.1 + 4.2). `superagent run --strategy random` (`superagent/random_policy.py`): family uniform over the families admissible for the task (stack once two experiments finished), knobs uniform over fixed per-family grids, pairwise sides from structure, seeded by (seed, round) so resume repeats; planner's round limit (`planner.MAX_ROUNDS` 30) and time budget, no 4-in-a-row stop; own folder `planner_random/`, exps `r..`, hypotheses `hr..`; same gate and selection. 4.2: `--no-diagnostics` / `config.yaml` `planner.diagnostics` (kept on resume). Also: `state._replace` retries `os.replace` on a Windows PermissionError (~2.5 s; it killed the first coupon run at folds). Acceptance: headlines 30 rounds, all refuted/inconclusive, floor `8E27FF4BCD179009`; coupon 30 rounds, stack 75.09 confirmed, floor shipped (within 1 SE), `8E1BF5D7041C4CAE`; both `verify ok`; 4.2 prompts carry no diagnostics block (test). **261 tests pass.**

**Session 14:** S14a done (3.7 full verify + 3.5 watchdog, from S17; S17 now complete with 3.6 from S13a). `superagent verify` runs every check and reports all problems: input manifest, `final/hashes.json` (written by `package`), packaged exp = selected exp, rows/IDs/labels, standalone predict.py, task ledger (sum per attempt, both caps, duplicate lines, double billing, orphans; path from the search result `llm.ledger`), duplicate experiments.jsonl lines. `superagent/watchdog.py`: heartbeat thread (`heartbeat.json`, 30 s), run lock, `watch.json` restart command, `superagent watchdog <run>` = one check (finished / alive / restarted / gave_up after 3), `superagent run --watchdog` schedules it every 10 min (schtasks or crontab; removed at finish). Planner rounds are resumable mid-experiment without new LLM calls (`inflight.json`); close/experiment lines idempotent. Acceptance: CLI killed during a planner experiment -> watchdog restart -> only `search` re-ran, no duplicate ledger lines, verify ok (test); real headlines ladder run killed during l02 -> `superagent watchdog` restart -> finished, `8E27FF4BCD179009`, verify ok. **254 tests pass.** Note: scheduled restarts get a fresh environment, so `SA_LLM_API_KEY` / base URL must be user environment variables (setx) for the watchdog to restart an LLM run.

**Session 13:** S13a done (offline part of S13 + 3.6). `superagent run` stages now end `floor -> search -> select -> package`; `--strategy hybrid+|ladder|floor` (default config), `--budget-min`. hybrid+ builds the LLM client via `cli.build_llm` (needs config models, prices.yaml entries, base URL/key env; ledger + cache in `$SA_LEDGER_ROOT or <run>/../ledgers/<task folder>`); no client or any LLM error -> the no-LLM default ladder (`superagent/ladder.py`, rungs per floor route + a stack, through the same planner/gate) continues from the incumbent. `superagent/selection.py`: floor + gate-confirmed candidates, `pick_final`, holdout guard (works for stacks). Floor packaged if search/select/package of the pick fails. 3.6 acceptance passes offline (stub answering 401 -> valid submission). Sample tasks with no API: coupon stack 75.13 confirmed but floor shipped (within 1 SE); headlines all rungs refuted; both hashes unchanged, verify ok. **243 tests pass.**

**Session 12:** S12 done. `superagent/planner.py`: `Planner(run_dir, llm, incumbent="floor", t_budget_min=, max_rounds=, diagnostics=True)` `.run()`; two independent `pro` calls per round (T 0.7, slots A/B), `Proposal` schema, every proposal through `menu.admit` + duplicate check (raw and menu-normalised keys) + time check, pick by predicted gain per minute, rest queued (max 3); `hypotheses.jsonl` open/close (confirmed / refuted / inconclusive by `paired_gate`); stop rules (2 stops, 4 non-confirmed in a row, 80% time, governor, max_rounds); resume from `planner/rounds.jsonl`. Acceptance: scripted synthetic run logs confirmed + refuted (test); coupon scripted run (`scripts/s12_acceptance.py`): ordinals 74.87 inconclusive, strong-L2 linear refuted. **236 tests pass.**

**Session 11:** S11 done. `superagent/features.py`: typed ops `cross`, `ordinal_map`, `entity_key` (+ count), `entity_rate` (inner-OOF on training rows), `match_lookup` (now `{key, table: {key value: column}, order?}`), all fitted in-fold via `FeaturedModel` (any gbdt / mixed_gbdt / linear config with `feature_ops`; `pipelines.build` wraps it). Menu: ops on tabular families/columns only; entity ops refused when < 50% of val rows have an entity seen in train (`admit(..., data=(train, val))` or read from run_dir/data); entity ops take up to 16 columns. `structure.py`: `ordinal` (levels that each carry a number -> order), `nested_chains` (merged nested binaries + all-ones constants), noise floor on conflicting duplicates; in the profile digest. Acceptance: coupon 8 ordinals, 3-column distance chain, 43 conflicting groups (pass); hand ops 75.29 vs ~76.4 (open target, BLOCKED.md). **228 tests pass.**

**Session 10:** S10 done. `superagent/diagnostics.py` (`diagnose_experiment(run_dir, exp_id, learning=)` -> exps/<id>/diagnostics.json; `digest(d)` = planner text block: per-class, confusions, calibration, gaps, learning curve, noise floor, weak slices from categorical / numeric / length / pair-similarity / entity-frequency dimensions). `superagent/stack.py` (menu family `stack` with `members`, optional `incumbent`; `run_experiment` runs it in-process; writes a normal, packageable experiment; `cv.json["keep"]` = gate verdict). New runner options: `pairwise.text_repr: stats` (hand-feature model), `tfidf_linear.word_ngrams: null`. Packaged solutions no longer vendor `llm.py`. Acceptance: headlines near-duplicate slice weak (56.0 vs 67.2), coupon per-type accuracy (Restaurant(20-50) weak); stack 67.53 vs target 68.2 (open target). **189 tests pass.**

**Session 9:** S9 done. `superagent/llm.py` (the only API client: roles pro/flash, lazy client from `SA_LLM_BASE_URL`/`SA_LLM_API_KEY`, sha256(role, model, messages) response cache with provenance, retries with back-off, JSON + Pydantic with one flash repair then `skipped`) and `superagent/ledger.py` (task ledger `llm_calls.jsonl` across attempts, Decimal costs to nine decimals, reserve-before-call as a `pending` line, ¥17 task / ¥12 attempt caps, governor on max(task, attempt) fraction: pro→flash at 75%, planner stop at 90%; `log_local` for embedding tokens; `experiments.jsonl`). Not wired into a run yet (S12 planner owns it). Needs `prices.yaml` filled once Pro/Flash are chosen. **168 tests pass.**

**Session 8:** S8 done (commit 8cb63c4). Runners: `linear` (one-hot never scaled; l1 via liblinear for binary), `gbdt` backends XGBoost and CatBoost on CPU and GPU behind `GBDTCore`, generic `pairwise` (difference / siamese / cross over tfidf_linear, linear, gbdt). Menu admits all of them. GBDT time estimates rebuilt from three benchmark fits per backend x device (per-tree overhead, numeric, categorical) plus the profile's column kinds and text lengths; `admit(..., profile=)`. Acceptance: ten runners, five folds each, all within estimate (`scripts/s8_acceptance.py`). Floors byte-identical. **146 tests pass.** gpu2 benchmark rerun for the new keys (`bench/hardware_gpu2.json`).

**Session 7:** S7 done. `evaluate.py` has the full selection rule: `paired_gate` (80% one-sided paired t, direction from the metric), `pick_final` (simplest within one SE), `holdout_scores` + `holdout_check` (2-SE overfit guard, falls back to the floor only if the floor does at least as well on the holdout), `final_fit_rows`; `threshold: off` built. Not wired into a loop yet (the planner, S12, calls it). **93 tests pass.**

**Session 6:** S6 done (commit bb2470a). `bench/hardware_main.json` (RTX 3070 16 GB, guard 13.42 GB) and `bench/hardware_gpu2.json` (RTX 3060, guard 9.48 GB); `superagent/menu.py` `admit()` gates every config (schema, switches, data fit, built, hardware guard; refusals in `<run_dir>/menu_refusals.jsonl`). **68 tests pass.** Write `jobs/queue.json` with the Write tool, never a Git Bash heredoc (it eats backslashes).

**Session 5 (kept for reference):**
- Tier 0 done except: `prices.yaml` (needs the API platform's model list), the TA questions (user), and the 8 practice + 4 reserved datasets (user's choice; reserved archive needs the user's password).
- Tier 1 done (1.2–1.13). **Gate 1 passed except the coupon target**; tagged `v0.1-floor`.
  - Kill/resume through the CLI works (fixed: the executor worker used to survive a killed CLI as an orphan).
  - Clean clone (`uv sync --frozen`, tests, `run` + `verify` on both tasks) passes on main and gpu2; predictions byte-identical across devices. Re-run on gpu2: `scripts/clean_clone_check.ps1` (queue `gate1-clean-clone-1`).
  - Practice sets for Gate 1 (`scripts/fetch_practice.py`, main: `C:\sa_data\practice\`): `beans_leaf_disease` (image, `image_hist` CV 63.4) and `fake_job_postings` (mixed, macro-F1 `mixed_gbdt` CV 73.3). Valid output, `verify ok`.
- Image floor (1.8) done in session 5: `image_cnn` from scratch, beans CV 89.84 (was 63.43 with `image_hist`), test 92.97; image predictions keyed by file name. **41 tests pass.** DINOv2-S floor waits on the TA.
- Session 5 also: practice sets on gpu2 + `scripts/nightly.ps1` (first run all green); **Linux clean clone on Colab L4 passes** (41 tests, 4 tasks `verify ok`, sample-task predictions byte-identical to Windows). Calendar item "clean-clone check on Linux" done.
- Floors: headlines `pair_tfidf` CV 67.15% (passes). Coupon tuned one-hot LightGBM CV 74.63%, short of 74.8; waiting on TA → `BLOCKED.md`.

**Next session:** if the user has given the Pro/Flash choice + API base URL/key: **S13 rest** (fill `prices.yaml`, set `config.yaml` `llm.models`, live smoke test per role through `llm.py`, cached rerun costs zero, one live hybrid+ run on a sample task). If not: continue offline with **P4** (DINOv2-S image floor, `embed_*` runners; encoders now allowed; random policy picks them up via `GRIDS` once built). Also, whenever they arrive: the TA's pooling answer (→ `pool_val`, item P1).

**Verified runs (latest per platform; a row is replaced only by a newer verified run):**

| Platform | Date, commit | Environment | Tests | Tasks: run + `verify` | Prediction SHA-256 (first 16) |
|---|---|---|---|---|---|
| Main (Windows 11, RTX 3070) | 2026-11-16, fe5af1d | Python 3.14, torch 2.11 cu128 | 41 passed | headlines, coupon, beans, fake_job ok | headlines `8E27FF4BCD179009`, coupon `8E1BF5D7041C4CAE` |
| gpu2 (Windows, RTX 3060), clean clone via `scripts/nightly.ps1` | 2026-11-16 23:18, cb90527 | `uv sync --frozen` | passed (1.6 min) | all four ok, every step exit 0 | sample tasks identical to main |
| **Colab L4 (Linux), clean clone via `scripts/colab_clean_clone.py`** | **2026-11-16 23:25, 6a438de** | Linux, NVIDIA L4, torch 2.11 cu128, `uv sync --frozen` | **41 passed, 0 skipped** | headlines CV 67.15, coupon CV 74.63, beans CV 90.29 / val 92.48, fake_job macro-F1 CV 72.96 / val 75.46: all `verify ok` | headlines `8E27FF4BCD179009`, coupon `8E1BF5D7041C4CAE`: **identical to Windows** |

Colab notes: GPU-trained `image_cnn` and `mixed_gbdt` differ slightly across OS (expected for GPU training; `mixed_gbdt` Windows 73.33 vs Linux 72.96, not chased). Run cost 0.27 CU; balance 399.73 CU; session stopped. Summary: `runs/colab_clean_clone/summary.json` (git-ignored).

**Rented GPU = Google Colab Pro (added 2026-11-16):** `colab` CLI 0.8.0 in WSL, 400 compute units, **L4 only** (user rule). Use in the "Rented GPU" column of the calendar: Linux clean-clone check, later fine-tune benchmarks and ablation arms. Usage rules in `CLAUDE.md`. Colab is an external service: never send the vault or the API key there.

**Waiting on the user:** API base URL, model names and quota (needed by Nov 21 morning for Tier 2A); run `scripts/sandbox_firewall.ps1` once in an elevated PowerShell on main and on gpu2 (3.1 firewall layer; the in-process guard covers until then); the remaining TA answers (Q3 pooling, Q4, Q6 quota, Q7 rest, Q8); the user's Claude plan tier and weekly reset day; the 8 practice + 4 reserved dataset choice (or approval of the two picked for Gate 1).

## Calendar

| Dates | Main device builds | gpu2 (RTX 3060) | Rented GPU | Gate / tag |
|---|---|---|---|---|
Re-planned 2026-11-17 for the Dec 3 deadline (was: freeze Nov 27, submit Nov 29). Done so far: Tier 0, Tier 1 (`v0.1-floor`), Track A, 3.5–3.7.

| Dates | Main device builds | gpu2 (RTX 3060) | Rented GPU (Colab L4) | Gate / tag |
|---|---|---|---|---|
| Nov 16–17 | Tier 0, Tier 1, Track A, 3.5–3.7 (done) | Clean-clone check at Gate 1 | Linux clean clone (done) | Gate 1 → `v0.1-floor` (done) |
| Nov 18–21 | Offline until the API arrives: 4.1 random policy + 4.2 no-diagnostics, 3.1 executor limits; then Tier 2A (S13 rest, S14) (**API key needed by Nov 21 morning**) | Floor regression on practice sets | — | Gate 2A → `v0.2a` (Nov 22) |
| Nov 22–26 | Tier 2B: S15 schema + prompt hygiene, S16 task-parser cross-check + **pretrained-encoder runners** (P4: DINOv2-S image floor, `embed_*`, `finetune_*` if confirmed) | `hybrid+` loop on practice sets | Encoder / fine-tune benchmarks | Gate 2 → `v0.2` (Nov 26) |
| Nov 27–29 | Tier 3 rest: fault suite fixes, 3.2 codegen (after 3.1), 4.4 portfolio if time | Fault suite; early ablation arms from tags | Early ablation arms (LLM-free), practice sets | Gate 3 → `v0.3` (Nov 29) |
| Nov 30 | Fixes from the fault suite only, then **candidate freeze `v1.0` (Nov 30, 18:00)**; tables/figures scripts | Final released-task runs from `v1.0` start that evening | Ablations (5 arms), reserved sets once | Gate 4 |
| Dec 1 | Tables/figures from finished runs; report draft | Final released-task runs (budget per run, see policy) | Finishing evidence | — |
| Dec 2 | Report, slides, AI usage statement, unseen-task runbook | Standby / finishing evidence | Finishing evidence | Gates 5, 6 |
| Dec 3 | README check on a clean clone; **submit by 18:00 Beijing** (deadline 23:59) | | | Submission freeze |

Stop lines: Gate 2A not passed by Nov 24 → skip 2B (encoder runners become P4-only if time), go to Tier 3. Gate 2 not passed by Nov 27 → Tier 3 essentials only (executor limits, fault cases 7–10, 12). **Freeze on Nov 30 at 18:00 regardless.**
Evidence runs must start from tags before the freeze (gpu2 + rented GPU from Nov 27) so only the final released-task runs and the ablation rerun depend on `v1.0`. Their `--budget-min` is set per run so they finish by Dec 2 morning.

## Work queue (Claude sessions, from session 6)

How to use this queue: each session takes the next unchecked item (one or two modules), builds it with its acceptance test, logs every step in `DEVELOPMENT.md`, commits, pushes to origin and gpu2, ticks the box here and updates "Current status". An item marked **[API]** needs the API base URL, the Pro/Flash model choice and a filled `prices.yaml`; until those exist, skip to the next item without the mark. An item marked **[TA]** waits on a TA answer. Module specs: `docs/SuperAgent — Tiered Build Strategy.md`, sections 5–10 (read only the module's row).

The plan is built around the LLM as the planner (`hybrid+`): Track A builds everything the LLM will drive, tested offline with a stub LLM, so that once the API details arrive Track B only connects the planner, the analyst and the reporter.

Done before the queue: Tier 0 (except `prices.yaml`, the 8 + 4 dataset choice, TA answers) and Tier 1 modules 1.2–1.13, Gate 1 (`v0.1-floor`, coupon exception), Linux clean clone (Colab L4), gpu2 practice sets and regression script.

### Track A — no API needed (done Nov 16–17)

- [x] **S6. 1.1 hardware benchmark + 2.4 `menu.py`.** (session 6: done) `bench/day1_benchmark.py` writes `bench/hardware.json` (usable VRAM, RAM, CPU threads, one timed fit per family) on main and on gpu2 (queue job). `menu.py`: Pydantic-typed configs for every family on the menu, shared knobs (class weights, imbalance, threshold tuning, feature ops, seed), `pairwise` wrapper modes, hardware guard = benchmark VRAM minus 1.5 GB. Accept: an invalid config is rejected before any compute; an over-limit config is refused and the refusal logged.
- [x] **S7. 2.11 `evaluate.py`, full.** (session 7: done) Paired-fold acceptance gate (mean paired difference in the metric's better direction, 80% one-sided t-interval excludes zero), simplest-within-1-SE final pick (linear → gbdt → embed → finetune → stack), holdout check with fallback to the floor if it drops by more than 2 SE, refit on all allowed labelled data. Accept: synthetic leaderboard tests for every branch, including the overfit guard and log loss (lower is better).
- [x] **S8. 2.5 Tier 2A runners.** (Done 2026-11-17, 8cb63c4.) `linear` family; `gbdt` backends XGBoost (GPU) and CatBoost next to LightGBM; `pairwise` wrapper (difference, siamese, cross modes as configs over existing families). All meet the runner contract. Accept: each completes five folds on one practice set within its benchmark estimate.
- [x] **S9. 2.1 `llm.py` + 2.2 `ledger.py` and governor, offline.** The only API client (OpenAI-compatible, base URL and key from the environment), retries with back-off, response cache keyed by hash(role, model, messages) with provenance (replays are logged as replays), JSON-only output validated by Pydantic with one repair retry then `skip`. Ledger: `llm_calls.jsonl`, `experiments.jsonl`, cost = tokens × price from `prices.yaml`, reserve-before-call (prompt + `max_tokens`), ¥17 task cap / ¥12 attempt cap, Pro→Flash at 75%, planner stop at 90%. Tests use a local stub server and a test price file. Accept: repo grep finds no API call outside `llm.py`; replay makes zero requests; cost exact to nine decimals; a call that would cross the cap raises before sending.
- [x] **S10. 2.9 `diagnostics.py` + 2.12 `stack.py`.** (Done 2026-11-17; diagnostics acceptance passes; stack score target missed, see `BLOCKED.md`.) Diagnostics: per-class recall/F1, top confusions, train-to-val gap, learning curve (25/50/100%), calibration, slices (categorical value, numeric/length quantile, pair similarity, entity frequency), noise-floor share. Stacker: nested OOF, logistic regression on logits, drop members correlating > 0.98, kept only if it passes the S7 gate. Accept: headlines shows the near-duplicate slice; coupon shows per-coupon-type accuracy; stack of word, char and hand models within 0.5 of 68.7 on headlines.
- [x] **S11. 2.6 `features.py` + 2.7 remaining detectors.** Typed ops `cross`, `ordinal_map`, `entity_key`, `entity_rate`, `match_lookup`, all fitted in-fold; entity ops only when val entities are seen in train. Detectors: ordinal categories, nested binaries, conflicting duplicates. Accept: hand-written ops on coupon reproduce ~76.4 (LightGBM) as a test of the ops (never used for routing); coupon shows 8 ordinal-looking columns, the 3 distance binaries merged, 43 conflicting groups.
- [x] **S12 (planner skeleton, still offline).** (session 12: done) 2.10 `planner.py` against the stub LLM. Round loop: compressed state (profile, structure, top-5 leaderboard, last 3 attempts, failed configs, budget left), two proposals per round with evidence and predicted gain, pick by expected gain per minute, `hypotheses.jsonl` closed as confirmed / refuted / inconclusive by the S7 gate, stop rules (two `stop`s, four rejections in a row, 80% time, 90% cost). Accept with the stub: a scripted run logs one accepted and one rejected hypothesis end to end.

### Track B — the LLM in the loop **[API]** (target Nov 21–22)

- [x] **S13a (offline part of S13 + 3.6).** (session 13: done) `superagent run` -> search (LLM planner or no-LLM default ladder) -> final selection (`pick_final` + holdout guard) -> package; floor fallback at every step; invalid key -> valid submission (stub test). 3.6 is done except the live-API check.
- [ ] **S13. Connect the API (rest).** Wiring done in S13a. Fill `prices.yaml` (model IDs, release dates ≤ 2026-10-21, official Oct 21 prices, DeepSeek off-peak, source URLs). Live smoke test of `llm.py` through the ledger. Wire `superagent run` to the planner (`strategy: hybrid+`); floor stays the fallback. Accept: one live call per role logged with tokens and cost; a cached rerun costs zero.
- [ ] **S14. 2.13 analyst call + `report.py`; Gate 2A.** One Pro call turns profile + structure into opening hypotheses; one Flash call writes `run_report.md` using only numbers from the logs. Then `hybrid+` on both sample tasks unattended (main + gpu2). Gate 2A: ≥ 1 accepted and ≥ 1 rejected hypothesis per task, ledger tests pass → tag `v0.2a`. **Stop line: Gate 2A not passed by Nov 24 → skip Track C, go to Track D.**

### Track C — Tier 2B (target Nov 22–26)

- [ ] **S15. 2.8 `schema.py` (S7) + 2.14 prompt hygiene tests** **[API]**. Accept: K7 (coupon-to-venue lookup proposed in ≥ 2 of 3 runs); a grep of prompt templates and outgoing messages finds no task or dataset names.
- [ ] **S16. 2.3 LLM task-parser cross-check** **[API]**; **2.5 neural runners** (TA allowed pretrained encoders, 2026-11-17). Gate 2 (spec section 6) → tag `v0.2`.

### Track D — Tier 3 hardening (3.1 offline from Nov 18; rest Nov 27–29)

- [x] **S17. 3.6 LLM resilience + 3.7 full verify + 3.5 watchdog.** (Done early: 3.6 in S13a, 3.7 + 3.5 in S14a.) Invalid key → valid submission via the no-LLM ladder; verify sums the ledger and re-checks hashes; watchdog restarts a dead run at most three times with no duplicate ledger lines.
- [ ] **S18. Fault suite on gpu2 (cases 7–10, 12 first), then 3.1 executor limits (**done session 16**; firewall rule pending admin install); 3.2 codegen only after 3.1 passes.** Gate 3: fault cases pass, both sample tasks three times unattended, practice sets valid, K2 recorded → tag `v0.3`.

### Track E — Tier 4 minimum, freeze, evidence, deliverables (4.1/4.2 offline from Nov 18; freeze Nov 30; deliverables Dec 1–3)

- [x] **S19. 4.1 random-policy mode + 4.2 planner-without-diagnostics flag.** Done 2026-11-17 (session 15): `--strategy random` (`superagent/random_policy.py`), `--no-diagnostics` / `config.yaml` `planner.diagnostics`. Offline, can go before the API arrives. Both run both sample tasks to a valid file. **Freeze `v1.0` on Nov 30 at 18:00 regardless** (4.3–4.7 not built by then are reported as "not built", with the reason).
- [ ] **S20. Evidence (Tier 5).** Ablation arms 0, 1, 3, 6, 8 (if built) from tags. LLM-free arms (floor, random policy) and fine-tune benchmarks can run on **Colab L4** (`scripts/colab_clean_clone.py` pattern: git bundle + data in 20 MB parts); LLM arms run only on main/gpu2 because the API key never goes to Colab. Final released-task runs from `v1.0` on gpu2, `--budget-min` chosen per run (time budget policy).
- [ ] **S21. Deliverables (Tier 6).** Report, slides, AI usage statement, README check on a clean clone, unseen-task runbook (states the unseen-task `--budget-min` rule: within the 24 h window, no human intervention, `--watchdog` on), mock Q&A. Submit Dec 3 by 18:00 Beijing (deadline 23:59).

### Parallel items (do when unblocked, in whichever session is running)

- [ ] **P1 [TA pooling].** `pool_val` in `make_folds` (val joins the fold pool and the final refit); rerun coupon (expect ~75.4) and close the open target. If the TA says no: restate the Gate 1 coupon target as "within 1 point of 75.8 trained on train only" (74.88 passes), per `BLOCKED.md`.
- [x] **P2 dropped (user, 2026-11-16).** No scheduled nightly task and no `nightly.ps1` after every module. Run it on gpu2 only at a gate or tag (`v0.2a`, `v0.2`, `v0.3`, `v1.0`) or before a large run that depends on the clean clone.
- [ ] **P3 [user].** Choose the 8 practice + 4 reserved datasets (Gate 3 needs all 8); add them to `scripts/fetch_practice.py`.
- [ ] **P4 [TA Q1: allowed, 2026-11-17].** Pretrained encoders are allowed, so: DINOv2-S image floor, `embed_*` families on (config flags). The question asked about frozen encoders as feature extractors; the answer ("general-purpose pretrained encoders ... for downstream classification") reads as covering fine-tuning too, but that is not explicit: `finetune_*` and its benchmarks on gpu2 / Colab L4 after a one-line confirmation, or treat as allowed (user call).

### Machines

- **Main (RTX 3070):** builds and tests every module.
- **gpu2 (RTX 3060):** `scripts/nightly.ps1` only at gates/tags (user rule, 2026-11-16), not after every module; `hybrid+` runs from S14; fault suite from S18.
- **Colab (L4 only):** Linux clean clone at each tag (`v0.2a`, `v0.2`, `v0.3`, `v1.0`); LLM-free evidence arms and fine-tune benchmarks. Never the vault, never the API key. Always `colab stop` after downloading results.
