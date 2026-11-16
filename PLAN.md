# PLAN.md — build queue (compressed for a Nov 29 deadline)

Spec for every module (interface, design choices, acceptance test): `docs/SuperAgent — Tiered Build Strategy.md`, sections 4–10.
The deadline moved from Dec 3 to **Nov 29 or 30**. This plan assumes **Nov 29, submit by 18:00**. If it turns out to be Nov 30, the extra day goes to evidence and the report, not to new features.

## Current status (update at the end of every session)

**Open targets (carry forward every session; mention to the user at session start and end):**
- **Coupon floor 75.8% ± 1 (Gate 1): currently 74.63% CV. Come back to this.** Gap is training-data size, not the model (pooled train + val = 75.41%). Waiting on the TA's pooling answer; see `BLOCKED.md` for both unblock paths.

**Open questions (raise with the user at session start; carry forward until resolved):**
- **Pro and Flash model choice (user, needed by Nov 20 for Tier 2A).** Course rule: any Qwen or DeepSeek model released on or before 2026-10-21, any provider or local, priced at official list prices as of that date. Plan defines roles only (`config.yaml` `pro: null`, `flash: null`). Offered: look up candidates with release dates and Oct 21 prices from the official pricing pages, then fill `prices.yaml`.
- **TA Q1, possibly stricter now.** "SuperAgents may only use Qwen or DeepSeek models" may cover every model, not just the LLM; that reading excludes DINOv2, DeBERTa, CLIP, TabPFN (Qwen3-Embedding stays allowed). Ask the TA. Pretrained families stay off until answered.
- **TA Q7, partly answered.** RMB 20 applies per evaluation task in the final report; whether development and ablation runs count is open.
- **TA Q3 (pooling), Q4 (LLM annotation of test inputs), Q5 (human restart), Q6 rest (quota), Q8 (course GPU), Q9 (exact deadline):** unanswered. Q2 answered (pricing; see `prices.yaml`).

**As of 2026-11-16, session 5:**
- Tier 0 done except: `prices.yaml` (needs the API platform's model list), the TA questions (user), and the 8 practice + 4 reserved datasets (user's choice; reserved archive needs the user's password).
- Tier 1 done (1.2–1.13). **Gate 1 passed except the coupon target**; tagged `v0.1-floor`. **40 tests pass.**
  - Kill/resume through the CLI works (fixed: the executor worker used to survive a killed CLI as an orphan).
  - Clean clone (`uv sync --frozen`, tests, `run` + `verify` on both tasks) passes on main and gpu2; predictions byte-identical across devices. Re-run on gpu2: `scripts/clean_clone_check.ps1` (queue `gate1-clean-clone-1`).
  - Practice sets for Gate 1 (`scripts/fetch_practice.py`, main: `C:\sa_data\practice\`): `beans_leaf_disease` (image, `image_hist` CV 63.4) and `fake_job_postings` (mixed, macro-F1 `mixed_gbdt` CV 73.3). Valid output, `verify ok`.
- Image floor (1.8) done in session 5: `image_cnn` from scratch, beans CV 89.84 (was 63.43 with `image_hist`), test 92.97; image predictions keyed by file name. **41 tests pass.** DINOv2-S floor waits on the TA.
- Session 5 also: practice sets on gpu2 + `scripts/nightly.ps1` (first run all green); **Linux clean clone on Colab L4 passes** (41 tests, 4 tasks `verify ok`, sample-task predictions byte-identical to Windows). Calendar item "clean-clone check on Linux" done.
- Floors: headlines `pair_tfidf` CV 67.15% (passes). Coupon tuned one-hot LightGBM CV 74.63%, short of 74.8; waiting on TA → `BLOCKED.md`.

**Next session, in order:**
1. Register the gpu2 nightly task once the user approves: `schtasks /create /f /tn sa_nightly /sc daily /st 02:00 /it /tr "powershell -NoProfile -ExecutionPolicy Bypass -File D:\superagent\scripts\nightly.ps1"` (script and first run done, all green).
2. If the TA allows pooling: implement `pool_val` in `make_folds` (val joins the fold pool) and rerun coupon (expect ~75.4).
3. Then Tier 2A (needs the API base URL, model names and quota).

**Rented GPU = Google Colab Pro (added 2026-11-16):** `colab` CLI 0.8.0 in WSL, 400 compute units, **L4 only** (user rule). Use in the "Rented GPU" column of the calendar: Linux clean-clone check, later fine-tune benchmarks and ablation arms. Usage rules in `CLAUDE.md`. Colab is an external service: never send the vault or the API key there.

**Waiting on the user:** API base URL, model names and quota (needed by Nov 20 for Tier 2A); TA answers; the user's Claude plan tier and weekly reset day; the 8 practice + 4 reserved dataset choice (or approval of the two picked for Gate 1).

## Calendar

| Dates | Main device builds | gpu2 (RTX 3060) | Rented GPU | Gate / tag |
|---|---|---|---|---|
| Nov 16 | Tier 0 | Job runner tested | Access, if available | Gate 0 |
| Nov 17–19 | Tier 1 | Unit tests + both sample tasks nightly | Clean-clone check on Linux once available | Gate 1 → `v0.1-floor` (Nov 19) |
| Nov 20–21 | Tier 2A (**API key needed by Nov 20 morning**) | Floor regression on practice sets | — | Gate 2A → `v0.2a` (Nov 21) |
| Nov 22–24 | Tier 2B priority subset | Loop on practice sets | Fine-tune benchmarks (if encoders allowed) | Gate 2 → `v0.2` (Nov 24) |
| Nov 25–26 | Tier 3 essentials + codegen + random-policy and no-diagnostics modes (+ 4.4 portfolio if time) | Fault suite nightly; early ablation arms from tags | Early ablation arms, practice sets | Gate 3 → `v0.3` (Nov 26) |
| Nov 27 | Fixes from the fault suite only, then **candidate freeze `v1.0` (Nov 27 noon)**; afternoon: tables/figures scripts | Final released-task runs from `v1.0` | Ablations (5 arms), reserved sets once | Gate 4 |
| Nov 28 | Report (one day), slides, README check on a clean clone | Standby / finishing evidence | Finishing evidence | Gates 5, 6 |
| Nov 29 | Submit by 18:00 | | | Submission freeze |

Stop lines: Gate 1 not passed by Nov 20 → Tier 2 becomes menu + planner + gate + ledger only. Gate 2A not passed by Nov 23 → skip 2B, go to Tier 3 essentials. Freeze on Nov 27 noon regardless.
Evidence runs must start from tags before the freeze (gpu2 + rented GPU from Nov 25) so only the final released-task runs and the ablation rerun depend on `v1.0`.

## Tier 0 — setup
- [x] Data folder with label-free test features (`C:\sa_data\tasks`)
- [x] Test labels in `C:\sa_vault` (done by the user)
- [ ] Repo, venv (Python 3.14 via uv), lockfile, `requirements.txt`
- [ ] `CLAUDE.md`, `PLAN.md`, `BLOCKED.md`, `config.yaml`, `prices.yaml`
- [ ] Job runner (`jobs/run_job.ps1`, `jobs/queue.json`), scheduled task `sa_job` on gpu2
- [ ] gpu2: repo + venv on D:, data copied, two-job dummy queue finishes (Gate 0)
- [ ] `scripts/setup_weights.py`: cache model weights through a mirror; load test with network off
- [ ] `prices.yaml` filled with official prices as of 2026-10-21 + source URL (needs the platform's model list)
- [ ] TA questions sent (user)

## Tier 1 — runnable baseline (essential) → Gate 1
- [ ] 1.1 `bench/day1_benchmark.py` → `hardware.json` on both devices
- [x] 1.2 `task.py` TaskSpec + readers (CSV/TSV/Parquet/JSONL/npy/npz/image folders/zip), README rule parser
- [x] 1.3 Metric registry, matches scikit-learn
- [x] 1.4 `seal.py` simple: sealed test features + `manifest.json` hashes
- [x] 1.5 `profile.py`
- [x] 1.6 `structure.py`, first five detectors
- [x] 1.7 `folds.py` split-mirroring + holdout + data-split contract test
- [ ] 1.8 `floor/` tabular, text, pair, image (non-pretrained fallback first), mixed
- [ ] 1.9 `executor.py` basic: subprocess, timeout, OOM retry
- [ ] 1.10 `evaluate.py` basic: fold scores, SE, OOF threshold tuning, fold-leakage test
- [x] 1.11 `state.py` atomic state + resume
- [ ] 1.12 `package.py` predictions + standalone `solution/predict.py`, byte-identical check
- [ ] 1.13 `cli.py`: `superagent run`, `superagent verify`
- Gate 1: both tasks end-to-end from a clean clone; CV within 1 point of 67.8% (A) and 75.8% (B); kill-and-resume works; tests pass on both devices; tag `v0.1-floor`

## Tier 2A — minimum autonomous core (essential) → Gate 2A
- [ ] 2.1 `llm.py` (only API client, cache, retries)
- [ ] 2.2 `ledger.py` + governor (¥17 per task, ¥12 per attempt)
- [ ] 2.4 `menu.py`
- [ ] 2.5 runners: gbdt, linear, tfidf_linear, pairwise wrapper
- [ ] 2.10 `planner.py` with leaderboard feedback, `hypotheses.jsonl`
- [ ] 2.11 `evaluate.py` full: paired-fold gate, 1-SE pick, holdout guard
- [ ] 2.13 analyst call + `report.py`
- Gate 2A: both tasks unattended with ≥1 accepted and ≥1 rejected hypothesis; ledger tests pass; tag `v0.2a`

## Tier 2B — priority order (next)
- [ ] 2.9 diagnostics and slices
- [ ] 2.6 feature ops
- [ ] 2.8 schema engineer (K7)
- [ ] 2.12 stacker
- [ ] 2.14 prompt hygiene tests
- [ ] 2.3 LLM task-parser cross-check
- [ ] 2.7 remaining structure detectors
- [ ] 2.5 neural runners (only if the TA allows pretrained encoders)

## Tier 3 — hardening
Essential: 3.5 watchdog, 3.6 LLM resilience, 3.7 full verify, fault cases 7–10 and 12.
Next: 3.1 executor limits, 3.2 codegen (only after 3.1 passes), fault cases 1–6, 11, 13, 14, 3.3 loader synthesis.
Optional: 3.4 hardened seal (separate account).

## Tier 4 — only these two, before the freeze
- [ ] 4.1 random-policy mode (ablation arm 3)
- [ ] 4.2 planner without diagnostics (ablation arm 4)
Not built under the Nov 29 deadline unless time remains: 4.3 whitelist mode, 4.4 portfolio, 4.5 knowledge injection, 4.6 multilabel guard, 4.7 tree search. Reported as "not built" with the reason.

## Tier 5 — evidence (5 ablation arms: 0, 1, 3, 6, 8 if built)
## Tier 6 — deliverables (report, slides, AI usage statement, README, runbook, mock Q&A)
