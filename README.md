# SuperAgent: an autonomous general algorithm agent for classification (AIAA 3102)

SuperAgent takes **one unseen classification task folder** (tabular, text, image or mixed), and with no human in the
loop analyses it, designs a validation scheme, builds a deterministic baseline, searches for better models with an
LLM planner under a statistical gate, picks the final model by rule, and packages valid `predictions.csv` plus a
standalone predictor. One command, resumable after a crash, every decision logged.

- **Frozen version:** git tag [`v1.0`](../../tree/v1.0). Every reported number comes from `v1.0` runs.
- **LLM:** DeepSeek-V4-Pro / DeepSeek-V4.1-Flash through one client (`superagent/llm.py`), every call priced in a
  ledger at the official off-peak rate; course cap CNY 20 per task.
- **Final results:** [`results/`](results/) (logs, ledgers, predictions, solutions of the two released tasks).

## Results (final `v1.0` runs, rented RTX 4090, 2026-12-01/02)

| Task | Modality | Final model | CV accuracy (5-fold) | Holdout | Floor CV | Experiments / hypotheses | LLM cost (official) | Test accuracy |
|---|---|---|---|---|---|---|---|---|
| [in_vehicle_coupon_recommendation](results/in_vehicle_coupon_recommendation/) | tabular, 21 categorical | `p61` stack | **0.7704 ± 0.0040** | 0.7803 | 0.7551 | 188 / 185 | CNY 12.56 (372 calls) | see [`results/`](results/README.md) |
| [headlines_ctr_clean](results/headlines_ctr_clean/) | text pairs (A/B headlines) | `p65` stack of 8 (incl. DeBERTa-v3-large + e5-large-v2 pair fine-tunes) | **0.7769 ± 0.0032** | 0.7773 | 0.6817 | 91 / 90 | CNY 7.06 (183 calls) | see [`results/`](results/README.md) |

Both runs: `hybrid+` strategy, 720-minute budget, watchdog on, `superagent verify` OK, standalone predictor
reproduced the predictions exactly, official-tokenizer token recount (K4) within 0.08 % of the API usage. Test labels
are read once, after the model lock, by `scripts/score_test.py` (see [`results/README.md`](results/README.md)).

## How it works

```
load -> parse_check -> structure -> profile -> seal -> folds -> floor -> search (hybrid+) -> select -> package -> verify
```

| Stage | What it does | Record in the run folder |
|---|---|---|
| `load` / `parse_check` | built-in reader (LLM loader synthesis if it fails); Flash cross-checks the README's metric, target and columns, rules win | `spec.json`, `parse_check.json` |
| `structure` / `profile` | pairs, groups, entity keys, parallel inputs; leaks, imbalance, text length | `structure.json`, `profile.json` |
| `seal` | test features only, SHA-256 manifest re-checked at the end | `manifest.json` |
| `folds` | grouped or stratified folds chosen from the data structure; val pooled into train | `folds.json` |
| `floor` | structure-routed deterministic baseline (GBDT for tables, pair TF-IDF for text pairs, DINOv2 for images, ...) | `exps/floor/` |
| `search` (`hybrid+`) | schema engineer (LLM feature ops), backends stage, heavy stage (probe -> LLM proposer + devil's advocate -> large fine-tunes), analyst + planner rounds with codegen, stacker; LLM-free ladder on API outage | `hypotheses.jsonl`, `experiments.jsonl`, `planner*/`, `schema/`, `codegen/`, `menu_refusals.jsonl` |
| `select` | paired gate, simplest model within one SE of the best, holdout overfit guard with floor fallback | `selection.json` |
| `package` / `verify` | standalone `solution/predict.py` + model, SHA-256 of every submission file, report | `final/`, `final/hashes.json`, `final/run_report.md` |

Design principles: no routing by task, dataset or file names (only data structure and the profile); every LLM
proposal is a hypothesis judged by the paired statistical gate on the run's own folds; a cost governor (Pro -> Flash,
planner stop) keeps each task under the cap; generated code runs in a sandbox (memory cap, network guard).
Full design: [`docs/design/`](docs/design/).

## Repository layout

```
superagent/            the agent (Python package; entry point `superagent run`)
tests/                 pytest suite (634 passed / 7 skipped on v1.0 code)
faults/                fault-injection suite (14 cases, e.g. 2M x 200 table, 5,000-token documents, corrupt images, API outage, key revoked, process killed, GPU OOM)
scripts/               acceptance checks, ablation, K-checks, weights setup, scoring and result collection
bench/                 hardware benchmark (per-machine rates and VRAM guard)
jobs/                  job queue + configs for the second GPU machine
config.yaml            frozen run configuration (strategy hybrid+, budgets, gates)
prices.yaml            official LLM prices used by the ledger
portfolio.yaml         fixed pipelines per route for the portfolio ablation arm
results/               final v1.0 runs of the two released tasks (see results/README.md)
final_deliverables/    mirror of the submission staging folder (manifest, ablation, evidence, report kit)
docs/
  course/              assignment requirements, grading rubric, TA correspondence
  design/              architecture & build plan, tiered build strategy, design decisions
  deliverables/        presentation decks + build scripts, mock Q&A, report outline, AI usage statement, unseen-task runbook
  project_log/         PLAN (work queue), DEVELOPMENT (full dev log), TRACKER (LLM spend), BLOCKED, RUN_1_FAULTS
```

## Setup (from a clean clone)

```
uv sync --frozen --extra dev        # builds .venv from uv.lock (Python >= 3.11)
```

Pretrained encoder weights need no manual step: the run's `weights` stage downloads the ones the task's route
uses (Hugging Face, hf-mirror, then ModelScope; capped at 15 min / 10 % of the budget; logged in
`<run_dir>/weights.json`). Experiments themselves run offline. For a machine without internet during the run,
cache every menu model beforehand with `uv run python scripts/setup_weights.py` (then `--verify`).

## LLM API key

Copy `api_key.example.txt` to `api_key.txt` in the repo root and paste your key on the marked line (the file also
sets the endpoint, `SA_LLM_BASE_URL`, and an optional LLM-only proxy, `SA_LLM_PROXY`). `api_key.txt` is gitignored
and never packaged. Environment variables `SA_LLM_API_KEY` / `SA_LLM_BASE_URL` / `SA_LLM_PROXY` override the file;
`~/.superagent/api_key.txt` is used when the repo has no `api_key.txt`. Without a key the run still completes:
the search falls back to the LLM-free default ladder.

## Run

Linux / macOS:

```
.venv/bin/superagent run <task_dir> --out <run_dir>         # resumable: re-run the same command after a crash
.venv/bin/superagent verify <run_dir>
```

Windows:

```
.venv\Scripts\superagent run <task_dir> --out <run_dir>
.venv\Scripts\superagent verify <run_dir>
```

(`uv run superagent ...` works on both.) Useful options: `--budget-min N` (wall-clock budget, default 240),
`--watchdog` (automatic restart via cron / Task Scheduler), `--strategy ladder` (LLM-free search). On a machine with
no `bench/hardware.json` for its GPU, the first run benchmarks the machine before its clock starts.
Operating the unseen task on a rented GPU instance: `docs/deliverables/unseen_task_runbook.md`.

Output: `<run_dir>/final/predictions.csv`, `<run_dir>/final/solution/predict.py` (standalone), `<run_dir>/final/run_report.md`.

The final runs used exactly: `superagent run <task_dir> --out <run_dir> --strategy hybrid+ --budget-min 720 --watchdog`,
then `superagent verify <run_dir>` and `superagent costs <runs_dir> --detail` (chain script:
[`results/final_chain.sh`](results/final_chain.sh)).

Clean-clone check (tests + every task in a folder): `powershell -File scripts\clean_clone_check.ps1 -Repo <repo> -Data <tasks dir> -Work <scratch> -Out <summary dir>`.

## Evidence and reproducibility

- Per-call LLM ledgers and cost summaries: `results/<task>/logs/ledger/`, `results/<task>/logs/costs.txt`.
- Token recount with the official tokenizers (K4): `results/<task>/logs/k4_recount/` (`scripts/k4_recount.py`).
- Ablation (LLM-free arms on v1.0 code): `final_deliverables/ablation/`; fault suite 14/14 and pytest:
  `final_deliverables/evidence/`.
- Development history, decisions and every intermediate run: `docs/project_log/DEVELOPMENT.md`, `docs/project_log/PLAN.md`.
