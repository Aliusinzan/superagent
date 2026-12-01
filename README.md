# SuperAgent (AIAA 3102)

General algorithm agent for classification tasks.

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

Clean-clone check (tests + every task in a folder): `powershell -File scripts\clean_clone_check.ps1 -Repo <repo> -Data <tasks dir> -Work <scratch> -Out <summary dir>`.
