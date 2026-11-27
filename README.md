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

## Run

```
.venv\Scripts\superagent run <task_dir> --out <run_dir>     # resumable: re-run the same command after a crash
.venv\Scripts\superagent verify <run_dir>
```

Output: `<run_dir>/final/predictions.csv`, `<run_dir>/final/solution/predict.py` (standalone), `<run_dir>/final/run_report.md`.

Clean-clone check (tests + every task in a folder): `powershell -File scripts\clean_clone_check.ps1 -Repo <repo> -Data <tasks dir> -Work <scratch> -Out <summary dir>`.
