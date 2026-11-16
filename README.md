# SuperAgent (AIAA 3102)

General algorithm agent for classification tasks.

## Setup (from a clean clone)

```
uv sync --frozen --extra dev        # builds .venv from uv.lock (Python >= 3.11)
```

## Run

```
.venv\Scripts\superagent run <task_dir> --out <run_dir>     # resumable: re-run the same command after a crash
.venv\Scripts\superagent verify <run_dir>
```

Output: `<run_dir>/final/predictions.csv`, `<run_dir>/final/solution/predict.py` (standalone), `<run_dir>/final/run_report.md`.

Clean-clone check (tests + every task in a folder): `powershell -File scripts\clean_clone_check.ps1 -Repo <repo> -Data <tasks dir> -Work <scratch> -Out <summary dir>`.
