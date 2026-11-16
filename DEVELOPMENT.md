# Development Log

Running log of every step taken while building the SuperAgent: what was done, why, and what was found.
New entries go at the bottom. Updated after every change, however small.

Format: `### YYYY-MM-DD HH:MM — title`, then what was done, the outcome, and any decisions made.

---

## 2026-11-16 — Tier 0: setup and decisions

### 2026-11-16 19:20 — Read the planning documents
- Read `docs/AIAA3102 - Final Project - Full Assignment Requirements.md`, `docs/SuperAgent — Architecture & Build Plan.md` (Nov 6) and `docs/SuperAgent — Tiered Build Strategy.md` (Nov 16).
- Read the two sample task READMEs:
  - Task A (headlines): pairwise text, which of two headlines had higher CTR; train 8,301 / val 940 / test 3,232; metric accuracy.
  - Task B (coupon): 21 categorical columns in `.npy` object arrays, binary accept/decline; train 8,117 / val 2,030 / test 2,537; metric accuracy.
- Assessment given to the user: Tiers 0–3 achievable; Tier 4 mostly will not be built; Tier 5 ablation matrix should be cut to 5 arms.

### 2026-11-16 19:25 — Machine inventory
| | Main device | Second device (`gpu2`, 10.4.134.60) |
|---|---|---|
| GPU | RTX 3070, **16 GB reported** (modified card; standard is 8 GB; real usable figure to come from the benchmark) | RTX 3060 12 GB, ~1.5 GB used at idle |
| CPU threads / RAM | 12 / 32 GB | 16 / 16 GB |
| Disk free | C: ~398 GB | C: 30 GB (too small), **D: 426 GB** |
| Python | 3.14.10 (+ uv-managed 3.15.2) | 3.14.10 |
| Tools | git 2.56.1, uv 0.13.7, no `gh` | git 2.56.0, uv 0.13.1 |
- SSH from main to `gpu2` works key-based, no prompt.
- Decision: on `gpu2` the repo and data go on **D:** (`D:\superagent`, `D:\sa_data`) because C: has only 30 GB free.

### 2026-11-16 19:35 — Decision: Python 3.14, not 3.11
- The course does not specify a Python version. The plan's 3.11 was a conservative guess about wheel availability.
- Checked with `uv pip compile` for Windows x86_64, binary wheels only: every core package resolves on 3.14 with the same versions as 3.12 (torch 2.15.0 cu128, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, scikit-learn 1.9.1, transformers 5.23.0, numpy 2.5.5, pyarrow 26.0.1).
- Decision: use 3.14 on both devices, lock exact versions with uv; code stays compatible with `>=3.11` (no 3.12+ only syntax) and the README says so.

### 2026-11-16 19:40 — Test-label vault
- The user moved the test files to `C:\sa_vault\` (`C_test.npy`, `test.csv`, `y_test.npy`). The project folder no longer holds test labels.
- Deadline update from the user: submission may be **Nov 29 or 30** (not Dec 3). The schedule in `PLAN.md` is compressed to match.

### 2026-11-16 19:43 — Built the label-free data folder `C:\sa_data\tasks\`
- `headlines_ctr_clean/`: README, train.csv, val.csv copied; `test.csv` written by a script that reads the vault copy and keeps only `headline_A`, `headline_B` (label column dropped). The script printed only column names and the row count (3,232); no label values were viewed.
- `in_vehicle_coupon_recommendation/`: README, info.json, C_train/C_val/y_train/y_val copied; `C_test.npy` copied from the vault (features only, no labels).
- Shape check of the `.npy` files deferred until the venv exists (system Python has no numpy).

### 2026-11-16 19:45 — Repo created at `C:\superagent`
- `git init -b main`, `pyproject.toml` (deps: numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, catboost, pyarrow, pydantic, pyyaml, openai, psutil, pillow, torch + torchvision from the PyTorch cu128 index, transformers, timm, sentence-transformers, huggingface_hub; dev: pytest).
- Package skeleton: `superagent/__init__.py`, placeholder `superagent/cli.py`; folders `tests/`, `jobs/`, `bench/`, `scripts/`.
- `uv python pin 3.14`; `uv sync --extra dev` started in the background (large torch download).
- Copied the three planning documents into `docs/`.

### 2026-11-16 19:50 — Started this log
- The user asked for `DEVELOPMENT.md` to be updated on every change, with every step logged. The rule is also written into `CLAUDE.md`.
