# Unseen-task runbook (DRAFT, s48; team to review before the freeze)

Ground rules (TA 2026-11-17): the unseen task gets **24 hours**, must be completed by the version frozen at Final
Submission (`v1.0`), **no human intervention during execution** (so no manual restart: the watchdog's three
automatic restarts are the only recovery), same resource limits (RMB 20 per task, official Oct 21 prices, DeepSeek
off-peak rows, no cache discount). Run on the **main device alone**; gpu2 stands by with the same tag checked out.

## Allowed vs forbidden

| Allowed: operating the system | Forbidden: developing the solution |
| --- | --- |
| Download, unzip and place the task folder | Editing any code or config other than the paths in the command |
| Start the one command (below), once | Choosing models, features, budget per task, or what to try next |
| Submit `final/predictions.csv` and the logs | Restarting, killing or re-running the agent (TA: no intervention) |
| Read `state.json`, `heartbeat.json`, the ledger | Picking which run to submit by how anything looks |
| Copy the floor's prediction file as insurance | Asking Claude Code, or any AI tool, to look at the task |

## Budget rule (decide before the day, not on it)

`--budget-min` is the only per-run choice, and it follows a fixed rule written here before the task is seen:
**`--budget-min 900`** (15 h; set by the user 2026-11-30, was 600; the released tasks' final runs use 720). Basis: 24 h window minus download/placement (~0.5 h), up to three watchdog restarts that
continue the same clock (`t_start`), select + package + `verify` (~0.5 h), and a large margin for a slow
submission portal. Practice ladders at `--budget-min 90` took 3-20 min on gpu2 (s46), live `hybrid+` runs stopped
on their own in 11-20 min of 60 (s42/s44b), so the budget is a ceiling, not an expected duration. Cost caps
(`config.yaml`: CNY 16 per attempt, CNY 18 per task) apply whatever the time budget. **Team to confirm the number
at the freeze; then it is not changed.**

## Two days before

- [ ] Main device on tag `v1.0`: `git -C C:\superagent describe --tags` prints `v1.0`, `git status` clean.
- [ ] Full test suite green on `v1.0`; fault suite run once on `v1.0` (`python -m faults.suite --mode full`).
- [ ] `python -c "from superagent.llm import api_key; print(api_key() is not None)"` prints `True` (never print the key).
- [ ] One cheap live smoke call (`scripts/llm_smoke.py`), quota checked on the platform page; `prices.yaml` unchanged.
- [ ] >= 100 GB free on `C:`; Windows sleep and automatic restarts for updates off for the window; power plugged in.
- [ ] Encoder weights present offline (`model_cache_status.json` all available); no download needed at run time.
- [ ] Dry rehearsal: a practice set run with the exact command below (`--budget-min 30`), then `verify`.

## Minute 0

1. Download the task. Unzip it to `C:\sa_data\tasks\<unseen>\` (any folder name; the agent never uses names).
2. If the release contains test labels, they go to the vault before anything runs (the agent must never see them).
3. Start the one command from the repo root, with the watchdog armed:

```
cd C:\superagent
.venv\Scripts\superagent run C:\sa_data\tasks\<unseen> --out C:\superagent\runs\unseen --budget-min 900 --watchdog
```

`--watchdog` schedules `superagent watchdog <run>` every 10 minutes: a heartbeat older than 5 minutes means the run
died, and the watchdog restarts the same command (it resumes from `state.json`), at most 3 times, then gives up and
removes its schedule. If the loop cannot continue, selection runs on whatever candidates exist; the floor is the
fallback, so `final/predictions.csv` always exists once the floor finished.

## Minute 20

- [ ] `runs\unseen\exps\floor\` has `cv.json` (floor finished). Note the time.
- [ ] Copy nothing into the run folder; reading is fine.

## While it runs (touch nothing)

- Watch only: `runs\unseen\state.json` (stages and event list), `runs\unseen\heartbeat.json` (age),
  `runs\unseen\hypotheses.jsonl` (planner decisions), the ledger `runs\ledgers\<task>\llm_calls.jsonl`
  (default ledger root `<run_dir>\..\ledgers`; `SA_LEDGER_ROOT` must be unset or point at a fresh folder).
- Spend: `.venv\Scripts\superagent costs runs\unseen` (read-only). The governor switches pro -> flash at 75% and
  stops the planner at 90% of the cap by itself.
- If the run dies, the watchdog restarts it; the operator does nothing. If the watchdog gives up (3 restarts used),
  the operator submits whatever `final/` holds plus the logs and a short note (allowed: reporting, not developing).

## When done

```
.venv\Scripts\superagent verify C:\superagent\runs\unseen
.venv\Scripts\superagent costs C:\superagent\runs\unseen --detail
```

Submit: `runs\unseen\final\predictions.csv`, `runs\unseen\final\solution\` (standalone `predict.py`, model,
preprocessing), and the logs: the run folder minus `data\` and `sealed\` (`state.json` with its event list,
`experiments.jsonl`, `exps\*\` results incl. codegen attempts, `hypotheses.jsonl`, `planner\`, `manifest.json`,
`selection.json`, `final\run_report.md`, `final\hashes.json`) plus the task ledger
`runs\ledgers\<task>\llm_calls.jsonl` (every call, restarts included). **Target: submitted by hour 12**; the rest of the window is slack.

## Open items for the team

- Confirm the `--budget-min` number above at the freeze (and write it into the report).
- Decide whether to rehearse on the course GPU (TA Q8 allows it); the default here is the main device.
- Confirm the submission format the TA announces with the task (column names, file name) is what `predict.py`
  writes; `verify` checks the row count and format the README states.
