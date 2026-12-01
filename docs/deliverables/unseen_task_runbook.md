# Unseen-task runbook (`v1.0`)

Written for **any rented GPU instance running Linux** (cloud or hourly-rental box reached over ssh). Nothing here
depends on a particular machine: paths are relative to the operator's home, and the agent benchmarks an unknown
machine by itself. A Windows host works too (notes at the end).

Ground rules (TA 2026-11-17): the unseen task gets **24 hours**, must be completed by the version frozen at Final
Submission (`v1.0`), **no human intervention during execution** (no manual restart: the watchdog's three automatic
restarts are the only recovery), same resource limits (RMB 20 per task, official 2026-10-21 prices, DeepSeek
off-peak, no cache discount). One run, on one machine; a second machine may stand by with the same tag.

## Allowed vs forbidden

| Allowed: operating the system | Forbidden: developing the solution |
| --- | --- |
| Rent/prepare the instance, download and place the task folder | Editing any code or config other than the paths in the command |
| Start the one command (below), once | Choosing models, features, budget per task, or what to try next |
| Submit `final/predictions.csv` and the logs | Restarting, killing or re-running the agent (TA: no intervention) |
| Read `state.json`, `heartbeat.json`, the ledger, `costs` | Picking which run to submit by how anything looks |
| Keep the instance alive (billing, power, network) | Asking Claude Code, or any AI tool, to look at the task |

## Budget rule (fixed before the task is seen)

`--budget-min 900` (15 h). Basis: 24 h window minus download/placement (~0.5 h), up to three watchdog restarts that
continue the same clock, select + package + `verify` (~0.5 h), and margin for the submission portal. The budget is
a ceiling: the search stops earlier when it runs out of confirmed ideas. Cost caps in `config.yaml` (CNY 16 per
attempt, CNY 18 per task; pro -> flash at 75 %) apply whatever the time budget. Not changed on the day.

## Instance requirements

| Need | Minimum | Check |
| --- | --- | --- |
| OS | Linux x86-64 with a shell and `git` | `uname -a` |
| GPU | NVIDIA, >= 12 GB VRAM recommended (the large text fine-tunes need ~10-12 GB; smaller GPUs get smaller rungs, decided by the agent from its own benchmark) | `nvidia-smi` |
| Disk | >= 60 GB free (venv ~8 GB, encoder weights ~18 GB, run folder ~2-5 GB) | `df -h ~` |
| RAM | >= 16 GB | `free -g` |
| Python | `uv` installs it (needs >= 3.11) | `uv --version` |
| Scheduler | a running `cron` (the watchdog uses `crontab`); some container images ship without one | `pgrep cron` |
| Session | `tmux` or `screen`, so the run survives the ssh session | `tmux -V` |
| Network | PyPI + Hugging Face (or a mirror) during setup; the LLM endpoint during the run | see below |

Rental tips: pick an instance whose billing will not stop inside the 24 h window (top up credit first; some
providers stop the instance at zero balance), and one whose disk survives a restart.

## The day before (setup; allowed, nothing task-specific)

```
git clone <repo-url> ~/superagent && cd ~/superagent
git checkout v1.0 && git describe --tags            # prints v1.0; `git status` clean
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing; then reopen the shell
uv sync --frozen --extra dev                        # builds .venv from uv.lock
cp api_key.example.txt api_key.txt                  # paste the key on the marked line; never print or commit it
```

If the instance cannot reach GitHub, bring the repo as a bundle (`git bundle create sa.bundle --all` on a machine
that can, copy it over, `git clone sa.bundle ~/superagent`). If Hugging Face is blocked, set
`export HF_ENDPOINT=https://hf-mirror.com` in the shell profile; the weights stage also falls back to ModelScope.

Checks, in order:

- [ ] `.venv/bin/python -c "from superagent.llm import api_key; print(api_key() is not None)"` prints `True`.
- [ ] `.venv/bin/python scripts/llm_smoke.py`: one cheap live call answers. If the endpoint is only reachable
      through a VPN or proxy, set it up now and put the proxy in `SA_LLM_PROXY` (LLM traffic only).
- [ ] `.venv/bin/python scripts/setup_weights.py` then `--verify`: every menu encoder cached, so the run downloads
      nothing.
- [ ] `nvidia-smi` shows the GPU; `pgrep cron` finds the scheduler; `df -h ~` has the space above.
- [ ] Dry rehearsal on a practice task with the exact command below and `--budget-min 30`, then `verify`. The first
      run on a new machine benchmarks it (~1-10 min, not counted against the budget) and writes
      `bench/hardware.json`; the real run then reuses it.
- [ ] Optional: full test suite `.venv/bin/python -m pytest -q` green on this machine.

## Minute 0

1. Download the task and unzip it to `~/sa_data/tasks/<unseen>/` (any folder name: the agent never routes on names).
2. If the release contains test labels, move them out of the task folder before anything runs (the agent must never
   see them).
3. In a `tmux` session, from the repo root, start the one command with the watchdog armed:

```
tmux new -s unseen
cd ~/superagent
.venv/bin/superagent run ~/sa_data/tasks/<unseen> --out ~/superagent/runs/unseen --budget-min 900 --watchdog
```

Detach with `Ctrl-b d`; the run continues. Proxy or endpoint variables (`SA_LLM_BASE_URL`, `SA_LLM_PROXY`) set in the
shell are recorded by the run and passed to any watchdog restart.

`--watchdog` adds a crontab line that runs `superagent watchdog <run>` every 10 minutes: a heartbeat older than 5
minutes means the run died, and the watchdog restarts the same command (it resumes from `state.json`), at most 3
times, then gives up and removes its line. If the loop cannot continue, selection runs on whatever candidates exist;
the floor is the fallback, so `final/predictions.csv` always exists once the floor finished.

## Minute 20

- [ ] `runs/unseen/exps/floor/cv.json` exists (floor finished). Note the time.
- [ ] `crontab -l` shows the watchdog line.

## While it runs (touch nothing)

- Watch only: `runs/unseen/state.json` (stages, event list), `runs/unseen/heartbeat.json` (age),
  `runs/unseen/hypotheses.jsonl` (planner decisions), the ledger `runs/ledgers/<task>/llm_calls.jsonl`.
  `SA_LEDGER_ROOT` must be unset (default `<run_dir>/../ledgers`) or point at a fresh folder.
- Spend: `.venv/bin/superagent costs runs/unseen` (read-only). The governor switches pro -> flash at 75 % of the
  cap and stops the planner on its own.
- **If the run dies**, the watchdog restarts it; the operator does nothing. If the watchdog gives up (3 restarts
  used), the operator submits whatever `final/` holds plus the logs and a short note (reporting, not developing).
- **If the LLM endpoint becomes unreachable** (API outage, VPN/proxy session dropped): the agent keeps working on the
  LLM-free ladder, retries the planner every 5 minutes, and after max(30 min, 10 % of the budget) with the ladder
  exhausted it stops waiting and the ladder result stands (`llm.gave_up` in `state.json`). The run stays valid and
  complete without any action. The operator does not touch the agent. Restoring the network link itself (an
  instance-level VPN or proxy login) is operating the machine, not the agent; record the time in the submission
  note if it was done.
- **If the instance itself stops** (credit, provider maintenance): restart the instance; cron restarts the run from
  its `state.json` on the same clock. Note it in the submission.

## When done

```
.venv/bin/superagent verify ~/superagent/runs/unseen
.venv/bin/superagent costs ~/superagent/runs/unseen --detail
crontab -l                                   # the watchdog line is gone
```

Submit: `runs/unseen/final/predictions.csv`, `runs/unseen/final/solution/` (standalone `predict.py`, model,
preprocessing), and the logs: the run folder minus `data/` and `sealed/` (`state.json` with its event list,
`experiments.jsonl`, `exps/*/` results incl. codegen attempts, `hypotheses.jsonl`, `planner/`, `manifest.json`,
`selection.json`, `final/run_report.md`, `final/hashes.json`) plus the task ledger
`runs/ledgers/<task>/llm_calls.jsonl` (every call, restarts included). Copy them off the instance before releasing
it (`scp`/`rsync`; or `tar czf unseen_logs.tgz --exclude=data --exclude=sealed runs/unseen runs/ledgers`).
**Target: submitted by hour 16**; the rest of the window is slack.

## Windows host (if used instead)

Same steps with `.venv\Scripts\superagent`, paths like `C:\sa_data\tasks\<unseen>`, `--watchdog` uses Task
Scheduler (`schtasks`) instead of cron; turn sleep and automatic update restarts off for the window.

## Open items for the team

- Confirm the submission format the TA announces with the task (column names, file name) is what `predict.py`
  writes; `verify` checks the row count and format the README states.
