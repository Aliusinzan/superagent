# CLAUDE.md — project rules for Claude Code

Project: AIAA 3102 General Algorithm SuperAgent. Spec: `docs/SuperAgent — Tiered Build Strategy.md`. Work queue: `PLAN.md`.

## Starting a session (conserve usage)
- Read the "Current status" section at the top of `PLAN.md`, and only the **last ~60 lines** of `DEVELOPMENT.md` (`tail -60`). Never read the whole log.
- Read only the code files the next module touches. The full spec in `docs/` is for looking up one module's row, not for reading end to end.
- One or two modules per session. When they are committed, update "Current status" in `PLAN.md`, commit, and tell the user to start a fresh session.
- **Stop only at module boundaries.** Never end a session mid-module. If the session is getting long, finish and commit the current module first, then stop. Do not start a new module that cannot be finished in the same session.

## Always
- **Log every step in `DEVELOPMENT.md`** (append a timestamped entry after every change, however small: code, config, machine setup, test results, failures, decisions). Do this before moving on.
- One module per commit, with its tests passing. A red test suite blocks the next module.
- **Push after every module.** Once a module's commit is in (tests green, dev log updated), run `git push origin main` and `git push gpu2 main`. Log the push in `DEVELOPMENT.md`.
- **Open targets stay at the top.** `PLAN.md` "Current status" starts with an "Open targets" block (e.g. the coupon 75.8% gap). Every session mentions these to the user at the start and at the end, and carries the block forward unchanged until the target is met or formally restated.
- If a module's acceptance test fails three times, write a note in `BLOCKED.md` and move to the next module.
- Use `pathlib` and `encoding="utf-8"` everywhere. Guard every script that may spawn workers with `if __name__ == "__main__":`.
- Code must run on Python >= 3.11 (the venv is 3.14). No 3.12+ only syntax.
- Any LLM API call goes through `superagent/llm.py`. Nothing else may import `openai` or post HTTP requests.

## Never
- **Never open, list or read `C:\sa_vault\`.** It holds test labels. Only the scorer reads it, after the model lock.
- Never use task names, dataset names or file names to choose behaviour. Routing comes from data structure and the profile only.
- Never read a whole training log. Read `runs/status.json` and `runs/<run>/summary.json`; on failure read the last 30 lines of the job log.
- Never commit secrets. The API key is read from the environment variable `SA_LLM_API_KEY`.

## Data
- Task data (label-free test features): `C:\sa_data\tasks\<task>\` on the main device, `D:\sa_data\tasks\<task>\` on gpu2.

## Second device (`gpu2`, RTX 3060, PowerShell 5.1: use `;` not `&&`)
Repo at `D:\superagent`; it pulls from the bare repo `D:\sa_git\superagent.git` on the same machine, which the main device pushes to (`git push gpu2 main`).

```
# queue and start (edit jobs/queue.json, commit, then)
git push gpu2 main
ssh gpu2 "Set-Location D:\superagent; git pull -q; schtasks /run /tn sa_job"

# check (one short read)
ssh gpu2 "Get-Content D:\superagent\runs\status.json"

# fetch a small result file
scp gpu2:D:/superagent/runs/<run>/summary.json .

# stop everything
ssh gpu2 "schtasks /end /tn sa_job"
```

Job logs: `D:\superagent\runs\logs\<job>.out.log` / `.err.log`. Read only the tail on failure.

## Polling
Poll `status.json` every 30–60 minutes at most, and only when the result changes what to build next. A heartbeat older than 5 minutes means the runner is dead.
