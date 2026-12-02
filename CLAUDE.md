# CLAUDE.md — project rules for Claude Code

Project: AIAA 3102 General Algorithm SuperAgent. Spec: `docs/design/SuperAgent — Tiered Build Strategy.md`. Work queue: `docs/project_log/PLAN.md`.

## Grading rubric (40 pts; verbatim copy `docs/course/Final Project Grading Rubric.md`, user 2026-11-21) — weigh every decision by this
- **Performance, 12 pts — RELATIVE, not absolute.** Released task 1 (4) + task 2 (4) + unseen task (4), each ranked among groups with valid predictions: top 25% -> 4 pts, 25–50% -> 3, 50–75% -> 2, bottom 25% -> 1.5; nothing valid and nothing meaningful -> 0. Consequence: valid predictions on all three tasks are the biggest protection (bottom rank still earns ~4.5); beyond that only percentile matters — the absolute coupon 76.4 number matters less than beating our own floor and showing round-over-round improvement.
- **General design & autonomous development, 12 pts — the evidence bucket.** Generality 5 (no manually prepared task-specific solutions — our no-routing-by-names rule is graded directly) + autonomy 7 (the agent analyzes, selects, experiments, improves on feedback, picks the final model, no human). Graded from logs, `hypotheses.jsonl`, fault recoveries, the ladder, and the ablation arms — **S20 evidence is the exhibit for these 7 pts, not optional**.
- **Final presentation, 12 pts — team work, code can't win it.** Spoken 4 + slides 3 + demonstrated understanding of the *submitted* system 5 (via Q&A). Deliverable prep (S21: slides, mock Q&A, runbook, owners, [V1] numbers) serves this bucket.
- **Execution, reproducibility & report, 4 pts.** Reproducibility 2: successful clean-clone execution, complete logs, resource-cap compliance — this is exactly the v0.3 nightly/Colab gate work and the Dec 3 README clean-clone check. Report 2: design, experiments, results, limitations.

## Starting a session (conserve usage)
- Read the "Current status" section at the top of `docs/project_log/PLAN.md`, and only the **last ~60 lines** of `docs/project_log/DEVELOPMENT.md` (`tail -60`). Never read the whole log.
- Read only the code files the next module touches. The full spec in `docs/` is for looking up one module's row, not for reading end to end.
- One or two modules per session. When they are committed, update "Current status" in `docs/project_log/PLAN.md`, commit, and tell the user to start a fresh session.
- **Long runs (user rule, 2026-11-18):** whenever a long run is started (gpu2 job, Colab, a real-task or paid run, a big copy; anything that outlasts the session's useful work), commit and push (`origin` and `gpu2`) first, then end the session and tell the user when to start the next one: an estimated finish time (clock time, with the basis for the estimate) and what the next session checks first. Record the same in `docs/project_log/PLAN.md` "Current status".
- **Stop only at module boundaries.** Never end a session mid-module. If the session is getting long, finish and commit the current module first, then stop. Do not start a new module that cannot be finished in the same session.

## Always
- **Log every step in `docs/project_log/DEVELOPMENT.md`** (append a timestamped entry after every change, however small: code, config, machine setup, test results, failures, decisions). Do this before moving on.
- One module per commit, with its tests passing. A red test suite blocks the next module.
- **Push after every module.** Once a module's commit is in (tests green, dev log updated), run `git push origin main` and `git push gpu2 main`. Log the push in `docs/project_log/DEVELOPMENT.md`.
- **Open targets stay at the top.** `docs/project_log/PLAN.md` "Current status" starts with an "Open targets" block (e.g. the coupon 75.8% gap). Every session mentions these to the user at the start and at the end, and carries the block forward unchanged until the target is met or formally restated.
- If a module's acceptance test fails three times, write a note in `docs/project_log/BLOCKED.md` and move to the next module.
- Use `pathlib` and `encoding="utf-8"` everywhere. Guard every script that may spawn workers with `if __name__ == "__main__":`.
- Code must run on Python >= 3.11 (the venv is 3.14). No 3.12+ only syntax.
- Any LLM API call goes through `superagent/llm.py`. Nothing else may import `openai` or post HTTP requests.

## Cost accounting (TA, 2026-11-19)
- Cache-hit tokens: charge at the full uncached input price; no cache discount.
- Thinking/reasoning tokens: output tokens at output price; don't add them again if already in the API-reported output total.
- Local/quantized eligible models: tokenizer-estimated input/output counts acceptable, at the original model's official rate (the same rate as the API model in `prices.yaml`).
- Retries, failed calls, aborted runs: count every retry with reported usage toward the RMB 20 task budget. If a failed request returns no usage, log the attempt but don't count it.
- Cost log per call: model, provider, input/output/cached token counts, unit price, call cost; plus total cost per task and the execution logs. Reference prices: official Qwen/DeepSeek as of 2026-10-21. DeepSeek at the official **off-peak** price regardless of call time (TA confirmed 2026-11-19; user switched from standard the same day).
- Budget scope (TA, 2026-11-19): RMB 20 applies to the final evaluation run of each task; development and ablation runs do not count.

## Never
- **Never open, list or read `D:\Superagent\sa_vault\` (was `C:\sa_vault\` before the 2026-11-22 migration).** It holds test labels. Only the scorer reads it, after the model lock.
- Never use task names, dataset names or file names to choose behaviour. Routing comes from data structure and the profile only.
- Never read a whole training log. Read `runs/status.json` and `runs/<run>/summary.json`; on failure read the last 30 lines of the job log.
- Never commit secrets. The API key is read from the environment variable `SA_LLM_API_KEY`, else from the text file `%USERPROFILE%\.superagent\api_key.txt` (outside the repo; user, 2026-11-18). **Never open, print or upload that file**; check it only with `superagent.llm.api_key() is not None`.

## Data
- Task data (label-free test features): `D:\Superagent\sa_data\tasks\<task>\` on the main device (was `C:\sa_data` before the 2026-11-22 migration; user env var `SA_DATA_TASKS` points there; practice sets are in `D:\Superagent\sa_data\practice\`), `D:\sa_data\tasks\<task>\` on gpu2.

## Second device (`gpu2`, RTX 3060, PowerShell 5.1: use `;` not `&&`)
Repo at `D:\superagent`; it pulls from the bare repo `D:\sa_git\superagent.git` on the same machine, which the main device pushes to (`git push gpu2 main`).

**Two links (2026-11-24):** `gpu2` = ZeroTier 10.202.32.14, which only works while gpu2 is on the Vizion VPN (its direct path rides the VPN; a blacklist test showed no path without it). `gpu2ts` = Tailscale 100.126.196.69 (unattended on gpu2; `HostKeyAlias` = the ZeroTier key), git remote `gpu2ts` -> same bare repo. If `ssh gpu2` times out, use `ssh gpu2ts` / `git push gpu2ts main` (the commands below work with either name).

**LLM API on gpu2 (2026-11-24):** key at `C:\Users\Lucky\.superagent\api_key.txt` (presence check only); jobs set `SA_LLM_BASE_URL=https://aigc-api.hkust-gz.edu.cn/api/v2`. The API is reached over campus Wi-Fi through persistent routes `10.121.0.0/16` + `10.90.0.0/16` -> Wi-Fi gateway `10.4.135.254` plus an NRPT rule (`hkust-gz.edu.cn` -> campus DNS 10.90.63.2/.3); everything else rides the full-tunnel Vizion VPN. If API calls time out, check the gateway first (`Get-NetRoute -DestinationPrefix 10.121.0.0/16`): a new Wi-Fi network/gateway leaves those routes dead. Don't use EasyConnect (full tunnel; breaks gpu2's web access).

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

- **Run `scripts/nightly.ps1` on gpu2 only at a gate or tag, or before a large run** (user rule, 2026-11-16). Not after every module; the test suite on main covers small modules.
- Write `jobs/queue.json` with the Write tool, never through a Git Bash heredoc (it eats backslashes: `\nightly` became a newline).
- If `git pull` on gpu2 seems to do nothing, check `git status` there: an untracked file that the new commit adds blocks the pull silently under `-q`.

## Polling
Poll `status.json` every 30–60 minutes at most, and only when the result changes what to build next. A heartbeat older than 5 minutes means the runner is dead.

## Google Colab CLI (VS Code terminal)

You have access to a Google Colab Pro GPU through the `colab` CLI (v0.8.0) inside WSL. The VS Code terminal is already a WSL shell, so call `colab` directly; do not prefix commands with `wsl`.

`colab` lives in `~/.local/bin`, which is on PATH in a login shell. If `colab` is not found, run `bash -lc "colab ..."` instead — the `-l` loads the login PATH. Local paths inside commands must be WSL paths (`/mnt/c/superagent/...`), never Windows paths.

- Check the balance with `colab usage` (400 compute units on 2026-11-16) and running sessions with `colab sessions`.
- Never upload `D:\Superagent\sa_vault\` or the API key. Task features and practice sets are fine.
- Use the L4 GPU only: `--gpu L4`. Never use T4, G4, A100, H100, or TPU (user rule, 2026-11-16).

### Workflow

1. **One-off jobs (preferred):** Run `colab run --gpu L4 /mnt/c/superagent/<file.py> [args]`. The script is a positional argument; there is no `-f`. This provisions a VM, runs the script, downloads the output, and destroys the VM automatically.
2. **Persistent sessions:** only if multiple steps or package installs are needed, start one with `colab new -s claude-work --gpu L4`. Use the short alias shown in brackets by `colab sessions` with `-s <alias>` when referring to an existing session; a bare positional ID does not work.
3. **CRITICAL - Cleanup:** after a persistent session, run `colab stop -s claude-work` as soon as you are done, to save compute units. `colab stop` with no `-s` only works when exactly one session is active.
4. **CRITICAL - Prevent data loss:** before stopping a persistent session, always download needed outputs/models with `colab download -s claude-work <remote_path> <local_path>`.
5. **File transfer:** upload to a persistent session with `colab upload -s claude-work <local_path> <remote_path>`.

### Fallback: Windows PowerShell prompt

If you are in a Windows PowerShell window instead of the WSL terminal, prefix commands with `wsl bash -lc "colab ..."`. If the command contains inner quotes or a `$`, use `wsl --% bash -lc "colab ..."` so PowerShell does not rewrite the command.

### Colab CLI troubleshooting (learned 2026-11-21, session 57)

- **Which install is logged in is machine state, not fixed:** the OAuth login lives in whichever CLI install the user authorized. On 2026-11-21 the Windows-side `colab` (called as `powershell.exe -NoProfile -Command "colab ..."`) held the login and `wsl bash -lc "colab ..."` demanded a fresh OAuth (interactive — only the user can complete it). Test with `colab usage` in both paths and use the one that answers; never paste the OAuth URL flow yourself.
- **`colab upload` fails with HTTP 500 if the remote folder does not exist.** Create it first (`os.makedirs` in a small exec), or upload into `/content/` and move files on the VM.
- **Big single uploads break:** a 1 GB upload ended in `ConnectionResetError` — and the CLI prints `Upload failed` but still **exits 0**. Judge uploads by the printed line (`Uploaded` vs `failed`), never by the exit code. The working pattern is chunks: `split -b 20971520`, upload each with up to 3 retries (~0.9–2 MB/s per connection), reassemble on the VM with a Python helper, verify the exact byte count, then delete the parts.
- **`colab exec` takes no inline code** (positional code errors with "unexpected extra argument"). `--file <path>` reads a **local** file and runs its content remotely — helpers need no upload. Default `--timeout 30` is a no-output timeout; pass a larger one for slow steps.
- **Launching long jobs:** run them detached from the kernel (`subprocess.Popen(..., start_new_session=True)` with stdout to a log file on the VM), then poll that log with fresh short execs. The launching exec itself can hang client-side while the cell **never ran** — before relaunching, probe (`check.log` exists? `pgrep -af <script>`?) so you do not start a second copy.
- **Compute burn:** an idle L4 session still bills (~1.9 CU/hr on 2026-11-21). Check `colab usage` and `colab sessions` before starting new work, and `colab stop` as soon as outputs are downloaded. `/content` is session-scoped: VM recycling deletes it, so keep staging artifacts (bundle, tar, helpers) on the main disk under `runs/` and re-upload when needed.