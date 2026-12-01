# INTERNAL ROADMAP — DELETE THIS FILE BEFORE ZIPPING / UPLOADING

> **This file must be deleted from `final_deliverables/` before the zip is made.** It points to internal working
> files only (they stay in the repo; the graders get the repo through `superagent_v1.0/`, but this index is for the
> team, not the submission).

## Location

This staging folder is `D:\Superagent\Superagent Main working folder\final_deliverables` (outside the git repo; the
repo is `...\Superagent Main working folder\superagent`). `PLAN.md` and `DEVELOPMENT.md` are at the repo root, and a
frozen copy of each is also inside `superagent_v1.0/` (as of the tag).

**Team decision before zipping:** `superagent_v1.0/` is the full repo at the tag, so it also contains internal working
files: `PLAN.md`, `DEVELOPMENT.md` (full development log), `CLAUDE.md` (assistant rules), `TRACKER.md`, `BLOCKED.md`,
`RUN_1_FAULTS.md`, `jobs/`, and dev-run ledgers under `runs/k9_*`. Keeping them = more autonomy/process evidence
(DEVELOPMENT.md is the step-by-step record); removing them = a cleaner package. Recommendation: keep
`DEVELOPMENT.md` (cite it in the report as the development record), decide on the rest. No secrets in any of them
(secret scan of v1.0: clean).

## Where to look while filling the deliverables

| Need | File (repo root unless noted) | How to use it |
|---|---|---|
| What is done / open right now | `PLAN.md`, section "Current status" (top) | Always read first; open items are numbered there |
| Why something was decided, with dates and numbers | `DEVELOPMENT.md` (timestamped log of every step, ~90 sessions) | Search it (`grep -n "s83\|K9\|heavy"`), never read end to end; the last ~60 lines are the latest state |
| Grading weights | `docs/Final Project Grading Rubric.md`, `CLAUDE.md` (rubric summary) | Weigh report effort by points |
| Course requirements (the six items) | `docs/AIAA3102 - Final Project - Full Assignment Requirements.md` §6 | Source of the manifest in `README.md` here |
| Module specs and acceptance tests | `docs/SuperAgent — Tiered Build Strategy.md` §4-10 | Report section 2 (design) and 5 (ablation arm definitions) |
| Architecture rationale | `docs/SuperAgent — Architecture & Build Plan.md` | Figure 1 source |
| Old report outline (s48, superseded by `REPORT_OUTLINE.md` here) | `docs/deliverables/report_outline.md` | Literature citations + heavy-stage replay notes were copied from it |
| AI usage statement draft | `docs/deliverables/ai_usage_statement.md` | Fill [TEAM] parts, export PDF |
| Talk script, Q&A | `docs/deliverables/presentation_4speakers.md`, `docs/deliverables/mock_qa.md` | Keep claims consistent with the report |
| Deck | `docs/deliverables/Actual Final Presentation (headlines 77.87).pptx`; edits only via `docs/deliverables/patch_deck.py` | Not part of this zip unless asked |
| Unseen task procedure | `docs/deliverables/unseen_task_runbook.md` | Second submission (24 h window) |
| TA answers (pooling, encoders, cost rules) | `docs/TA_EMAIL_S74.md`, `CLAUDE.md` "Cost accounting" | Cite in report section 1 / 7 |
| Decisions list (S64) | `docs/DECISIONS_S64.md`, `docs/OPEN_QUESTIONS_S64.md` | Limitations + honest claims |
| Known blockers | `BLOCKED.md`, `RUN_1_FAULTS.md` | Limitations section |
| Ablation table (v1.0 code, s92) | gpu2 `D:\superagent\runs\ablation\s92\ablation.md` (copy to `ablation/`) | Report Table 3 |
| Fault suite (v1.0 code, s92) | 4090 `~/sa/s92_faults/summary.json`, log `~/sa/s92_faults.log` | Report §4 + `evidence/` |
| Full pytest (s92) | secondary `C:\sa_runs_s84\suite5.log` (634 passed / 7 skipped, EXIT 0) | `evidence/` |
| K4 token recount | `runs/k4_s91/`, `scripts/k4_recount.py` | `evidence/` + report §6 |
| Final runs (after the tag) | 4090 `~/sa/final/...` (exact path in PLAN.md once started) | `released_tasks/` |
| Machines / access | memory notes: `ssh r4090` (4090), `ssh gpu2ts` (gpu2), `ssh secondary` | — |

## Rules to keep while filling this folder

- Numbers in the report come **only** from `v1.0` runs (finals, s92 ablation, s92 fault suite). Pre-freeze numbers
  (s81, s83, s88) may appear only labelled as development history.
- Never open `sa_vault` except the one team-run test scoring after the lock.
- Never copy `api_key.txt` or any key into this folder.

## Report kit (s93)

`report_src/` here: `WRITER_BRIEF.md` (hand to the writing agent), `numbers.json` (every value; V1-OK filled, FINAL/TEAM null), `fill_report.py` (check / draft preview / strict fill -> `report.pdf` via headless Edge), `report_draft.md` (stub the agent replaces). GitHub mirror: repo `final_deliverables/` (see README section 7).

**Reminder: delete this file before zipping.**
