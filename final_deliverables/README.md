# Final deliverables: what we zip and upload (AIAA 3102 SuperAgent)

**Deadline:** Dec 3, 2026, 23:59 Beijing (TA-confirmed). **Our target: upload by Dec 3, 18:00** (six hours of margin).
**Frozen version:** git tag `v1.0`. Every number, model and log in this zip must come from `v1.0` (course rule §6:
"All reported results must be generated using the same final submitted version").

This folder (`D:\Superagent\Superagent Main working folder\final_deliverables`, OUTSIDE the git repo) is the staging area for the zip. When it is complete it is zipped as-is (minus the internal folder below)
and uploaded. Source of the requirements: `docs/course/AIAA3102 - Final Project - Full Assignment Requirements.md` §6, the
rubric `docs/course/Final Project Grading Rubric.md`, and the two task READMEs (both say: report **test accuracy**).

> **DELETE BEFORE ZIPPING:** the folder `_DELETE_BEFORE_SUBMISSION/` (internal roadmap + report outline working file), every `PLACEHOLDER.md`, and the `_DRAFT` files once their PDFs exist.
> Also delete this folder's status columns (or the whole "Manifest" table) if the team prefers a clean README.

---

## 1. The six required items (course §6) and where each lives in the zip

| # | Course requirement | Path in the zip | Produced from | Status (2026-12-01 23:00) |
|---|---|---|---|---|
| 1 | Complete SuperAgent source code + one execution entry point | `superagent_v1.0/` (whole repo at the tag; entry point `superagent run <task_dir> --out <run_dir>`) | `git archive --format=zip --prefix=superagent_v1.0/ v1.0` | **COPIED**: `superagent_v1.0/` = `git archive v1.0` (tag on a62c936, code = fad16fe), 6.2 MB, minus the repo's own `final_deliverables/` folder |
| 2 | `requirements.txt` and `README.md` (dependencies, setup, how to run) | `superagent_v1.0/requirements.txt`, `superagent_v1.0/README.md`, `superagent_v1.0/uv.lock` | repo root | Exist; README commands passed a clean-clone check on Linux (s91, 4090) |
| 3 | Final model / runnable prediction solution per released task + result files (incl. preprocessing + prediction code) | `released_tasks/<task>/solution/` (`predict.py`, `model/`, `meta.json`, bundled `superagent/` code), `released_tasks/<task>/predictions.csv`, `run_report.md`, `hashes.json`, `test_metrics.json` | `<run_dir>/final/` of each `v1.0` final run on the 4090 | **Not yet: finals start after the tag** (~25 h) |
| 4 | `report.pdf` (system design, main experiments, results, limitations) | `report.pdf` | `_DELETE_BEFORE_SUBMISSION/REPORT_OUTLINE.md` -> written prose -> PDF | **Not written** (outline ready) |
| 5 | Execution logs + experimental records (candidate solutions, results, key decisions, resource usage) | `released_tasks/<task>/logs/` + `ablation/` + `evidence/` | run folders + task ledgers (see §3) | Produced by the finals; ablation s92 done |
| 6 | AI tool usage statement | `AI_usage_statement.pdf` (also as a section of the report) | `docs/deliverables/ai_usage_statement.md` (draft, [TEAM] parts open) | Draft copied as `AI_usage_statement_DRAFT.md` ([TEAM] parts open) |

Not in this zip: the **unseen task** (a second, later submission: 24 h after both sections present; predictions +
execution logs only, no report; runbook `superagent_v1.0/docs/deliverables/unseen_task_runbook.md`). The
**presentation** (Nov 30) is graded live, not uploaded here (attach the deck only if the course asks).

---

## 2. Target zip layout

```
SuperAgent_final_<group>.zip
├── README.md                         <- this file, cleaned: zip map + how to reproduce + where each requirement is
├── report.pdf                        <- req 4
├── AI_usage_statement.pdf            <- req 6 (draft now: AI_usage_statement_DRAFT.md)
├── superagent_v1.0/                  <- req 1 + 2 (git archive of the tag; no runs/, no .venv, no api_key.txt)
├── released_tasks/
│   ├── in_vehicle_coupon_recommendation/
│   │   ├── predictions.csv           <- test predictions (id,label), from final/
│   │   ├── test_metrics.json         <- test accuracy, scored ONCE after the model lock (see §4)
│   │   ├── run_report.md             <- the agent's own run report
│   │   ├── hashes.json               <- hashes of predictions + solution (verify checks them)
│   │   ├── solution/                 <- req 3: standalone predict.py + model + preprocessing
│   │   └── logs/                     <- req 5 (list in §3)
│   └── headlines_ctr_clean/          <- same structure
├── ablation/                         <- s92 LLM-free arms table (v1.0 code) + summary.json per arm
└── evidence/                         <- fault-suite summary, test-suite result, K4 token recount, cost summary
```

The internal staging subfolders already exist here (`released_tasks/`, `ablation/`, `evidence/`), each with a
`PLACEHOLDER.md` that says what goes in. Delete the placeholders once filled.

---

## 3. Execution logs to include per released task (req 5)

From the final run folder on the 4090 (`~/sa/final/runs/<task>/`, exact path set when the finals start):

| File | What it records | Why the grader wants it |
|---|---|---|
| `spec.json`, `parse_check.json`, `structure.json`, `profile.json`, `folds.json` | task understanding: metric, target, structure, data profile, fold choice | analysis step (autonomy) |
| `hypotheses.jsonl` | every hypothesis the planner made, its prediction, outcome confirmed / refuted | autonomy + feedback-driven improvement |
| `experiments.jsonl` | every experiment: config, CV, SE, time, status | candidate solutions + results |
| `planner/rounds.jsonl`, `planner/summary.json`, `planner/analyst.json` | round-by-round decisions, stop reason | key decisions |
| `planner/prompts/` | prompts sent to the LLM (names scrubbed) | audit of what the LLM saw |
| `planner_heavy/decision.json`, `planner_heavy/gate.json` (text/image tasks) | LLM proposer + devil's-advocate decision on large fine-tunes | key decisions |
| `planner_backends/`, `schema/`, `menu_refusals.jsonl` | backend stage, schema engineer, refused proposals | key decisions |
| `selection.json` | final choice: paired gate, simplest-within-1-SE, holdout check | model selection by rule, not by a human |
| `state.json`, `heartbeat.json`, `watch.json` | run state, restarts, watchdog | end-to-end execution evidence |
| `weights.json`, `hardware_check.json` | weights fetched, hardware benchmark | resource usage |
| `report/facts.json`, `report/summary.json` | facts behind the agent's run report | results |
| **`ledgers/<task_id>/llm_calls.jsonl`** (beside the run folder) | **every LLM call: model, provider, input/output/cached tokens, unit price, cost** | **resource usage; the course spot-checks this (§4 of the requirements)** |
| `costs --detail` output (`costs.txt`) | totals per task / attempt, official CNY | must be < CNY 20 per task |
| `k4_recount.json` (`scripts/k4_recount.py`) | official-tokenizer recount of the ledger | proves the token counts are honest |
| `verify.txt` (`superagent verify <run_dir>`) | pre-submission check output | reproducibility |

Leave out: `exps/` model pickles (hundreds of MB; the shipped model is already in `solution/`), `sealed/`, `data/`
caches. Keep `exps/*/result.json`-style small files only if size allows. **Check the upload size limit** (unknown):
headlines `solution/model/` may hold a DeBERTa fine-tune (~1-2 GB). If the limit is small, upload the model to a
cloud link and put the link + SHA-256 in `released_tasks/<task>/solution/MODEL_LINK.md`.

---

## 4. Test accuracy (both task READMEs require "report test accuracy")

- Test labels are only in the vault (`D:\Superagent\sa_vault\`) and are read **once, after the model lock**, by the
  team (the development assistant never opens the vault).
- **Gap:** there is no scorer script in the repo yet. Before the finals end, add a tiny `scripts/score_test.py`
  (reads `<run>/final/predictions.csv` + the vault label file, checks `final/hashes.json` first, writes
  `test_metrics.json`) and have a team member run it once per task. The script is written without looking at the
  vault; the team supplies the label path.
- Report the CV estimate next to the test score (report Table 1 / Table 4).

---

## 5. Packaging steps (Dec 3 morning, after both finals)

1. `git tag` = `v1.0` exists; `git describe` on the 4090 checkout = `v1.0`.
2. Per task: `superagent verify <run>`; `superagent costs <run_parent> --detail > costs.txt` (CNY < 20);
   `python scripts/k4_recount.py <ledger>`; copy files per §3 into `released_tasks/<task>/`.
3. Check `predictions.csv`: one row per test row (coupon 2,537; headlines 3,232), columns `id,label`, labels in the
   task's label space, id order = test file order.
4. Team scores test accuracy once (§4) -> `test_metrics.json`.
5. Report: an AI agent writes `_DELETE_BEFORE_SUBMISSION/report_src/report_draft.md` from `WRITER_BRIEF.md` with `{{N:key}}`/`{{T:key}}` placeholders (no numbers); after the finals fill `report_src/numbers.json`, then `uv run --no-project --with markdown python fill_report.py` (strict; refuses while any value is empty) writes `report.pdf` here.
6. Finalise and export `AI_usage_statement.pdf`.
7. Source copy is already in `superagent_v1.0/` (`git archive v1.0`). Re-copy only if the tag ever moves; always drop its `final_deliverables/` subfolder.
8. Copy `ablation/` and `evidence/` files.
9. **Delete `_DELETE_BEFORE_SUBMISSION/`** (roadmap + outline), every `PLACEHOLDER.md` and `_DRAFT` file; clean this README.
10. Grep the staged folder for secrets: no `api_key.txt`, no key strings, no vault paths with labels.
11. Zip, check size, test-unzip on another machine, upload by 18:00. Keep the zip's SHA-256 in the dev log.

---

## 6. Manifest checklist (tick as filled)

- [x] `superagent_v1.0/` (git archive of `v1.0`)
- [ ] `report.pdf`
- [ ] `AI_usage_statement.pdf`
- [x] coupon: `predictions.csv`, `run_report.md`, `hashes.json`, `solution/`, `logs/` (incl. ledger, costs, k4, verify) staged s94, hashes re-checked; [ ] `test_metrics.json` (team scores once: `results/README.md`)
- [x] headlines: same, incl. full `solution/model/` (6.35 GB) staged s94, hashes re-checked; [ ] `test_metrics.json`
- [ ] `ablation/` (s92 table + per-arm summaries)
- [ ] `evidence/` (fault suite 14/14 summary, pytest result, K4 recount, cost summary)
- [ ] internal roadmap and placeholders deleted
- [ ] secret scan clean
- [ ] zip uploaded, SHA-256 recorded

---

## 7. Copy on GitHub

The repo has a mirror of this folder at `final_deliverables/` (without `superagent_v1.0/`, which is the repo itself
at tag `v1.0`, and without generated report files). This outside folder is the working copy; after changing it,
mirror it from the repo root:

```
robocopy "..\final_deliverables" "final_deliverables" /MIR /XD superagent_v1.0 /XF report_filled.* report_draft_preview.pdf
git add final_deliverables; git commit -m "final_deliverables: sync"; git push origin main; git push gpu2ts main
```
