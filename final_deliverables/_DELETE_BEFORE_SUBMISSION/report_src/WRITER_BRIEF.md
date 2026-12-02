# Brief for the AI agent writing report.pdf (read this whole file first)

You are writing the final project report for **AIAA 3102 "General Algorithm SuperAgent"** (a group project). The
system is finished and frozen as git tag `v1.0`. The final runs that produce the graded numbers have **not finished
yet**, so you write the full report now with **placeholders instead of numbers**. Later the team fills
`numbers.json` and runs `fill_report.py`; nothing in your prose should need to change.

## Your deliverable

One file: **`report_draft.md`** in this folder (`final_deliverables/_DELETE_BEFORE_SUBMISSION/report_src/`).
Markdown (GitHub style, pipe tables). 8-10 pages when printed on A4 at ~10.5 pt (roughly 4,000-5,500 words plus
tables), plus an appendix. Then run `uv run --no-project --with markdown python fill_report.py --check` and
`... --draft` and fix anything it reports as an unknown key.

## Placeholder rules (the most important rules)

1. **Never type a result number yourself.** Every number that is a result of a run, a cost, a count, a score or a
   time must be a placeholder from `numbers.json`:
   - `{{N:key}}` for a number or a short fact, e.g. `test accuracy {{N:c.test_acc}} %`.
   - `{{T:key}}` for a text block written after the finals, e.g. a decision trace. Put each on its own paragraph.
2. Use only keys that exist in `numbers.json`. If you need a value that has no key, **add a key** to
   `numbers.json` with `"value": null`, a `status` and a clear `desc` (say which file it will come from). Do not
   invent values.
3. Values marked `V1-OK` already have a value (they are from the frozen code); still reference them by placeholder,
   so every number lives in one place.
4. Constants of the design (config values such as the CNY caps 16 / 18, pro->flash switch at 75 %, 5 folds, round
   cap max(30, 15/h)) may be written directly, **but only after checking them in `superagent_v1.0/config.yaml`
   or the code.**
5. Pre-freeze development numbers (from `DEVELOPMENT.md`, e.g. s81 76.66, s83 77.87) may appear only in a clearly
   labelled "development history" context, never as results of the submitted system.
6. The grader can only see the units the text gives: state units (accuracy %, CNY, minutes) next to placeholders.

## What the report must contain (course requirement + grading)

Course §6: "`report.pdf`, describing the system design, main experiments, results, and limitations." The rubric
(`superagent_v1.0/docs/course/Final Project Grading Rubric.md`) gives 2 pts to the report directly, but the report is
also the evidence for **generality (5 pts) and autonomy (7 pts)**: show that nothing is task-specific, and that the
agent analyses, plans, experiments, improves on feedback and selects the final model without humans. Use the
structure, page budget and source pointers in **`../REPORT_OUTLINE.md`** (same parent folder) section by section;
it is detailed and lists the file behind every claim.

## Sources (all inside `final_deliverables/`)

| What | Where |
|---|---|
| Section plan, claims and citations | `_DELETE_BEFORE_SUBMISSION/REPORT_OUTLINE.md` |
| Source code at v1.0 | `superagent_v1.0/superagent/*.py` (module docstrings explain each stage) |
| Frozen settings | `superagent_v1.0/config.yaml`, `prices.yaml` |
| Requirements and rubric | `superagent_v1.0/docs/course/AIAA3102 - Final Project - Full Assignment Requirements.md`, `.../Final Project Grading Rubric.md` |
| Architecture rationale | `superagent_v1.0/docs/design/SuperAgent — Architecture & Build Plan.md`, `SuperAgent — Tiered Build Strategy.md` |
| Development history (search, do not read end to end; it is ~470 KB) | `superagent_v1.0/DEVELOPMENT.md` |
| Talk script + Q&A (consistent wording) | `superagent_v1.0/docs/deliverables/presentation_4speakers.md`, `mock_qa.md` |
| AI usage statement draft | `AI_usage_statement_DRAFT.md` |
| Ablation on v1.0 code | `ablation/ablation.md`, `ablation/ablation.json` |
| Fault suite on v1.0 code | `evidence/faults_summary_s92.json` (case names + pass) |
| Values | `numbers.json` (this folder) |

**Do not open** any `sa_vault` folder (test labels) or any `api_key.txt`. You do not need them.

## Accuracy rules (the team was burned by this before)

- Every design claim must match the v1.0 code or config. If the outline and the code disagree, the code wins;
  note the disagreement at the end of your draft under "Writer's notes".
- Do not claim a feature helped unless a placeholder will carry the evidence. Known honest points: the rubric
  annotation is built but shipped OFF; the diversity rule never fired in development; the LLM's gain over the
  LLM-free search was within noise in development; on headlines the random policy beat the fixed ladder in the
  ablation. Say these plainly.
- No task-name routing: describe routing by data structure only (that is what the code does; `hygiene.py`).
- Cite literature only as listed in the outline; mark each with "(verify venue)" if you cannot confirm it.

## Style

Plain, precise, past tense for what was done, present tense for how the system works. Short paragraphs, one idea
each. Tables for numbers. One architecture figure: write it as a Mermaid or ASCII diagram block plus a caption; the
team may redraw it. No marketing words ("powerful", "state-of-the-art"). Name the file a reader can open for
evidence, e.g. "(record: `hypotheses.jsonl`)".

## Required sections (headings exactly)

`# <title>` with group/member placeholders, then: Abstract; 1 Problem and constraints; 2 System design;
3 Engineering for autonomy and safety; 4 Experiments: how the agent improved on feedback; 5 Results;
6 Limitations; 7 Reproducibility; 8 AI tool usage statement; References; Appendix A-E (as in the outline).

Required tables in section 5 (columns as in the outline): Table 1 released-task results (CV, test accuracy, floor,
gain, cost, time, verify) for both tasks; Table 3 ablation (all `abl.*` keys + the hybrid+ finals as the LLM arm);
Table 4 CV vs test; Table 5 cost and token honesty. Table 2 (development history) is optional and must be labelled.

## When finished

Leave a short "Writer's notes" list at the very end of `report_draft.md` (the team deletes it): open questions,
claims you could not verify, keys you added to `numbers.json`.
