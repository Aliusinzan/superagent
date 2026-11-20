# AI tool usage statement (DRAFT, s48; the team must edit, complete the [TEAM] parts and sign off)

The course AI policy allows AI tools for system design, coding, debugging and testing; every member is accountable for
understanding and explaining the submitted system. This statement separates two different uses of LLMs.

## 1. LLMs inside the SuperAgent (part of the submitted system)

- **Models:** DeepSeek only, both officially released before Oct 21, 2026, called through the HKUST(GZ) API platform:
  a `pro` role (`DeepSeek-V4-Pro`, official `deepseek-v4-pro`) and a `flash` role (`DeepSeek-V4.1-Flash`, official
  `deepseek-flash`), reasoning off. Choice and pricing in `config.yaml` and `prices.yaml`.
- **What they do at run time:** cross-check the task README (metric, target, column names; `parsecheck.py`), propose
  feature operations from the schema (`schema.py`), analyse the floor and diagnostics (`analyst.py`), propose
  experiments as hypotheses (`planner.py`), write loader or feature code inside the sandbox when the menu cannot
  express an idea (`codegen.py`, `loadgen.py`), write the run report (`report.py`) and, if enabled, a label-free
  rubric for text rows (`rubric.py`, off unless its acceptance check K9 passes).
- **What they never do:** see test labels (test features are sealed and read only by the packaged predictor after
  the model lock), choose the final model (a fixed rule: paired-fold gate, then simplest within one SE, then a
  one-time holdout check against the floor), or receive task or dataset names (every outgoing message is scrubbed
  by `hygiene.py`).
- **Accounting:** every call goes through `superagent/llm.py` and is written to the task ledger
  (`llm_calls.jsonl`: model, provider, input / output / cached tokens, unit price, cost) at the official Oct 21
  prices (DeepSeek off-peak rows, as the TA allowed on 2026-11-19), cache hits charged at the full input price,
  failed calls with reported usage counted. `superagent costs <run>` reproduces every total in the report.

## 2. AI tools used to build the SuperAgent (development, not part of the system)

| Tool | Used for | What the team did with it |
| --- | --- | --- |
| Claude (chat) | Planning: requirements analysis, the architecture and tiered build documents in `docs/`, risk list, TA question drafts | [TEAM: who reviewed, what was changed or rejected] |
| Claude Code (Opus) | Implementation of most modules, tests, scripts, the development log `DEVELOPMENT.md` (one timestamped entry per step) and the work queue `PLAN.md` | [TEAM: review practice, e.g. every module read and run before merge; decisions taken by the team, listed below] |
| [TEAM: any other tool] | | |

**Decisions taken by the team, not the tools** (recorded in `PLAN.md` / `DEVELOPMENT.md` with dates): model
provider and roles (DeepSeek, 2026-11-18); cost caps (CNY 16 per attempt, 18 per task); allowing fine-tuning under
TA Q1; pooling train + val (after TA Q3); the practice and reserved dataset choice; keeping or restating the coupon
target; every paid run (the tools were not allowed to start paid runs without the user's explicit go-ahead).

**Safeguards on the development side:** the development assistant never read the test-label vault, the API key
file, or the final task's test labels; routing in code is from data structure only, enforced by a test that greps
the package for task and dataset names (`tests/test_hygiene.py`).

**Results provenance:** every reported number comes from a complete, unattended run of the frozen `v1.0` agent; no
one (person or AI tool) edited code, chose experiments or picked the final model during those runs.

[TEAM: one paragraph per member on which modules they reviewed in depth and can explain; matches the explain cards.]
