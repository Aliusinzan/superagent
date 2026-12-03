# AI Tool Usage Statement

**AIAA 3102 Final Project: General Algorithm SuperAgent**

Haardhik Manojkumar Aarani, Talal Idris Rai, Gianluca Wu, Yuu Jing Xin

The course AI policy allows AI tools for system design, coding, debugging and testing. Every group member is
accountable for understanding and explaining the submitted system. This statement separates two uses of language
models: the models inside the SuperAgent, and the AI tools used to build it. Section 8 of `report.pdf` gives the
same statement in short form.

## 1. Language models inside the SuperAgent (part of the submitted system)

- **Models.** DeepSeek only, officially released before 21 October 2026, called through the HKUST(GZ) API
  platform: a `pro` role (DeepSeek-V4-Pro) and a `flash` role (DeepSeek-V4.1-Flash), reasoning disabled. Choice and
  pricing are in `superagent_v1.0/config.yaml` and `superagent_v1.0/prices.yaml`.
- **What they do during a run.** Cross-check the task description (metric, target, columns), propose feature
  operations from the schema, analyse the floor's errors, propose experiments as testable hypotheses, write or
  repair bounded transformation code inside the sandbox when invoked, choose large fine-tunes from a measured probe
  (proposer and critic), and draft the run report.
- **What they never do.** See test labels (test features are sealed; the test set was scored once by the team
  after the model lock), choose the final model (a programmed rule: paired-fold gate, simplest model within one SE,
  internal holdout check against the floor), or receive task or dataset names (outgoing prompts are scrubbed of
  task identifiers and paths).
- **Accounting.** Every call is written to the task ledger (`logs/ledger/llm_calls.jsonl`: model, input, output
  and cached tokens, unit price, cost) at the official 21 October 2026 prices (DeepSeek off-peak rates, as confirmed
  by the TA on 19 November), with cache hits charged at the full input rate and failed calls with reported usage
  counted. `superagent costs <run_parent> --detail` reproduces every total (see `logs/costs.txt` per task).

## 2. AI tools used to develop the SuperAgent (not part of the system)

| Tool | Used for |
| --- | --- |
| Claude (chat) | Planning: requirements analysis, architecture and build-plan documents, risk list, drafts of questions to the TA |
| Claude Code | Implementation of most modules, tests and scripts, the development log (`DEVELOPMENT.md`) and work queue (`PLAN.md`), documentation |
| ChatGPT Codex | Reviewing sources and helping prepare the report |

**Decisions taken by the team, not by the tools:** the model provider and roles, the cost limits (CNY 16 per
attempt, CNY 18 per task), questions to and rulings from the TA (fine-tuning, pooling train and validation, the
off-peak pricing basis), every paid run, the code freeze (`v1.0`), and operating and scoring the final evaluation.
The team remains responsible for the submitted system and its results.

**Safeguards on the development side.** The development assistant never read the test-label files or the API key
file. Routing in the code is based on data structure only, and a test (`tests/test_hygiene.py`) checks the package
for task and dataset names.

**Provenance of results.** Every reported result comes from a complete, unattended run of the frozen `v1.0`
agent. No one, person or AI tool, edited code, chose experiments or selected the final model during those runs.

## 3. Review responsibilities of each member

The work was divided into four equal parts that follow the stages of the pipeline (and the four parts of the final
presentation). Each member reviewed the AI-assisted code for one part, ran its tests, checked its behaviour in the
final runs' logs, and took on one shared project task.

- **Yuu Jing Xin: task intake.** Reviewed loading and the task-description cross-check, structure detection,
  data profiling, sealing of the test set and fold construction (`parsecheck.py`, `task.py`, `structure.py`,
  `profile.py`, `seal.py`, `folds.py`). Shared task: questions to and rulings from the TA (pooling the training and
  validation splits, the off-peak pricing basis). Can explain why the test features are sealed before any model is
  trained and why headline pairs are grouped by connected component when forming folds.
- **Talal Idris Rai: floor and escalation.** Reviewed the structure-routed floor, the model menu and its resource
  checks, and the escalation from an inexpensive probe to large fine-tunes with the proposer and critic (`menu.py`,
  `ladder.py`, `pipelines/`, `encoders.py`, `heavy_decision.py`). Shared task: hardware setup and operating the final
  runs on the RTX 4090. Can explain why a probe must beat the floor by more than one paired standard error before
  any large fine-tune is considered.
- **Gianluca Wu: search, selection and packaging.** Reviewed the planner loop, the paired promotion gate, the
  one-SE selection rule and holdout check, stacking, and packaging and verification (`planner.py`, `analyst.py`,
  `evaluate.py`, `selection.py`, `stack.py`, `package.py`). Shared task: checking the cost ledger and the token
  recount for compliance with the CNY 20 budget. Can explain why the gate promotes on a lower confidence bound of the
  paired gain rather than on the mean.
- **Haardhik Manojkumar Aarani: evidence and safety.** Reviewed the LLM-free ablation, the fault-injection suite,
  the sandbox and watchdog, and the scrubbing of task identifiers from prompts (`faults/`, `sandbox.py`,
  `watchdog.py`, `hygiene.py`, `random_policy.py`, `portfolio.py`). Shared task: scoring the designated test sets
  once after the model lock and checking the report's numbers against the run records. Can explain how the agent
  keeps running on the LLM-free ladder during an API outage.
