# Final presentation, 8 slides (DRAFT, s48; one owner per slide, [TEAM] assigns)

Presentation is 30% of the grade and tests understanding: each owner must explain their slide without notes and
answer the mock Q&A questions for it (`mock_qa.md`).

| # | Title | Content | Evidence source | Owner |
|---|---|---|---|---|
| 1 | One-sentence pitch | "A floor in minutes, then an LLM planner that may only replace it by beating it on the same folds." Task types, limits (RMB 20, 24 h, no intervention). | assignment | [TEAM] |
| 2 | Architecture | The stage pipeline (load ... verify) with the run-folder records; where the LLM roles sit (parse check, schema engineer, analyst, planner, codegen, report); sandbox boundary. | report Fig. 1 | [TEAM] |
| 3 | A decision trace | One planner round end to end: state shown -> hypothesis -> experiment -> paired gate numbers -> next round. Coupon `match_lookup` (+0.61, lower +0.49) or the v1.0 equivalent. | `hypotheses.jsonl`, `exps/*/cv.json` | [TEAM] |
| 4 | Codegen and its gates | One codegen attempt (`make_features` or `augment`): brief, generated code, then the six gates in order: ast, import allow-list, sandboxed dry run on 2% of rows (60 s), shape/row-independence checks, full CV, paired gate; up to 3 flash repairs for gates 1-5; why it is restricted (max 3 per run). | `codegen/attempts.jsonl`, `codegen/<exp>/a<n>/` | [TEAM] |
| 5 | Safeguards | Seal + manifest, paired gate, selection rule + holdout fallback, OOF-only thresholds, resume/watchdog, prompt hygiene, 14-case fault suite. | `seal.py`, `selection.py`, `faults/` | [TEAM] |
| 6 | Ablation | Arms table: naive vs floor vs ladder vs random vs hybrid+ (and without diagnostics); what each part contributes; the honest surprise (random beat the ladder on headlines pre-freeze). | Table 3 [V1] | [TEAM] |
| 7 | Cost and time per task | Per task: CNY official vs platform, calls by role, minutes; governor behaviour; reconciliation with the platform page. | Table 5, `superagent costs` | [TEAM] |
| 8 | Reserved-set results and limitations | r1-r4 scored once; coupon gap; what fails and why; what we would build next. | Table 2, section 6 | [TEAM] |

Backup slides (not counted): fault-suite table; practice ladder timings (all 8 sets within 20 min of a 90-min
budget, s46); unseen-task runbook summary.
