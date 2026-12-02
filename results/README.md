# Final results (`v1.0`, released tasks)

Both runs were made from tag `v1.0` (commit `a62c936`, code = `fad16fe`) on a rented RTX 4090 (Ubuntu 22.04, 24 GB),
one after the other, by [`final_chain.sh`](final_chain.sh): LLM smoke test, then for each task
`superagent run <task> --out <run> --strategy hybrid+ --budget-min 720 --watchdog`, `superagent verify`,
`superagent costs --detail`. Chain timeline: [`STATUS`](STATUS) (start 2026-12-01 22:28, done 2026-12-02 05:14
Beijing time, every step exit 0).

| | in_vehicle_coupon_recommendation | headlines_ctr_clean |
|---|---|---|
| Modality / rows (train, val, test) | tabular, 21 categorical / 8,117, 2,030, 2,537 | text pairs / 8,301, 940, 3,232 |
| Folds | stratified 5-fold, val pooled, 1,015 holdout rows | grouped 5-fold (7,023 pair components), val pooled, 925 holdout rows |
| Floor (deterministic baseline) | GBDT, CV 0.7551 ± 0.0044 | pair TF-IDF, CV 0.6817 ± 0.0061 |
| Final model | `p61`: stack | `p65`: stack of 8 members: fine-tuned DeBERTa-v3-large and e5-large-v2 pair models (x01, x02), frozen-embedding probe (g01), TF-IDF floor, 4 planner experiments (p21, p24, p47, p55) |
| **CV accuracy** | **0.7704 ± 0.0040** | **0.7769 ± 0.0032** |
| Holdout accuracy (overfit guard) | 0.7803 (floor 0.7616) | 0.7773 (floor 0.6778) |
| Selection rule | best is also the simplest within one SE; holdout drop within the guard | same |
| Experiments / hypotheses (confirmed / refuted / inconclusive) | 188 / 185 (4 / 175 / 6) | 91 / 90 (6 / 81 / 3) |
| Planner stop | `max_rounds 180` | 3 rounds in a row with nothing run |
| Wall time | 2 h 30 min | 4 h 15 min |
| LLM calls / cost (official = course cost) | 372 / **CNY 12.56** (platform bill 6.28) | 183 / **CNY 7.06** (platform bill 3.53) |
| K4 token recount vs API usage | input -0.02 %, output 0.00 % | input -0.01 %, output 0.00 % |
| `superagent verify` | ok | ok |
| **Test accuracy** (scored once by the team, 2026-12-02; `test_metrics.json` in each task folder) | **0.7919 ± 0.0081** (2,009 / 2,537; 95 % CI 0.7761–0.8077) | **0.7980 ± 0.0071** (2,579 / 3,232; 95 % CI 0.7841–0.8118) |

## Folder contents (per task)

```
predictions.csv        submission file (id,<label>), one row per test row in test order
run_report.md          the agent's own report: task, validation design, every experiment, final choice
hashes.json            SHA-256 of predictions + every solution file (checked by `superagent verify` and the scorer)
solution/              standalone predictor: predict.py, meta.json, bundled superagent code, model/
                       (headlines: model/ is 6 GB, kept outside git, see solution/MODEL_WEIGHTS.md)
test_metrics.json      test accuracy, written once by scripts/score_test.py (after scoring)
logs/
  run.log              stage-by-stage console log of the run
  costs.txt            `superagent costs --detail` (per purpose, per model, totals)
  verify.txt           `superagent verify` output
  k4_recount/          official-tokenizer recount of every call, per day
  ledger/              llm_calls.jsonl (every call: model, tokens, unit price, CNY) + cached request/response JSON
  run_dir/             the run folder: spec, parse_check, structure, profile, folds, selection, state, watchdog,
                       hypotheses.jsonl, experiments.jsonl, planner*/ (rounds, prompts, decisions), schema/, codegen/,
                       exps/<id>/ (config, cv, result, log of every experiment), report/
```

Binary artefacts of the runs (per-experiment model pickles and out-of-fold arrays, encoder caches, sealed data
copies; 1.1 GB coupon, 9.4 GB headlines) are not in git; the complete run folders are archived outside the repo
(`D:\Superagent\final_runs_v1.0\final\` on the team's main machine). `scripts/collect_final_results.py` rebuilds
these folders from that archive.

## Scoring the test set (once, by the team)

The development assistant never opens the label vault. A team member runs the scorer **once per task**; it refuses
to run a second time (`--force` only to rewrite after a mistake), refuses if any submission file changed since
packaging (`final/hashes.json`), checks that the labelled test file has the same feature rows in the same order as
the task's test file, and writes `test_metrics.json` (accuracy, SE, 95 % CI, confusion counts, CV reference,
SHA-256 of both inputs) into the run folder.

PowerShell, from the repo root (`D:\Superagent\Superagent Main working folder\superagent`):

```powershell
# coupon: labels = y_test.npy (labels in test row order, per the task README)
.venv\Scripts\python scripts\score_test.py D:\Superagent\final_runs_v1.0\final\runs\coupon `
  --labels D:\Superagent\sa_vault\y_test.npy `
  --check-features D:\Superagent\sa_data\tasks\in_vehicle_coupon_recommendation\C_test.npy D:\Superagent\sa_vault\C_test.npy

# headlines: labels = the labelled test.csv (column label_pairwise). Needs the full download (solution/model, 6 GB):
# the hash check reads every solution file.
.venv\Scripts\python scripts\score_test.py D:\Superagent\final_runs_v1.0\final\runs\headlines `
  --labels D:\Superagent\sa_vault\test.csv `
  --check-features D:\Superagent\sa_data\tasks\headlines_ctr_clean\test.csv D:\Superagent\sa_vault\test.csv
```

If a vault file has a different name, point `--labels` at it (a `.csv` needs `--label-col` when its label column is
not named like the prediction column). If `--check-features` fails, the label file does not match the test rows:
do not score with it. Then copy the result into the repo and commit:

```powershell
.venv\Scripts\python scripts\collect_final_results.py D:/Superagent/final_runs_v1.0/final coupon in_vehicle_coupon_recommendation
.venv\Scripts\python scripts\collect_final_results.py D:/Superagent/final_runs_v1.0/final headlines headlines_ctr_clean
```

and fill in the "Test accuracy" row above and in the top-level README.
