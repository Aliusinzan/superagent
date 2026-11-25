# Final presentation: "The Journey of a Task" (speaker guide)

**Deck:** `SuperAgent_final_presentation.pptx` (built by `build_slides.py`; its speaker notes are taken from this file,
so edit here and rebuild). **Talk length: 7:30**, Q&A afterwards.

The talk follows **one task** as it travels through SuperAgent, from a raw folder to a verified `predictions.csv`.
Each speaker carries the task through one leg of the trip and hands it to the next.

**This guide assumes you have never read the code.** Read it in this order:

1. **Part 1, the primer.** Every speaker reads all of it. It explains the ten words the whole talk uses.
2. **Your own slides in Part 3.** Learn the "Say this" script (it is short on purpose), then the "What this means"
   box, which is what you need for Q&A, then the questions.
3. **The other carriers' slides, once.** You are the backup answerer for one of them (see Part 4).

How each slide is laid out below:

- **On the slide**: what the audience reads. Don't read it out; point at it.
- **Say this**: the script. About 130 words per minute, so a 45-second slide is about 95 words. Learn it close to
  word for word; the timing has no slack.
- **What this means**: the elaboration. Not said aloud; it's what lets you answer follow-ups instead of reciting.
- **If they ask**: the likely questions, with short answers you can actually say.

**Running example:** the coupon task (tabular, released task 1). Every number here is pre-freeze development
evidence. **[V1]** marks a number that must be replaced with the `v1.0` run before Dec 3.

---

## Part 0: The split and the clock

| Speaker | Role | Leg of the journey | Slides | Time |
|---|---|---|---|---|
| **0** | Intro only | "Here is the problem, here is the task we'll follow" | 1 | 0:30 |
| **A** | Carrier 1 | **Arrival and the safety net**: the task gets understood and a valid answer exists | 2–4 | 2:10 |
| **B** | Carrier 2 | **The thinking loop**: the agent improves the answer one tested idea at a time | 5–7 | 2:10 |
| **C** | Carrier 3 | **Choosing, shipping, proving**: pick, package, prove, what we learned, what's next | 8–13 | 2:40 |
| | | **Total** | 13 + backup B1 | **7:30** |

Per-slide targets: 1 **0:30** · 2 **0:40** · 3 **0:45** · 4 **0:45** · 5 **0:40** · 6 **0:50** · 7 **0:40** ·
8 **0:35** · 9 **0:35** · 10 **0:35** · 11 **0:20** · 12 **0:30** · 13 **0:05**. B1 is shown only in Q&A.

**If you are running long** (check the clock at the handoffs: A→B at 2:40, B→C at 4:50):
1. C skips slide 11 (benchmark) with one line: "the benchmark is on the slide: every task beats its floor".
2. On slide 12, C doesn't explain the five "why not" tiles; they're on the slide.
3. A and B drop the last sentence of each script.

Never cut the paired gate (slide 6) or the floor (slide 4): they are the two ideas the whole design rests on.

---

## Part 1: The primer (every speaker reads this)

You only need these ten ideas. If you can explain them to a friend, you can survive the Q&A.

### 1. What a "classification task" is
We get a table (or texts, or images) where every training row has a **label**, for example "accepted the coupon:
yes/no". We also get **test rows without labels**. The job is to predict the label for every test row and write it
to `predictions.csv`. The course scores those predictions against the hidden true labels.

### 2. The agent
SuperAgent is a Python program. You type **one command**, `superagent run <task_dir> --out <run_dir>`, and it does
everything itself: reads the data, tries models, picks one and writes the answer. **No human touches it during the
run.** That is graded directly ("autonomy").

### 3. Folds and cross-validation (CV)
We can't see the test labels, so how do we know if a model is good? We **hide part of our own training data from
ourselves**. Split the training rows into 5 equal chunks (**folds**). Train on 4, test on the 5th, and repeat 5
times so every chunk gets a turn. The average score is the **CV score**. Think of it as five practice exams made
from our own homework. (Slide 3 draws exactly this.)

### 4. Out-of-fold (OOF) predictions
Through those 5 rounds, every training row gets predicted exactly once, by a model that never saw it. Those
predictions are the **OOF predictions**. They are "honest" predictions we can safely learn from later, for example
to tune a threshold or to combine models.

### 5. The holdout
Before anything else, we lock away **10% of the training rows** (15% if there are fewer than 5,000 rows). No
experiment ever sees them. They are used **once**, at the very end, as a final sanity check. It is a sealed envelope
we open on the last day.

### 6. The floor and the incumbent
The **floor** is a simple, reliable model we train first, with no AI involved. It guarantees we always have a valid
answer. The **incumbent** is "the best model so far". At the start the floor *is* the incumbent. Every new idea has
to beat the incumbent to replace it.

### 7. The paired gate (the most important idea in the talk)
A new model replaces the incumbent only if it wins **on the same 5 folds**. For each fold we take *new score minus
old score*, which gives 5 differences. We then ask: "even in a pessimistic reading of these 5 differences, is the
gain still above zero?" Technically, the lower end of an 80% one-sided t-interval of the mean difference must be
above 0.

*Why "paired"?* Some folds are just harder than others. Comparing the two models on the **same** fold cancels that
out, like comparing two students on the same exam paper instead of different ones. This is what stops the agent from
fooling itself with lucky noise.

### 8. SE (standard error)
SE is "how much would this score wobble if we reran it with slightly different data?" A CV of 76.1 with SE 0.3
means "about 76, give or take 0.3". When two models are within one SE of each other, they are basically tied.

### 9. The LLM and its two sizes
The LLM is DeepSeek, called through one file (`llm.py`). It has a bigger, smarter, pricier model (**pro**) and a
smaller, cheaper one (**flash**). The LLM **suggests** ideas and writes small pieces of code. It **never** picks
the final model, never sees test labels and never sees raw data rows, only summaries.

### 10. The sandbox
Every experiment, and especially every piece of LLM-written code, runs in a **separate process** with a memory
limit, no internet and a timeout. If it crashes or hangs, it dies alone, and the main program carries on.

### Bonus words you'll hear
- **Hypothesis**: a written guess with a reason, like "class 3 is often missed; reweighting it should add 1.5
  points". It ends up confirmed, refuted or inconclusive.
- **Ensemble / stacking**: combining several models' predictions into one, usually better, prediction.
- **Mixture of experts (MoE)**: several specialist models plus a "receptionist" that decides, *for each input*,
  which specialist to trust. Speaker C explains it.
- **Ablation**: switching one part of the system off and measuring how much worse it gets. That measures what the
  part contributes.

---

## Part 2: The running example and the numbers on the slides

The coupon task is a table. Each row describes a situation and the label is yes/no. (Read the first lines of the
task's README so you can say in one sentence what is being predicted.) The floor model scored **CV 75.51** [V1].
The LLM's ideas raised that to **CV 76.13** [V1] with a feature called `match_lookup`, and that is the model the agent
shipped. The rest of the talk is the story of how it got from 75.51 to 76.13 without a human.

**Every number in the deck, and where it comes from** (all pre-freeze; know the source of any number on your slides):

| Number | Slide | Source |
|---|---|---|
| Coupon floor 75.51 ± 0.44, shipped 76.13, gate +0.61 / lower bound +0.49 | 4, 6, 8, 11 | sessions 44b/46 (running example) [V1] |
| Floor on 5 tasks: coupon 75.51, headlines 68.17, p03 83.58, p05 95.59, p07 76.37 | 4 | s69 ablation (released), s71 Gate 2 (practice) |
| Ablation gains over the floor: coupon ladder +0.65, random 0.00, full +0.62; headlines ladder +4.83, random +4.69, full +5.52; naive −0.87 / −17.80 | 10 | s69 LLM-free ablation; full agent = coupon s44b/46, headlines s70 base (73.69) [V1] |
| Benchmark floor → shipped: coupon 75.51 → 76.13, headlines 68.17 → 73.69, p03 83.58 → 85.43, p05 95.59 → 96.23, p07 76.37 → 81.05 | 11 | as above; p03 and p07 are macro-F1, the rest accuracy [V1] |
| Practice-run cost CNY 0.50 · 0.52 · 1.36 | 9 | s71 Gate 2 (p05, p03, p07) [V1] |

Run-to-run spread is about 0.4–0.8 points, so trust large differences, not the second decimal.

---

## Part 3: The talk

### Speaker 0: Introduction (0:30)

#### Slide 1: One command, any classification task (0:30)

**On the slide**
- *"A safe answer in minutes, then an LLM that may only replace it by beating it on the same folds."*
- `superagent run <task_dir> --out <run_dir>`
- Chips: unseen task · tabular / text / image / mixed · no human help · ≤ RMB 20 per task
- Tile mosaic (decoration; the lit tiles name pipeline stages)

**Say this** (~61 words)
> "Good morning. We built one agent that solves a classification task it has never seen, in tables, text, images
> or a mix, on its own. Our idea in one line: get a safe answer in
> minutes, then let the AI replace it only by beating it fairly, on the same tests. We'll follow one real task,
> coupon, from folder to answer."

**Handoff**
> "A folder just landed on the agent's disk. [A], what happens first?"

**What this means**
- "One command" matters for grading: autonomy (7 points) is judged on the agent running end to end with no human.
- "Beating it fairly" is the paired gate (primer 7). Everyone should be able to say that in one sentence.
- The strip of 16 tiles at the bottom of every later slide is the pipeline; the lit tiles are the current speaker's
  leg. You can point at it at each handoff.

**If they ask**: answer in one line, then pass it to the right carrier (Part 4).

---

### Speaker A: Arrival and the safety net (2:10)

> The question your leg answers: **"What is this task, and how do we make sure we never end up with nothing?"**

#### Slide 2: Understanding the folder (0:40)

**On the slide**
- Three rows of tiles, each read left to right: folder → rule-based reader → TaskSpec built; reader fails? → LLM
  writes `load()` → behind gates; README → one cheap LLM call → **Disagree? Rules win**
- The TaskSpec "ID card": type tabular · target yes / no · id detected · classes 2 · metric accuracy

**Say this** (~87 words)
> "The folder could hold CSVs, parquet, images or a zip. A rule-based reader turns it into one task spec, an ID card:
> data type, target, ID column, classes and metric. If the reader fails, the LLM writes a small loader, but it only
> sees file names and first lines, and it runs in a sandbox behind a contract check. Then one cheap LLM call reads the
> README. If it disagrees with the rules, the rules win, because a hallucinated metric would optimise the wrong thing
> for hours."

**What this means**
- `TaskSpec` is the "ID card" every later stage reads. Get it wrong and everything after is wrong, which is why it's
  built by predictable rules first.
- The LLM is a second opinion, not the boss: rules are predictable, the LLM can make things up. A disagreement is
  logged as a warning, which is also evidence for the report.
- Loader synthesis is the fallback for unknown formats. Its contract: row counts match, no missing labels, at least
  two classes. Files that look like test labels are hidden from it.
- An unknown metric name stops the run **at minute 0** with a clear error, instead of at hour 3 (fault case 12).

**If they ask**
- *"What if the format is something weird?"* → "Loader synthesis: the LLM writes a `load()` function from file names
  and the first few lines only, and its output must pass a contract check before we trust it."
- *"Does the agent know it's the coupon task?"* → "No. There is no task-name logic anywhere, and a test greps the
  code and prompts for task names. It only sees the data's shape."

#### Slide 3: Looking before leaping (0:45)

**On the slide**
- Four cards: **Structure** (pairs, groups, ordinal levels, missing-as-signal; statistics only) · **Profile** (fact
  sheet, leak suspects dropped, the only view the LLM gets) · **Seal** (test labels never enter the run folder;
  SHA-256 manifest) · **Folds** (5 folds + locked 10% holdout; groups stay in one fold)
- The fold grid: rounds R1–R5, one fold validates per round, grey 10% holdout untouched

**Say this** (~91 words)
> "Before any model, the agent studies the data. Structure uses statistics only, never column names, to find pairs
> and repeating groups. Profile writes a short fact sheet and drops columns that
> might leak the answer. That fact sheet is all the LLM ever sees. Seal: test labels never enter the run folder, and
> every input is fingerprinted. Then folds: we lock away 10% as a holdout and split the rest into five. Each
> round validates on one fold and trains on the other four: five practice exams from our own homework."

**What this means**
- **Leak**: a column that accidentally contains the answer, like an ID that sorts by label. It makes CV look amazing
  and test scores terrible, so leak suspects are dropped.
- **Grouped folds**: if the same entity appears in many rows, all its rows go in the same fold. Otherwise the model
  "recognises" entities instead of learning patterns, and the CV score lies. Slide 10 shows how much this matters:
  without structure routing the headlines floor falls by 17.8 points.
- **Hash / manifest**: a fingerprint of each file. Change one byte and the fingerprint changes. `verify` re-checks
  them at the end (slide 9): our proof that nothing touched the inputs.
- The grid is primer ideas 3–5 in one picture: every row gets predicted once by a model that never saw it (OOF).

**If they ask**
- *"Can the agent see test labels?"* → "No. They are never copied into the run folder, only test *features* are,
  and only the final predictor reads those."
- *"Why not just use random folds?"* → "If rows share an entity, random folds leak information between training and
  validation and the CV score lies. Structure decides the split."

#### Slide 4: The floor: a valid answer, guaranteed (0:45)

**On the slide**
- Tabular → LightGBM · Text → TF-IDF + logistic regression · Image → frozen DINOv2 + logistic regression
- **0** LLM calls · **< 1 min** to the first `predictions.csv`
- Coupon floor **75.51** (CV accuracy ± 0.44) [V1]
- "API down? Key revoked? GPU out of memory? The floor still ships."
- Chart: **expected floor on every benchmark task**: coupon 75.51 · headlines 68.17 · p03 83.58 · p05 95.59 ·
  p07 76.37

**Say this** (~74 words)
> "Now the safety net: the floor. From the data type alone, the agent trains a simple, proven model: LightGBM for
> tables, word counts with logistic regression for text, frozen DINOv2 features for images. Zero LLM calls, and a
> valid predictions file in under a minute. Coupon's floor is 75.51. The chart shows the floor on all five benchmark tasks: that's the worst case we accept.
> Later stages can only replace it, by beating it."

**Handoff**
> "So we have a safe 75.5. [B], how does the agent beat it?"

**What this means**
- **Why it matters for grading:** performance is ranked against other groups, and even the bottom quarter earns
  1.5 of 4 points per task, while no valid predictions earns 0. Valid predictions on all three tasks therefore
  secure about 4.5 of the 12 performance points. The floor is that guarantee.
- **"Expected floor"**: the chart is the score we can count on even if every later stage fails. Two released tasks
  plus three practice sets, one per modality (p03 text, p05 image, p07 tabular). p03 and p07 are scored by
  macro-F1, the rest by accuracy.
- "Frozen DINOv2": a vision model someone else already trained. We use it as-is to turn each image into numbers and
  fit a simple model on those numbers.
- Out of GPU memory → the floor reruns on the CPU. The safety net is not allowed to fail.
- Floor build time: coupon 0.2 min, headlines 0.7 min (s69).

**If they ask**
- *"Why not let the LLM pick the first model?"* → "Then a broken API means no answer. The floor makes the worst case
  'a decent model', not 'nothing'."
- *"Is 75.51 good?"* → "It's the bar. The interesting part is what the agent does to beat it, and that's next."

---

### Speaker B: The thinking loop (2:10)

> The question your leg answers: **"How does the agent get better, and how do we know the AI is doing real work?"**

#### Slide 5: Before the first round (0:40)

**On the slide**
- **01 Schema engineer**: reads column names, README and top values, proposes features; each must earn its place
  (bundle → drop f3: score falls, keep f3 → drop f5: no change, drop f5)
- **02 Analyst**: reads the fact sheet and floor result → H1, H2, H3 → planner queue
- Callout: coupon's schema engineer flagged `lookup_candidates`, the seed of the winning `match_lookup` idea

**Say this** (~86 words)
> "The search starts with two warm-up calls. The schema engineer reads column names and the README and proposes new
> features. We test the bundle, then drop each feature one at a time: if the score doesn't fall, the feature goes.
> The analyst reads the fact sheet and writes up to three hypotheses, each a guess with a reason, for the planner's
> queue. Both are cached, so a restart never pays twice. On coupon, the schema engineer flagged lookup candidates.
> Remember that: it becomes the winning idea."

**What this means**
- **Feature**: a column the model can learn from. A new feature is a new column computed from existing ones.
- **Leave-one-out**: remove one ingredient and see if the dish gets worse. If it doesn't, that ingredient wasn't
  helping. The tile rows on the slide are exactly this test.
- **Hypothesis**: a written guess with a reason and a predicted gain. Writing it down first is what makes the log
  (`hypotheses.jsonl`) evidence of reasoning rather than a list of tries.
- These run **once per run**, and their results are saved, so a crash and restart doesn't pay for them twice.

**If they ask**
- *"Isn't reading column names the same as knowing the task?"* → "It reads what's in the folder, like any data
  scientist would. What's banned is *us* hard-coding behaviour per task. No task name is ever used to choose
  behaviour."

#### Slide 6: One round of the planner (0:50)

**On the slide** (six tiles in a loop)
1. **Sees**: fact sheet · top 5 · last 3 tries · failures · budget · diagnostics
2. **Proposes ×2**: two blind calls, each a hypothesis with evidence + predicted gain
3. **Menu**: admits or refuses, and says why
4. **Sandbox**: own process, memory cap, no network
5. **Paired gate**: same 5 folds; pessimistic lower bound of the gain must be > 0
6. **Written down**: confirmed / refuted / inconclusive, fed into the next round

Result card: `match_lookup` **+0.61**, lower bound +0.49 > 0 → **confirmed**, CV 75.51 → 76.13 [V1] ·
`entity_rate` refuted, never retried

**Say this** (~94 words)
> "This is the heart of the agent. In one planner round, the LLM sees a compact summary, including diagnostics of
> where the current best model fails. It proposes twice, in two blind calls, each a hypothesis with a predicted
> gain. The menu admits or refuses each proposal and says why. The winner runs in a sandbox. Then the paired gate:
> on the same five folds, is the gain still above zero when read pessimistically? match_lookup gained 0.61, lower
> bound plus 0.49: confirmed, CV 76.13. entity_rate made things worse; it was refuted and never retried."

**What this means**
- **Paired gate, step by step:** per fold, new score minus old score → 5 differences → the lower end of an 80%
  one-sided t-interval of their mean must be above 0. "+0.49" means even the pessimistic reading gains half a point.
  "Paired" cancels fold difficulty, like comparing two students on the same exam paper.
- **Diagnostics**: a report card of the current best model: which classes it misses, which pairs it confuses,
  whether its confidence is honest, which slices of data it's worst on. This is what makes proposals targeted.
- **Menu**: a whitelist of experiment types (model families and their settings). The LLM orders from a menu instead
  of walking into the kitchen. A refusal reason goes back into the next prompt, so the planner learns.
- **Why two proposals?** One call tends to repeat its first instinct; two blind calls give more variety.
- **Stop rules** the LLM can't override: two "stop" answers, four failed rounds in a row, 80% of the time budget, or
  90% of the cost cap.

**If they ask**
- *"Isn't this just AutoML with a chat wrapper?"* → "AutoML tries a fixed grid. Our planner reads *why* the model is
  failing and proposes a targeted fix, and every decision and its outcome is logged in `hypotheses.jsonl`. The
  ablation on slide 10 measures what the LLM adds."
- *"What does 'lower bound +0.49' mean?"* → "Even pessimistically, the gain is about half a point. The gate needs
  that lower bound to be above zero."

#### Slide 7: When the menu isn't enough: codegen (0:40)

**On the slide**
- Six gates: **Parse** (no open / eval) → **Imports** (allow-list) → **Dry run** (2% of rows, ≤ 60 s) →
  **Shape + rows** (row-independent) → **Full CV** → **Paired gate**
- "Gate fails → last 40 lines of the error, up to 3 repairs; every attempt saved"
- Cards: the LLM writes ONE function, `make_features(df)` or `augment(X, y)` · ≤ 3 repairs, ≤ 3 codegen
  experiments per run, sandbox · LLM unavailable? default ladder, same gate; fault case 7 recovered in ~11 min

**Say this** (~84 words)
> "When the menu isn't enough, the LLM may write code, but only one function: one that adds columns, or one that
> adds rows. It must pass six gates: parse, allowed imports, a two-percent dry run within a minute, shape and row
> checks so it can't peek at other rows, full cross-validation, then the same paired gate. A failure sends back the
> error, with up to three repairs. And if the LLM is down, a fixed default ladder runs through the same loop and
> gate."

**Handoff**
> "After a dozen rounds we have a leaderboard of candidates. [C], which one ships?"

**What this means**
- **Row-independence check**: run the function on the whole sample and on two halves separately. If the results
  differ, it was looking at other rows, which could leak information, so it's rejected.
- **Why only three codegen experiments**: it's the most expensive and riskiest action, so it's rationed.
- **Default ladder**: a pre-written list of sensible next experiments, chosen from the data type only. The autopilot
  when the AI pilot is missing. The run keeps improving either way.
- Every attempt, failed or not, is saved: that's evidence for the autonomy grade.

**If they ask**
- *"Could generated code delete files or go online?"* → "It's blocked at several layers: banned built-ins like
  `open` and `eval` at the parse gate, an import allow-list, and a sandbox with a memory cap and no network."
- *"What happens during a 10-minute API outage?"* → "The ladder runs meanwhile and the planner is retried after a
  few minutes. In fault case 7 it recovered in about 11 minutes."

---

### Speaker C: Choosing, shipping, proving (2:40)

> The question your leg answers: **"Which model wins, why should anyone trust it, and what would we do next?"**

#### Slide 8: Picking the winner (0:35)

**On the slide**
- Step 1 **Stacker**: combines the best models' honest out-of-fold predictions; must pass the gate too
- Step 2 **Selection**: the simplest candidate within 1 SE of the best wins
- Step 3 **Holdout, opened once**: drops > 2 SE below CV? fall back to the floor
- Simplicity ladder: linear < **gbdt** < embed < finetune < stack
- "A fixed rule picks the final model, not the LLM": coupon shipped `match_lookup` · gbdt · **CV 76.13** [V1]

**Say this** (~71 words)
> "Three steps pick the winner. The stacker combines the best models using only out-of-fold predictions, and it must
> pass the gate too. Selection takes the simplest model within one standard error of the best: a tie goes to the
> safer model. Then we open the holdout once; a big drop sends us back to the floor. A fixed rule decides, not the
> LLM. Coupon shipped match_lookup, a gradient-boosted model, at 76.13."

**What this means**
- **Stacking**: a committee of models, where a small model learns how much weight each member's vote gets. It
  learns only from OOF predictions, so it never trusts a prediction a model made on data it had seen. Slide 12
  builds on this idea.
- **Why the simplest within 1 SE?** Within one SE the scores are statistically tied, and the simpler model is the
  safer bet on unseen data. The ladder on the slide is the order of "simple".
- **Why a holdout if we already have CV?** After dozens of experiments, CV itself can be slightly overfit: we picked
  the winner *because* it scored well there. The holdout is data we never chose anything on.
- The candidates are the floor plus every confirmed experiment, nothing else.

**If they ask**
- *"How do you avoid overfitting to CV with so many experiments?"* → "Three layers: the paired gate, then the
  simplest within one SE, then a one-time holdout check against the floor."

#### Slide 9: Shipping it, and why you can trust it (0:35)

**On the slide**
- **Ship**: `predictions.csv` + `predict.py`, a standalone predictor with no LLM, rerun in a fresh process and
  diffed. Gate 2: identical on 3 of 3 practice runs.
- **Verify**: `superagent verify` re-hashes every input, checks the output files and the cost ledger. verify ok on
  every Gate 2 and ablation run.
- **Cost governor** bar: pro model → flash at 75% → planner stops at 90%; caps 16 per attempt · 18 per task under
  the course's 20 RMB; practice runs cost CNY 0.50 · 0.52 · 1.36 [V1]
- **Resume + faults**: watchdog restarts up to 3×, cached LLM answers replayed (no double billing), 14 injected
  faults

**Say this** (~75 words)
> "Shipping: a predictions file plus a standalone predict.py with no LLM. We rerun it in a fresh process and diff
> the output; one mismatch fails the run. Verify re-checks every input hash and the cost ledger. The governor switches to the cheaper model at 75% and stops the planner at 90%. Practice
> runs cost under 1.40 yuan each. And if the process is killed, it resumes and replays cached answers, tested
> against 14 injected faults."

**What this means**
- **Ledger**: a receipt book. One line per AI call: model, tokens the API reported, price at the official Oct 21
  rate (DeepSeek off-peak).
- **Governor**: an automatic spending limit. It checks the *worst-case* cost of the next call before sending it.
  Our caps (16 / 18) sit below the course's 20 for margin.
- **Why replay from cache matters**: without it, a restart would ask the AI the same questions again and pay again.
- The 14 faults include API outages, a revoked key, a kill mid-run, running out of memory, corrupt images and a
  two-million-row table.

**If they ask**
- *"How are cached tokens and retries counted?"* → "Cache hits are charged at the full input price, and every retry
  that reported usage is counted. Those are the TA's rules from Nov 19."
- *"Why does your cost differ from the platform bill?"* → "We use the official list prices the course specifies.
  The platform has its own prices, but the token counts must agree within 5%."

#### Slide 10: What each part adds: the ablation (0:35)

**On the slide**
- Two charts, gain in CV points over each task's own floor [V1]:
  coupon (floor 75.51): fixed ladder +0.65 · random search 0.00 · full agent (LLM) +0.62;
  headlines (floor 68.17): ladder +4.83 · random +4.69 · full agent +5.52
- Naive baseline (no structure routing): coupon −0.87 · headlines −17.80
- "Structure routing matters" · "Breadth matters: random ran 31 experiments vs the ladder's 7 and nearly tied it"

**Say this** (~70 words)
> "The ablation switches parts off and measures the gain over the floor. On headlines, the full agent gains five and
> a half points, and structure routing matters most: without it the floor falls by almost eighteen. On coupon, the
> full agent and the LLM-free ladder are tied within noise; the LLM's value there is that it invented match_lookup
> itself. And random search nearly tied the ladder: breadth of search matters."

**What this means**
- **Read the bars as "gain over this task's floor"**: each comparison stays within one task and one protocol, which
  is fairer than comparing raw scores across runs.
- **Be honest about coupon**: +0.65 vs +0.62 is a tie (SE ≈ 0.4–0.5). The ladder is a hand-written list; the
  LLM had no list and *found* a feature (`match_lookup`) nobody wrote for it. That is the autonomy point.
- **Naive** = the first floor with plain stratified folds and library defaults. On headlines (text pairs) grouping
  pairs correctly is worth 17.8 points, far more than any model choice.
- **Random search**: 31 experiments in the time the ladder ran 7. In an earlier pre-freeze run (s32) it even beat
  the ladder, 74.93 vs 73.42; in s69 it was 72.86 vs 73.00. Lesson: search breadth matters.
- Sources: arms from the s69 LLM-free ablation (one seed); full agent from coupon s44b/46 and headlines s70.

**If they ask**
- *"Why did random search beat your ladder in one run?"* → "More experiments, 31 against 7, over the same allowed
  choices, found a better fine-tune setting, and the gate kept it. It argues for search breadth, not for random
  over the planner."
- *"So does the LLM help at all?"* → "On headlines it's the best arm. On coupon it ties the ladder but found the
  winning feature on its own, and the paired gate confirmed that gain on the same folds."

#### Slide 11: Benchmark: every task beats its floor (0:20, cut first if long)

**On the slide**
- Chart: points gained over the floor by the shipped model: coupon +0.62 · headlines +5.52 · p03 +1.85 ·
  p05 +0.64 · p07 +4.68 [V1]
- Table, floor → shipped: coupon 75.51 → 76.13 · headlines 68.17 → 73.69 · p03 text 83.58 → 85.43 ·
  p05 image 95.59 → 96.23 · p07 tabular 76.37 → 81.05
- "Gate 2: exit 0 + verify ok, standalone predictions identical"

**Say this** (~44 words)
> "Across five tasks, two released and three practice sets, one per modality, the shipped model beats its own floor
> every time: from about half a point on coupon and images to five and a half on headlines. Every run exited
> cleanly and passed verify."

**What this means**
- These are CV scores, not test scores: released-task test labels are read only after the model lock.
- The gains are smallest where the floor is already strong (p05 images at 95.6%) and largest where structure and
  fine-tuning help (headlines, p07). That's the expected pattern, not a weakness.
- Practice sets show generality: one per modality, none of them seen during design.

**If they ask**
- *"What's your test score?"* → "Each final set is scored once, after the model lock. [Read the V1 results.]"

#### Slide 12: What we'd build next: a mixture of experts (0:30)

**On the slide**
- **Today, the stacker**: a committee with fixed voting weights for every input · **Next, a mixture of experts**:
  a receptionist that picks a specialist per input
- Path: diagnostics find a weak spot → planner opens a hypothesis → gate model learns when to defer → **same paired
  gate**
- Why not shipped: timing · the safe version exists · fold noise (SE ≈ 0.3) ≈ the hoped-for gain · the planner
  should propose it, not us · crash risk on the unseen task

**Say this** (~65 words)
> "Next, we'd build a mixture of experts. Our stacker is a committee with the same weights for every input; a
> mixture of experts adds a receptionist that picks a specialist per input. Diagnostics already find weak spots, so
> the planner could propose a specialist, judged by the same paired gate. We didn't ship it: fold noise is about as
> large as the gain we'd expect."

**What this means: the mixture of experts, explained from zero**

*The analogy.* A hospital doesn't have one doctor see every patient. A receptionist (**the gate**) looks at each
patient and sends them to a cardiologist, a dermatologist or a GP (**the experts**). In machine learning: experts
are several models, each good at part of the problem; the gate is a small model that outputs "trust expert 1 at
70%, expert 2 at 30%" for each input; the prediction is the gate-weighted mix.

| | Our stacker (today) | Mixture of experts (next) |
|---|---|---|
| Who combines | A logistic regression over the models' OOF predictions | A gate model plus specialist models |
| Weights | **The same for every input** | **Change per input** |
| Analogy | A committee with fixed voting weights | A receptionist routing each patient |
| Data it needs | Little | More: it must learn *where* each expert is good |
| Risk of overfitting | Low | Higher, especially on small data |

*The five reasons we didn't ship it* (one tile each on the slide):
1. **Timing.** A new model family means new code, gates, tests, fault cases and an ablation rerun, all in the week
   before the freeze.
2. **The safe version exists.** The stacker *is* a fixed-weight combination of experts. The per-input gate is
   exactly where the risk is.
3. **It probably wouldn't pass our own gate.** Learning a gate needs cross-validation inside cross-validation. On
   coupon the fold noise (SE about 0.3) is about as big as the gain we'd hope for, so the honest result would likely
   be "inconclusive".
4. **Autonomy.** A hand-built MoE is our design, not the agent's decision. The right version is the planner
   proposing a specialist because diagnostics show a weak spot.
5. **Risk on the unseen task.** A valid prediction on every task is worth more than a fraction of a point.

*The future version, step by step:* `diagnostics.py` reports a weak slice ("40% of errors are A mistaken for B")
→ the planner opens a hypothesis → a new menu family trains the specialist inside the same 5 folds → a small gate
over the incumbent's and specialist's OOF predictions learns when to defer → the same paired gate and selection rule.
If it loses, it's recorded as refuted, which is also evidence. The original design document already listed "a
specialist model for a confusion pair" as a hypothesis the planner may open: planned, never built.

**If they ask**
- *"Isn't your stacker already a mixture of experts?"* → "It's the simple cousin. The weights are the same for every
  input, while an MoE's weights depend on the input." (Show backup B1 if they want the picture.)
- *"Would it have improved your score?"* → "Maybe a little on bigger datasets with clear weak slices. On small ones
  the gate would most likely refuse it, which is the system working as intended."

#### Slide 13: A folder in. A verified file out. (0:05)

**On the slide**
- "A folder in. A verified file out. Every decision written down."
- Three owner tiles, A / B / C, with the topics each takes in Q&A · "Thank you. Questions?"
- The full 16-stage strip, all lit

**Say this** (~20 words)
> "A folder in, a verified file out, every decision written down. Thank you. Questions go to whoever carried that
> part."

**What this means**
- The slide stays up for the whole Q&A: the tiles tell the examiners (and you) who answers what.

#### Slide B1 (backup, not counted): Mixture of experts in one picture

**On the slide**: input row → gate (weights per row) + expert 1 (incumbent) + expert 2 (specialist) → weighted
mix → same paired gate vs the incumbent

**Say this** (only if asked)
> "The gate looks at each row and decides how much to trust the general model versus the specialist. Everything
> after the mix is our existing pipeline: same folds, same gate, same selection."

---

## Part 4: Q&A ownership

Understanding is graded through Q&A (5 of the 12 presentation points), so each question goes to the speaker who
carried that leg. Slide 13 shows this split on screen.

| If they ask about... | Answers | Backup |
|---|---|---|
| Unknown formats, README parsing, leakage, test-label isolation, folds, why the floor needs no LLM | **A** | C |
| Why it isn't just AutoML, hypotheses, diagnostics, codegen safety, LLM outages, the ladder | **B** | A |
| Final model choice, overfitting to CV, cost accounting, crashes and resume, the ablation, the benchmark, **mixture of experts** | **C** | B |
| The task, the constraints, the overall idea | **0** (one line), then hand to A/B/C | |

**Rules for answering when you're unsure:**
1. Repeat the question in one line. It buys you a few seconds and checks you understood it.
2. Answer with the idea from the primer, not with code details. The "What this means" boxes are your material.
3. If you really don't know: "Good question. [Name] built that part, they'll take it." Never guess numbers.

More questions with short answers are in `mock_qa.md`. Each speaker learns the rows for their own leg.

---

## Part 5: Rehearsal plan (Nov 26–30)

| Day | What | Who |
|---|---|---|
| 1 | Everyone reads Part 1 aloud; each person explains one primer idea in their own words | all |
| 2 | Each speaker performs their slides with a stopwatch against the per-slide targets in Part 0 | 0, A, B, C |
| 3 | Cross-questioning: each carrier is asked 5 questions on **another** carrier's leg | all |
| 4 | Full run-through with the deck, aiming at 7:15 (15 s of margin), then 10 minutes of Q&A from `mock_qa.md` | all |
| 5 | Swap in [V1] numbers (Part 2 table + `DATA` in `build_slides.py`), rebuild, one last timed run | all |

## Checklist before Dec 3

- [ ] Put names on Speaker 0 / A / B / C (here, in `slides_outline.md` and on slide 13 if wanted).
- [ ] Replace every **[V1]** number with the `v1.0` runs: Part 2 table here and `DATA` in `build_slides.py`, then
      rebuild the deck (`uv run --no-project --with python-pptx python docs/deliverables/build_slides.py`).
- [ ] Write one sentence on what coupon predicts (from its README) into Part 2.
- [x] Journey diagram as a "you are here" strip on every slide (done in the deck).
- [x] Backup slide B1 (done in the deck).
- [ ] Time a full run-through: total ≤ 7:30, each speaker within ±10 s of their target.
