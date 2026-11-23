# Final presentation: "The Journey of a Task" (speaker guide)

The talk follows **one task** as it travels through SuperAgent, from a raw folder to a verified `predictions.csv`.
Each speaker carries the task through one leg of the trip and hands it to the next.

**This guide assumes you have never read the code.** Read it in this order:

1. **Part 1, the primer.** Every speaker reads all of it. It explains the ten words the whole talk uses.
2. **Your own section in Part 3.** Learn the script, then the "what this means" boxes, then the questions.
3. **The other carriers' sections, once.** You are the backup answerer for one of them (see Part 4).

How each slide is laid out below:

- **On the slide**: what the audience reads. Keep it short; the slide is not your notes.
- **Say this**: a script you can learn close to word for word. About 150–180 words per slide, which is about
  70 seconds at a calm pace.
- **What this means**: the plain-English explanation, so you can answer follow-ups instead of reciting.
- **If they ask**: the likely questions, with short answers you can actually say.

**Running example:** the coupon task (tabular, released task 1). Every number here is pre-freeze development
evidence (sessions 44b and 46). **[V1]** marks a number that must be replaced with the `v1.0` run before Dec 3.

---

## Part 0: The split

| Speaker | Role | Leg of the journey | Pipeline stages | Time (12 min talk) | Slides |
|---|---|---|---|---|---|
| **0** | Intro only | "Here is the problem, here is the task we'll follow" | none | ~1 min | 1 |
| **A** | Carrier 1 | **Arrival and the safety net**: the task gets understood and a valid answer exists | `load` → `parse_check` → `structure` → `profile` → `seal` → `folds` → `floor` | ~3.5 min | 3 |
| **B** | Carrier 2 | **The thinking loop**: the agent improves the answer one tested idea at a time | `search`: schema engineer → analyst → planner rounds → diagnostics → codegen → paired gate | ~3.5 min | 3 |
| **C** | Carrier 3 | **Choosing, shipping, proving**: the agent picks a winner, packages it, shows it can be trusted, and says what's next (mixture of experts) | `stack` → `select` → `package` → `verify`, plus cost, resume, faults, ablation, next steps | ~3.5 min | 3 (+1 backup) |

A, B and C each get the same time, the same number of slides and the same share of Q&A. Speaker 0 opens and then
sits down. If the slot turns out to be 10 minutes, each carrier cuts to ~3 min by dropping the last bullet of each
"Say this". Confirm the slot length.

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
from our own homework.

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

---

## Part 2: The running example in one paragraph

The coupon task is a table. Each row describes a situation and the label is yes/no. (Read the first lines of the
task's README so you can say in one sentence what is being predicted.) The floor model scored **CV 75.51** [V1].
The LLM's ideas raised that to **CV 76.13** [V1] with a feature called `match_lookup`, and that is the model the agent
shipped. The rest of the talk is the story of how it got from 75.51 to 76.13 without a human.

---

## Part 3: The talk

### Speaker 0: Introduction (~1 min, 1 slide)

#### Slide 1: "One command, any classification task"

**On the slide**
- Unseen task · tabular / text / image / mixed · no human help · RMB 20 limit
- *"A safe answer in minutes, then an LLM that may only replace it by beating it on the same folds."*
- `superagent run <task_dir> --out <run_dir>`

**Say this**
> "Good morning. Our assignment was to build one agent that can take a classification task it has never seen,
> whether a table, text, images or a mix, and solve it with no human help and under 20 yuan of AI cost.
> Our design fits in one sentence: get a safe answer in minutes, then let an AI try to beat it, but only by
> beating it fairly, on the same tests. You start it with one command. Instead of describing the parts one by one,
> we'll follow one real task, the coupon dataset, from the moment it arrives to the moment the answer ships. Each of
> my teammates will carry it through one leg of the journey."

**Handoff**
> "A folder of CSV files just landed on the agent's disk. [A], what happens first?"

**If they ask**: answer in one line, then pass it to the right carrier (Part 4).

---

### Speaker A: Arrival and the safety net (~3.5 min, 3 slides)

> The question your leg answers: **"What is this task, and how do we make sure we never end up with nothing?"**

#### Slide 2: "Understanding the folder" (`load`, `parse_check`)

**On the slide**
- Rule-based reader → one `TaskSpec` (type, target, ID, classes, metric)
- Reader fails? → the LLM writes a loader, behind gates
- One cheap LLM call reads the README. **If it disagrees, the rules win.**

**Say this**
> "The task arrives as a folder, and we don't know its format in advance: it could be CSVs, parquet files, folders
> of images or a zip. First, a rule-based reader turns whatever is there into one standard description we call the
> task spec: what kind of data it is, which column is the answer, which column is the ID, how many classes there
> are, and how the course will score it.
> If the reader can't make sense of the folder, the agent asks the LLM to write a small loading function. That code
> is checked and run in a sandbox before we trust it, and files that look like test labels are hidden from it.
> Then one cheap LLM call reads the README and tells us what it thinks the metric and the target are. We compare.
> If the LLM disagrees with the rules, **the rules win** and we log a warning, because a hallucinated metric would
> quietly optimise the wrong thing for hours. For coupon, the built-in reader handled it cleanly: a table, a yes/no
> target, scored by accuracy."

**What this means**
- `TaskSpec` is a little "ID card" for the task that every later stage reads.
- Why we don't just trust the LLM: rules are predictable, the LLM can make things up. The LLM is a second opinion,
  not the boss.
- An unknown metric name stops the run **at minute 0** with a clear error, instead of at hour 3 (fault case 12).

**If they ask**
- *"What if the format is something weird?"* → "Loader synthesis: the LLM writes a `load()` function. It sees only
  file names and the first few lines, never full data, and its output must pass a contract check: row counts match,
  no missing labels, at least two classes."
- *"Does the agent know it's the coupon task?"* → "No. There is no task-name logic anywhere, and a test greps the
  code and prompts for task names. It only sees the data's shape."

#### Slide 3: "Looking before leaping" (`structure`, `profile`, `seal`, `folds`)

**On the slide**
- **Structure**: pairs, groups, ordinal levels, missing-as-signal (statistics only)
- **Profile**: a short fact sheet, the only thing the LLM ever sees
- **Seal**: test labels never enter the run folder · SHA-256 manifest
- **Folds**: 5 folds + a locked 10% holdout

**Say this**
> "Before trying any model, the agent studies the data. The structure stage uses pure statistics, never column
> names, to find things like: are there two columns describing a pair? Do the same entities repeat across rows?
> Is a missing value itself a clue? That decides how we split the data later.
> The profile stage then writes a short fact sheet: class balance, column types and suspicious columns that might
> leak the answer, which we drop. This fact sheet is the **only** view of the data the LLM ever gets. It never sees
> raw rows.
> Next, the seal: test features are copied into a sealed folder, and test labels **never** enter the run folder at
> all. We also fingerprint every input file with a hash and check it again at the end, to prove nothing changed.
> Finally, we lock away 10% of the training rows as a holdout, and split the rest into 5 folds. If the structure
> stage found repeating groups, they are kept together, so no fold is cheating by seeing its neighbours."

**What this means**
- **Leak**: a column that accidentally contains the answer, like an ID that sorts by label. It makes CV look amazing
  and test scores terrible, so we drop leak suspects.
- **Grouped folds**: if the same person appears in many rows, all of their rows go in the same fold. Otherwise the
  model "recognises" people instead of learning patterns.
- **Hash / manifest**: a fingerprint of each file. If even one byte changes, the fingerprint changes. It is our
  proof for the report that we didn't touch the inputs.

**If they ask**
- *"Can the agent see test labels?"* → "No. They are never copied into the run folder, only test *features* are,
  and only the final predictor reads those."
- *"Why not just use random folds?"* → "If rows share an entity, random folds leak information between training and
  validation and the CV score lies. Structure decides the split."

#### Slide 4: "The floor: a valid answer, guaranteed" (`floor`)

**On the slide**
- Tabular → LightGBM · Text → TF-IDF + logistic regression · Image → frozen DINOv2 + logistic regression
- **No LLM calls.** `predictions.csv` exists before the search begins.
- Coupon floor: **CV 75.51** [V1]

**Say this**
> "Now the most important safety feature: the floor. Based only on the type of data, the agent trains a simple,
> well-known model. For tables that's LightGBM, a standard tree-based model. For text it's word counts with a
> linear model, and for images it's features from a pretrained vision network with a linear model on top.
> The floor uses **no AI calls at all**. If the API is down, if the key is revoked, if everything after this
> crashes, we still have a valid submission. If the graphics card runs out of memory, the floor simply reruns on
> the CPU, because the safety net is not allowed to fail.
> For coupon, the floor scored 75.51 in cross-validation. From here on, nothing can delete this answer. Later
> stages can only **replace** it, and only by beating it fairly."

**What this means**
- Why this matters for grading: valid predictions on all three tasks are the biggest protection. Even the bottom
  rank earns points, while nothing valid earns zero.
- "Frozen DINOv2": a vision model someone else already trained. We use it as-is to turn each image into numbers,
  and fit a simple model on those numbers.

**If they ask**
- *"Why not let the LLM pick the first model?"* → "Then a broken API means no answer. The floor makes the worst case
  'a decent model', not 'nothing'."
- *"Is 75.51 good?"* → "It's the bar. The interesting part is what the agent does to beat it. [B] will show you."

**Handoff**
> "So we have a safe 75.5. Now the agent gets to think. [B], how does it try to beat that?"

---

### Speaker B: The thinking loop (~3.5 min, 3 slides)

> The question your leg answers: **"How does the agent get better, and how do we know the AI is doing real work?"**

#### Slide 5: "Before the first round" (schema engineer, analyst)

**On the slide**
- **Schema engineer**: LLM reads column names + README → proposes new features → each one tested by leaving it out
- **Analyst**: LLM reads the fact sheet → up to 3 opening hypotheses
- Coupon: spotted `lookup_candidates`, the seed of the winning idea

**Say this**
> "The search starts with two warm-up calls. First, the **schema engineer**. The LLM reads the column names, the
> README and the most common values of each column, and proposes new features: useful combinations a human data
> scientist might build by hand. We don't take its word for it. We test the whole bundle of features, then rerun it
> with each feature left out one at a time. A feature that doesn't pull its weight is dropped.
> Second, the **analyst**. It reads the fact sheet and the floor result and writes up to three opening hypotheses,
> each one a written guess with a reason. These go into a queue for the planner.
> On coupon, the schema engineer noticed that some columns could be matched against each other, which it flagged as
> lookup candidates. Remember that, because it becomes the winning idea."

**What this means**
- **Feature**: a column the model can learn from. A new feature is a new column computed from existing ones.
- **Leave-one-out**: remove one ingredient and see if the dish gets worse. If it doesn't, that ingredient wasn't
  helping.
- These run **once per run**, and their results are saved, so a crash and restart doesn't pay for them twice.

**If they ask**
- *"Isn't reading column names the same as knowing the task?"* → "It reads what's in the folder, like any data
  scientist would. What's banned is *us* hard-coding behaviour per task. No task name is ever used to choose
  behaviour."

#### Slide 6: "One round of the planner" (`planner.py`, `diagnostics.py`, `menu.py`)

**On the slide** (a 6-step loop diagram)
1. Sees: fact sheet · top 5 · last 3 tries · failures · budget · **diagnostics**
2. Two independent proposals, each a **hypothesis** with evidence + predicted gain
3. Menu admits or refuses (and says why)
4. Runs in the sandbox
5. **Paired gate** on the same 5 folds
6. Confirmed / refuted → written down, fed into the next round

Coupon: `match_lookup` **+0.61, lower bound +0.49 → confirmed → CV 76.13** [V1]

**Say this**
> "This is the heart of the agent: one planner round. First, the planner is shown a compressed summary, not the
> whole history: the fact sheet, the top five models so far, the last three attempts, what failed, the budget left,
> and **diagnostics** of the current best model, meaning which classes it gets wrong and where its weak spots are.
> Then we ask the LLM twice, in two separate calls that can't see each other, so it doesn't just anchor on its first
> idea. Each proposal must be a hypothesis: what it thinks is wrong, the evidence, and the gain it expects.
> Each proposal goes through the **menu**, our list of allowed experiments. The menu rejects anything that is
> invalid, too big for the GPU or too slow, and the reason goes back into the next prompt so the planner learns.
> The winner runs in a sandbox. Then comes the **paired gate**: on the same five folds, is the gain still above
> zero even when we read the evidence pessimistically? For coupon, the `match_lookup` idea gained 0.61 points, with
> a pessimistic lower bound of plus 0.49. Confirmed. It became the new best, at 76.13. Another idea, `entity_rate`,
> was refuted, it made things worse, and the planner saw that in later rounds and didn't retry it."

**What this means**
- **Diagnostics**: a report card of the current best model. Which classes it misses, which pairs of classes it
  confuses, whether its confidence is honest, and which slices of the data (say, rows with a certain value) it is
  worst on.
- **Menu**: a whitelist of experiment types (model families and their settings). The LLM picks from it, a bit like
  ordering from a menu instead of walking into the kitchen.
- **Why two proposals?** One LLM call tends to repeat its first instinct. Two blind calls give more variety.
- **Stop rules**, which the LLM can't override: the loop ends after two "stop" answers, four failed rounds in a
  row, 80% of the time budget, or 90% of the cost cap.

**If they ask**
- *"Isn't this just AutoML with a chat wrapper?"* → "AutoML tries a fixed grid. Our planner reads *why* the model is
  failing and proposes a targeted fix, and every decision and its outcome is logged in `hypotheses.jsonl`. The
  ablation, which [C] shows, measures what the LLM adds."
- *"What does 'lower bound +0.49' mean?"* → "Even pessimistically, the gain is about half a point. The gate needs
  that lower bound to be above zero."

#### Slide 7: "When the menu isn't enough: codegen" (`codegen.py`)

**On the slide**
- The LLM writes **one function**: `make_features(df)` or `augment(X, y)`
- 6 gates: **parse → allowed imports → 2% dry run in 60 s → shape / row checks → full CV → paired gate**
- Up to 3 repairs · at most 3 codegen experiments per run · every attempt saved
- The LLM goes down? → the **default ladder** carries on, same gate

**Say this**
> "Sometimes the right idea isn't on the menu. Then the planner can ask the LLM to write code, but only one small
> function: either one that adds new columns, or one that adds extra training rows.
> AI-written code is risky, so it goes through six gates in order. Does it parse? Does it only import allowed
> libraries? Does it run on 2% of the data within a minute, in the sandbox? Are the shapes right, and is each row
> computed only from itself, so it can't peek at other rows or labels? Then the full cross-validation. And finally
> the same paired gate as everything else.
> If a gate fails, the LLM gets the error message, the last 40 lines only, and up to three tries to fix it. Every
> attempt is saved as evidence. Codegen is limited to three experiments per run, because it's the most expensive and
> riskiest action.
> And if the AI is unavailable altogether, because the API is down or the key is refused, a fixed **default ladder**
> of good experiments runs through the exact same loop and gate. The run keeps improving either way."

**What this means**
- **Row-independence check**: we run the function on the whole sample and on two halves separately. If the results
  differ, the function was looking at other rows, which could leak information, so it's rejected.
- **Default ladder**: a pre-written list of sensible next experiments, chosen from the data type only. It's the
  "autopilot" when the AI pilot is missing.

**If they ask**
- *"Could generated code delete files or go online?"* → "It's blocked at several layers: banned built-ins like
  `open` and `eval` at the parse gate, an import allow-list, and a sandbox with a memory cap and no network."
- *"What happens during a 10-minute API outage?"* → "The ladder runs meanwhile and the planner is retried after a
  few minutes. In fault case 7 it recovered in about 11 minutes."

**Handoff**
> "After a dozen rounds we have a leaderboard full of candidates. [C], which one do we actually ship?"

---

### Speaker C: Choosing, shipping, proving (~3.5 min, 3 slides + 1 backup)

> The question your leg answers: **"Which model wins, why should anyone trust it, and what would we do next?"**

#### Slide 8: "Picking the winner" (`stack.py`, `selection.py`)

**On the slide**
- **Stacker**: combines the best models' honest (out-of-fold) predictions, but must pass the gate too
- **Rule**: simplest model within 1 SE of the best (linear < gbdt < embed < finetune < stack)
- **Holdout, opened once**: big drop → fall back to the floor
- The rule picks the final model, not the LLM. Coupon: `match_lookup` gbdt, 76.13 [V1]

**Say this**
> "At the end of the search we have a leaderboard. Step one: the **stacker** tries combining the best few models. It
> learns how much to trust each one, using only their out-of-fold predictions, so it never learns from predictions
> a model made on data it had already seen. A stack is just another candidate: it has to pass the same gate.
> Step two: **selection**. The candidates are the floor plus every confirmed experiment. Among everything within one
> standard error of the best score, which means statistically tied, we take the **simplest**. Simpler models
> generalise better and are less likely to be a lucky fluke.
> Step three: we open the sealed envelope, the 10% holdout no experiment has ever touched. If our pick does much
> worse there than cross-validation promised, by more than two standard errors, we fall back to the floor.
> Notice that a **fixed rule** picks the final model, not the AI. For coupon, the pick was the `match_lookup` model
> at 76.13."

**What this means**
- **Stacking**, in plain words: a committee of models, where a small model learns how much weight each member's vote
  gets. Keep this idea in mind for slide 10.
- **Why the simplest within 1 SE?** If two models are tied within the noise, the simpler one is the safer bet on
  unseen data.
- **Why a holdout if we already have CV?** After dozens of experiments, CV itself can be slightly overfit: we picked
  the winner *because* it scored well there. The holdout is data we never picked anything on.

**If they ask**
- *"How do you avoid overfitting to CV with so many experiments?"* → "Three layers: the paired gate, then the
  simplest within one SE, then a one-time holdout check against the floor."

#### Slide 9: "Shipping it, and why you can trust it" (`package.py`, `verify`, ledger, resume, faults)

**On the slide**
- `predictions.csv` + standalone `predict.py` (no LLM), rerun and **diffed** before we finish
- `superagent verify`: re-hash inputs, check files and ledger
- **Cost**: every call logged before the next · pro → flash at 75% · planner stops at 90% · caps 16 / 18 of 20 RMB
- **Resume**: crash → restart where it stopped, LLM answers replayed, no double billing · 14-case fault suite

**Say this**
> "Shipping. The agent writes the predictions file and a standalone predictor, `predict.py`, that runs without any
> AI. Before finishing, it runs that predictor once in a fresh process and compares its output to the predictions
> file. If a single prediction differs, the run fails loudly. Then `superagent verify` re-checks the input
> fingerprints, the files and the cost log.
> Cost: every AI call is written to a ledger **before** the next one, with the model, the tokens the API reported
> and the price at the official October 21 rate. A budget governor switches from the expensive model to the cheap one
> at 75% of our cap, and stops the planner at 90%. Our own caps, 16 yuan per attempt and 18 per task, sit below the
> course's 20.
> Robustness: if the process is killed, a watchdog restarts it up to three times. It resumes from a saved state,
> skips finished stages and replays earlier AI answers from a cache, so nothing is paid twice. We test all of this
> with 14 deliberately injected failures, including API outages, a revoked key, a kill mid-run, running out of
> memory, corrupt images and a two-million-row table."

**What this means**
- **Ledger**: a receipt book. One line per AI call, with tokens and cost.
- **Governor**: an automatic spending limit. It checks the *worst-case* cost of the next call before sending it.
- **Why replay from cache matters**: without it, a restart would ask the AI the same questions again and pay again.

**If they ask**
- *"How are cached tokens and retries counted?"* → "Cache hits are charged at the full input price, and every retry
  that reported usage is counted. Those are the TA's rules from Nov 19."
- *"Why does your cost differ from the platform bill?"* → "We use the official list prices the course specifies.
  The platform has its own prices, but the token counts must agree within 5%."

#### Slide 10: "What we learned, and what we'd build next" (ablation, results, mixture of experts)

**On the slide**
- **Ablation**: naive → floor → ladder → random → full agent (± diagnostics) [V1]
- Honest surprise: random search beat the ladder on headlines (74.93 vs 73.42), with more experiments [V1]
- **Results**: task 1, task 2, reserved sets, each scored once after the lock [V1]
- **Next: a mixture of experts.** Diagnostics find a weak spot → a specialist model for it → a learned
  "receptionist" picks the specialist per input → the same paired gate

**Say this**
> "What did we learn? Our **ablation** switches parts of the agent off one at a time: no structure, floor only, the
> fixed ladder, random search and the full agent with and without diagnostics. That measures what each part
> contributes. [Read the V1 headline.] And one honest surprise: before the freeze, plain random search beat our fixed
> ladder on the headlines task, because it ran 31 experiments against 7. That told us breadth of search matters.
> [Read the V1 results line.]
> What would we build next? A **mixture of experts**. Today our stacker is a committee: it gives each model the same
> voting weight for every input. A mixture of experts adds a receptionist that looks at **each input** and decides
> which specialist to trust for that one. Our diagnostics already find the weak spots, for example a pair of classes
> the model keeps confusing. The next step is for the planner to propose a specialist model for that weak spot, with
> a learned gate deciding when to use it, all judged by the same paired gate. We deliberately did **not** ship it this
> time, and I'm happy to explain why."

**Close**
> "So the task that arrived as a folder left as a verified file, with every decision on the way written down.
> Thank you, we're happy to take questions."

**What this means: the mixture of experts, explained from zero**

*The analogy.* A hospital doesn't have one doctor see every patient. A receptionist (**the gate**) looks at each
patient and sends them to a cardiologist, a dermatologist or a GP (**the experts**). In machine learning:

- **Experts** are several models, each one good at part of the problem.
- The **gate** is a small model that looks at each input and outputs "trust expert 1 at 70%, expert 2 at 30%".
- The final prediction is the gate-weighted mix of the experts' predictions.

*How it differs from what we have.*

| | Our stacker (today) | Mixture of experts (next) |
|---|---|---|
| Who combines | A logistic regression over the models' OOF predictions | A gate model plus specialist models |
| Weights | **The same for every input** | **Change per input** |
| Analogy | A committee with fixed voting weights | A receptionist routing each patient |
| Data it needs | Little | More: it must learn *where* each expert is good |
| Risk of overfitting | Low | Higher, especially on small data |

*Why we did not ship it.* Know these five reasons:

1. **Timing.** It would be a new model family: new code, gates, tests, fault cases and a rerun of the ablation, all
   in the week before the freeze. Shipping a stable, tested agent mattered more.
2. **We already have the safe version.** The stacker *is* a simple, fixed-weight combination of experts. The extra
   part of an MoE, the per-input gate, is exactly where the risk is.
3. **It probably wouldn't pass our own gate.** Learning a gate needs labelled data and another layer of
   cross-validation inside cross-validation. On a dataset like coupon, the noise between folds (SE about 0.3) is
   about as big as the gain we'd hope for, so the honest outcome would likely be "inconclusive", and the gate would
   refuse it.
4. **It would weaken the autonomy story if *we* built it by hand.** A human-designed MoE is our design, not the
   agent's decision. The right version is one where the **planner** proposes a specialist because the diagnostics
   show a weak spot.
5. **Risk on the unseen task.** Every new component is another way to crash. A valid prediction on every task is
   worth more than a fraction of a point.

*What the future version would look like*, step by step, using parts we already have:

1. `diagnostics.py` reports a weak slice or a dominant confusion pair, for example "40% of errors are class A
   mistaken for class B".
2. The planner opens a hypothesis: "a specialist trained on A-vs-B rows will fix these errors".
3. A new menu family trains that specialist inside the same 5 folds.
4. A gate, a small model over the incumbent's and the specialist's OOF predictions plus a few input features,
   learns when to defer to the specialist.
5. The combined model is judged by the **same paired gate**, then the same selection rule. If it doesn't win, it's
   recorded as refuted, which is also useful evidence.

The original design document already listed "a specialist model for a confusion pair" as a hypothesis the planner
may open. It was planned but never built, so this is a natural, honest next step, not an afterthought.

**If they ask**
- *"Why didn't you use a mixture of experts?"* → "Two reasons: risk and evidence. The per-input gate needs more data
  than our tasks have to beat fold noise, and we'd rather the planner proposed a specialist because the diagnostics
  found a weak spot than hand-build one ourselves. We have the fixed-weight version already, the stacker."
- *"Isn't your stacker already a mixture of experts?"* → "It's the simple cousin. The weights are the same for every
  input, while an MoE's weights depend on the input."
- *"Would it have improved your score?"* → "Maybe a little on bigger datasets with clear weak slices. On small ones
  the gate would most likely refuse it, which is the system working as intended."
- *"Why did random search beat your ladder?"* → "More experiments, 31 against 7, over the same allowed choices, found
  a better fine-tune setting, and the gate kept it. It argues for search breadth, not for random over the planner."

#### Backup slide B1 (not counted, shown only if asked): "Mixture of experts in one picture"

```
                    ┌─────────────┐
   input row ──────►│    GATE     │── weights (per row) ─┐
        │           └─────────────┘                      │
        ├──────────► Expert 1: incumbent (general) ──────┤
        └──────────► Expert 2: specialist (weak spot) ───┤
                                                         ▼
                                        weighted mix → prediction
                                                         │
                                       same paired gate vs incumbent
```

Say: "The gate looks at each row and decides how much to trust the general model versus the specialist. Everything
after the mix is our existing pipeline: same folds, same gate, same selection."

---

## Part 4: Q&A ownership

Understanding is graded through Q&A (5 of the 12 presentation points), so each question goes to the speaker who
carried that leg.

| If they ask about... | Answers | Backup |
|---|---|---|
| Unknown formats, README parsing, leakage, test-label isolation, folds, why the floor needs no LLM | **A** | C |
| Why it isn't just AutoML, hypotheses, diagnostics, codegen safety, LLM outages, the ladder | **B** | A |
| Final model choice, overfitting to CV, cost accounting, crashes and resume, the ablation, **mixture of experts** | **C** | B |
| The task, the constraints, the overall idea | **0** (one line), then hand to A/B/C | |

**Rules for answering when you're unsure:**
1. Repeat the question in one line. It buys you a few seconds and checks you understood it.
2. Answer with the idea from the primer, not with code details.
3. If you really don't know: "Good question. [Name] built that part, they'll take it." Never guess numbers.

More questions with short answers are in `mock_qa.md`. Each speaker learns the rows for their own leg.

---

## Part 5: Rehearsal plan (Nov 26–30)

| Day | What | Who |
|---|---|---|
| 1 | Everyone reads Part 1 aloud to each other; each person explains one primer idea in their own words | all |
| 2 | Each carrier performs their section from the script, timed; aim for 3:20–3:40 | A, B, C |
| 3 | Cross-questioning: each carrier is asked 5 questions on **another** carrier's leg | all |
| 4 | Full run-through with slides, then 10 minutes of rapid-fire Q&A from `mock_qa.md` | all |
| 5 | Swap in [V1] numbers, final timing, one last run-through | all |

## Checklist before Dec 3

- [ ] Put names on Speaker 0 / A / B / C (here and in `slides_outline.md`).
- [ ] Replace every **[V1]** number with the `v1.0` run of the coupon task (floor CV, final CV, gate numbers, cost,
      ablation, results).
- [ ] Write one sentence on what coupon predicts (from its README) into Part 2.
- [ ] Draw the journey diagram once (stages left to right, LLM roles marked, sandbox boundary) and reuse it as a
      "you are here" strip on every slide.
- [ ] Build backup slide B1.
- [ ] Time a full run-through: each carrier within ±20 s of the others.
