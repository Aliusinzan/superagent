# Final presentation: four speakers, equal time (speaker script)

**Deck:** `Actual Final Presentation (headlines 77.87).pptx`, the team's master deck (navy / cyan, the team's own
wording) with the headlines score filled in on Nov 30. It is edited with `patch_deck.py`, never rebuilt, so the
"On the slide" lines below describe the content; the exact wording on screen is the team's. **Talk length: about
7:25**, Q&A afterwards. **Four speakers, about 1:50 each.**

**Changed on Nov 30 (read this first):**
- **Headlines shipped 77.87** (s83: p77, a stack the LLM planner proposed over the two DeBERTa fine-tunes, the
  probe, the floor and eight other finished experiments; floor 68.17, gain +9.70).
  It is on slides 5, 10 and 11; say it where the script says so. No blanks are left.
- **Two additions to the code after the s83 run** (in v1.0, behind none of the numbers on the slides, and not on
  the 15-step strip): the **backends stage** (tables: the best model's features rerun on two other boosting
  libraries, then one stack; slide 8) and the **diversity rule** (the planner may not keep trying the same kind of
  model; slide 7). Mention them only where the script does, and always as "added after the run on these slides".
- **Packaging now retries on its own** (slide 9). Why: in s83 headlines the first packaging check failed, so the
  agent shipped the floor; we repackaged the selected model by hand. That one manual step is disclosed in the Q&A
  bank; say it plainly if asked.

The talk follows **one task** (coupon, released task 1) as it travels through SuperAgent, from a raw folder to a
verified `predictions.csv`. Each speaker carries the task through one leg of the trip and hands it to the next.
Every speaker presents **exactly three content slides** (Speaker 4 also closes).

**This script assumes you have never read the code.** Read it in this order:

1. **Part 1, the primer.** Every speaker reads all of it. It explains the ten words the whole talk uses.
2. **Your own slides in Part 3.** Learn the "Say this" script (short on purpose), then the "What this means" box,
   which is your material for Q&A, then the questions.
3. **The other speakers' slides, once.** You are the backup answerer for one of them (Part 4).
4. **Part 6, the learning roadmap**, if you want to understand the whole architecture (with an AI assistant).

How each slide is laid out:

- **On the slide**: what the audience reads. Don't read it out; point at it.
- **Say this**: the script, at about 130 words per minute. Learn it close to word for word.
- **What this means**: the elaboration. Not said aloud; it lets you answer follow-ups instead of reciting.
- **If they ask**: likely questions, with short answers you can actually say.

**Running example:** the coupon task. Numbers come from the s81 final-run simulation (full agent, `hybrid+`,
420-minute budget, rented RTX 4090, Nov 29) where one exists, older development runs otherwise (sources in Part 2).
**The headlines shipped score is 77.87** (s83 full agent, hybrid+ 720, 4090, Nov 30); see "The headlines number"
under Slide 11.

---

## Part 0: The split and the clock

| Speaker | Leg of the journey | Slides | Words | Time |
|---|---|---|---|---|
| **1** | **Arrival**: the idea, the task folder becomes a task spec, the data is studied and split into honest folds | 1, 2, 3 | ~240 | **1:50** |
| **2** | **Safety net + going big**: the floor; the probe and the agent's big-model decision (proposer + devil's advocate); the two warm-up calls | 4, 5, 6 | ~240 | **1:50** |
| **3** | **Thinking loop, choosing, shipping**: one planner round and the paired gate; picking the winner; packaging, verify, cost, resume | 7, 8, 9 | ~250 | **1:55** |
| **4** | **Evidence**: ablation, benchmark, closing | 10, 11, 12 | ~200 | **1:35** |
| | **Total** | 12 + backups B1, B2, R1 | ~930 | **≈7:10** |

The slide order is the order the agent runs (`cli.py`): load → weights → structure → profile → seal → folds →
floor → [search: probe → big-model decision → schema engineer → analyst → planner rounds] → select → package, then
`superagent verify`. The strip at the bottom of every slide shows exactly these steps.

Per-slide targets: 1 **0:30** · 2 **0:40** · 3 **0:45** | 4 **0:35** · 5 **0:40** · 6 **0:35** | 7 **0:45** ·
8 **0:35** · 9 **0:35** | 10 **0:35** · 11 **0:30** · 12 **0:15**. B1, B2 and R1 are shown only if asked.

**Handoff clock** (check it): 1→2 at **1:50**, 2→3 at **3:40**, 3→4 at **5:35**, end **≈7:10**.

**If you are running long:** Speaker 4 shortens slide 11 to one line ("every task beats its floor; it's on the
slide"); on slide 5 the four "honestly" tiles are not read out (keep them for Q&A); Speakers 1–3 drop the last
sentence of a script. **Never cut** the floor (slide 4) or the paired gate (slide 7): the whole design rests on them.

**Names:** write the four names here and on slide 12 (edit `SPEAKERS` in `build_slides_4p.py`, rebuild).

| Speaker | Name |
|---|---|
| 1 | ______ |
| 2 | ______ |
| 3 | ______ |
| 4 | ______ |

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
- **Fine-tuning**: taking a model someone already trained (DeBERTa for text, DINOv2 for images) and continuing its
  training on *our* task, so all of its weights adapt. "Frozen" means we use it as-is and only fit a small model on
  its output. Fine-tuning is stronger but needs a big GPU and much more time.
- **Big-model stage** (in the code: the heavy stage): right after the floor, a cheap probe measures whether a big
  pretrained model could help; if it does, the LLM decides which big fine-tunes to run (or none) and a second LLM
  call argues against that decision. Text and image tasks only; tables skip it. Speaker 2 explains it (slide 5).
- **Ablation**: switching one part of the system off and measuring how much worse it gets. That measures what the
  part contributes.

---

## Part 2: The running example and the numbers on the slides

The coupon task is a table. Each row describes a situation and the label is yes/no. (Read the first lines of the
task's README so you can say in one sentence what is being predicted.) The floor model scored **CV 75.51**.
The LLM's ideas raised that to **CV 76.66 ± 0.59**: a gradient-boosted model on features it proposed itself
(`match_lookup`, then a coupon × expiration cross), and that is the model the agent shipped. The rest of the talk is
the story of how it got from 75.51 to 76.66 without a human.

**Every number in the deck, and where it comes from** (know the source of any number on your slides):

| Number | Slide | Source |
|---|---|---|
| Coupon floor 75.51 ± 0.44, shipped 76.66 ± 0.59 | 4, 6, 8, 11 | s81 (full agent, hybrid+ 420, 4090, Nov 29) |
| Schema bundle with `match_lookup`: +0.60 / lower bound +0.35, confirmed | 6 | s81 (sh01) |
| Planner example: coupon × expiration +0.55 / lower bound +0.39, CV 76.11 → 76.66; 105 of 107 ideas refuted | 7 | s81 (h04) |
| Coupon run: 105 LLM rounds, 2 confirmed / 105 refuted, CNY 8.46 | 9 | s81 (official price; under the 20 cap) |
| Floor on 5 tasks: coupon 75.51, headlines 68.17, p03 83.58, p05 95.59, p07 76.37 | 4 | s81 (coupon, headlines, p03), s71 Gate 2 (p05, p07) |
| Ablation gains over the floor: coupon ladder +0.65, random 0.00, full +1.15; headlines ladder +4.83, random +4.69, full **+9.70**; naive −0.87 / −17.80 | 10 | ladder/random/naive: s69 LLM-free ablation (older code, no heavy stage); full agent: coupon s81, headlines s83 |
| Benchmark floor → shipped: coupon 75.51 → 76.66, headlines 68.17 → **77.87 ± 0.54**, p03 83.58 → 89.16, p05 95.59 → 96.23, p07 76.37 → 81.05 | 5, 11 | coupon s81, headlines s83 (p77, a stack), p03 s81 (ladder 240), p05/p07 s71 Gate 2; p03 and p07 are macro-F1, the rest accuracy |
| Later coupon run (notes only): s83 coupon shipped 76.16 ± 0.56; 184 experiments, 180 of them LightGBM variants; XGBoost never ran, CatBoost once, no stack | 7, 8 (notes) | s83 coupon; the reason for the diversity rule and the backends stage |
| Big-model decision: headlines probe 70.56 vs floor 68.17 (+2.39, 5.8 SE); proposer DeBERTa diff + e5 diff, devil's advocate revised to DeBERTa diff + cross | 5 | s83 `planner_heavy/decision.json` |
| Under the earlier fixed rule (notes only): p03 probe 0.19 below the floor → big models skipped, small fine-tune 89.16; p12 64.99 → 82.95 | 5 (notes) | s82 / s81, s81 p03, s79d p12 |

Run-to-run spread is about 0.4–0.8 points, so trust large differences, not the second decimal.

---

## Part 3: The talk

---

### Speaker 1: The idea and the arrival (1:50)

> The question your leg answers: **"What is this agent, and how does it understand a task it has never seen?"**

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

**Transition** (same speaker, no handoff)
> "A folder just landed on the agent's disk. What happens first?"

**What this means**
- "One command" matters for grading: autonomy (7 points) is judged on the agent running end to end with no human.
- "Beating it fairly" is the paired gate (primer 7). Everyone should be able to say that in one sentence.
- The strip of 17 tiles at the bottom of every later slide is the pipeline; the lit tiles are the current speaker's
  leg. You can point at it at each handoff.

**If they ask**: answer in one line, then pass it to the right speaker (Part 4).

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

**Handoff**
> "So the agent understands the task and has five honest practice exams. [Speaker 2], how do we make sure there is always an answer?"

---

### Speaker 2: The safety net and going big (1:50)

> The question your leg answers: **"How do we never end up with nothing, and how does the agent decide when to go big?"**

#### Slide 4: The floor: a valid answer, guaranteed (0:35)

**On the slide**
- Tabular → LightGBM · Text → TF-IDF + logistic regression · Image → frozen DINOv2 + logistic regression
- **0** LLM calls · **~1 min** to train it (headlines s81: 0.9 min); `predictions.csv` is written at the end, by
  the package stage, from whichever candidate is selected (the floor is always one)
- Coupon floor **75.51** (CV accuracy ± 0.44)
- "API down? Key revoked? GPU out of memory? The floor is always a candidate, and reruns on CPU if it must."
- Chart: **expected floor on every benchmark task**: coupon 75.51 · headlines 68.17 · p03 83.58 · p05 95.59 ·
  p07 76.37

**Say this** (~74 words)
> "Now the safety net: the floor. From the data type alone, the agent trains a simple, proven model: LightGBM for
> tables, word counts with logistic regression for text, frozen DINOv2 features for images. Zero LLM calls, and a
> model trained in about a minute. Coupon's floor is 75.51. The chart shows the floor on all five benchmark tasks: that's the worst case we accept.
> Later stages can only replace it, by beating it."

**Transition** (same speaker)
> "So we have a safe 75.5. How does the agent beat it?"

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
- **Right after the floor comes the big-model stage** (the `probe` and `big models` tiles on the strip; next
  slide). Coupon is a table, so on our running example it does nothing and the task goes straight to the warm-up
  calls.

**If they ask**
- *"Why not let the LLM pick the first model?"* → "Then a broken API means no answer. The floor makes the worst case
  'a decent model', not 'nothing'."
- *"Is 75.51 good?"* → "It's the bar. The interesting part is what the agent does to beat it, and that's next."

#### Slide 5: Going big: the agent decides, then argues with itself (0:40)

**On the slide**
- Left, four steps: **Measure** (cheap probe vs the floor, same folds, must win by > 1 standard error) →
  **Propose** (LLM call 1 sees only numbers: scores, gain in SE, minutes left, every big model the menu admits here
  with time and memory estimates) → **Challenge** (LLM call 2, devil's advocate: strongest case against; may overturn
  ONLY by citing a number from the facts) → **Judge** (paired gate)
- Right, "The real decision in the headlines run (s83)": probe +2.39 points = 5.8 SE · LLM proposes DeBERTa-v3-large
  difference + e5-large difference (132.1 of 286.6 min) · devil's advocate: "both are difference models, so
  redundant; the cross-encoder still fits (146.6 min)" · **Revised to DeBERTa difference + cross**, the pair our
  three-seed check found best
- Result bar: headlines floor 68.17 → shipped **77.87** (s83)
- Four "honestly" tiles: the fixed rule runs only when the LLM is unavailable · the critic is only as good as its
  facts (2 early replays misled, both fixed) · the big-model shortlist was informed by a released task · built
  Nov 30, the full run is s83

**Say this** (~85 words)
> "Right after the floor, the agent decides whether to go big. First it measures: a cheap model must beat the floor by more than one
> standard error. Then the LLM proposes, from numbers only, which big models are worth the time, or none. A second
> call plays devil's advocate and may overturn the decision, but only by citing a number. On headlines the probe won
> by 5.8 standard errors. The LLM picked two similar models; the critic pointed out the redundancy and swapped one
> for a cross-encoder, the combination our own tests found best. Headlines shipped 77.87, up from a floor of
> 68.17."

**What this means**
- **Why we changed it (Nov 30):** until then a fixed stage ran DeBERTa whenever the data had two text columns. That
  worked, but it was our rule, not the agent's choice, and the rubric grades autonomy. The logs show the LLM does
  choose large fine-tunes when it has time: in s77b it tried six fine-tune setups by itself and shipped a bge-large
  fine-tune. So the decision is now the LLM's, from measured evidence.
- **Why a devil's advocate, and why it must cite a number:** research on self-correction finds that a model
  criticising itself without new evidence often talks itself out of a right answer (Huang et al., ICLR 2024), while
  critique grounded in reliable external facts helps (Kamoi et al., TACL 2024). Debate between model instances
  (Du et al., ICML 2024; Liang et al., EMNLP 2024) and devil's advocacy in human decision making (Schweiger et al.,
  1986) are the inspiration. Our rule ties the critic to the measured facts.
- **What the replays taught us, honestly:** in the first replay our facts showed the gate's threshold ("1.0") and
  both calls read it as the measured strength; the critic cancelled the big models. In the second, the critic cut
  one model because our time estimates are cautious (DeBERTa estimated 72 min, actually 40). Both were fixed in the
  facts the LLM sees. The record of each decision (`planner_heavy/decision.json`) is exactly the autonomy evidence
  examiners look for.
- **Without the LLM** (API down, ladder strategy) the old fixed rule runs, so a run never depends on the API.
- **Earlier results under the fixed rule:** practice p12 (100-class images) DINOv2-B fine-tune 64.99 → 82.95; p03
  probe failed, big models skipped, small fine-tune 89.16.
- **The second probe, live on Nov 30 (p03, running during the talk; say only if asked):** the frozen probe lost to
  the floor (−0.186) as in s81, so the small fine-tune ran as a second probe and beat the floor by +5.58 (SE 0.25);
  the LLM then chose e5-large-v2 (the devil's advocate overturned the first pick). Its final score is not in yet.
- **How it chooses (no task names):**
  - **The trigger** is the floor's route, which comes from data structure. Two text columns get DeBERTa (pair
    modes); one text column gets a single-text DeBERTa fine-tune; images get DINOv2; tables get no heavy stage.
  - **Each rung must pass three checks** on *this* machine: weights downloaded, the VRAM estimate fits the GPU, and
    the time estimate fits the time left.
  - **Its time share** is at most half the run budget, so the LLM's search always keeps the other half.
  - **A failing rung is skipped**, and the run carries on.
- **Literature basis:**
  - **DeBERTa-v3** (He et al., 2021) is a standard strong encoder for sentence-pair tasks such as MNLI and QQP on
    the GLUE benchmark.
  - **The "cross" mode** feeds both texts in together: the usual cross-encoder for pair classification.
  - **"Difference" mode** encodes each side separately and scores the difference, so swapping the pair flips the
    answer, as it should.
  - **The low learning rate on images** follows LP-FT (Kumar et al., 2022): training a pretrained backbone hard
    with a brand-new head damages its features.
- **Fine-tune, not LoRA:** all of the weights are trained. LoRA (training small add-on matrices only) was
  considered and not built.
- **Where the evidence comes from, honestly:**
  - **Images:** literature first, then confirmed on four harder practice sets (p09–p12), none of them graded.
  - **Text:** we compared four big encoders on headlines and kept the winner, then checked it on headlines' held-out
    val (stack val 81.3). No second two-text-column task was available, so that's a stated limitation.
- **Hardware:**
  - **DeBERTa cross** needs about 16 GB and **DINOv2-L** about 17–18 GB, so both need the rented RTX 4090 (24 GB).
    The professor accepts numbers from any hardware.
  - **On a smaller GPU** the menu admits only the rungs that fit, and the run is still valid.
- **Numbers:** headlines = s83 full agent (hybrid+ 720, 4090; shipped p77, a stack, CV 77.87 ± 0.54), p03 = s81 LLM-free
  ladder (240 min), p12 = s79d LLM-free ladder (360 min; ladder alone 76.68). On p12 the stage's own stack scored
  78.25, below its best member at 82.95; the gate refused it, so nothing worse shipped.

**If they ask**
- *"Isn't that hard coding?"* → "Hard coding would be 'if headlines, use DeBERTa'. This fires on any task with two
  text columns, the model is the literature's standard pair encoder, and it must pass the same gate. The honest
  grey area: the final pick was confirmed on a released task, and we say so." (Show backup B1.)
- *"Why not let the LLM choose it?"* → "It could, it's on the menu, but in our runs it never did. Making it a stage
  costs autonomy points only if we hide it; we don't."
- *"Why not LoRA?"* → "Full fine-tuning fit on the 4090 and is the stronger baseline. LoRA mainly saves memory,
  which we didn't need there."
- *"What if the unseen task is a table?"* → "Then the heavy stage does nothing, like on coupon, and the LLM's search
  gets the whole budget."

#### Slide 6: Before the first round (0:35)

**On the slide**
- **01 Schema engineer**: reads column names, README and top values, proposes features; each must earn its place
  (bundle → drop f3: score falls, keep f3 → drop f5: no change, drop f5)
- **02 Analyst**: reads the fact sheet and floor result → H1, H2, H3 → planner queue
- Callout (s81): coupon's schema engineer proposed `match_lookup` itself; the kept bundle beat the floor by
  +0.60 (lower bound +0.35): confirmed

**Say this** (~72 words)
> "Beating it starts with two warm-up calls. The schema engineer reads column names and the README and
> proposes new features; we drop each one in turn, and if the score doesn't fall, it goes. The analyst reads the
> fact sheet and writes up to three hypotheses, each a guess with a reason. Both are cached, so a restart never pays
> twice. On coupon, the schema engineer proposed match_lookup itself, a lookup of each coupon's type in the
> driver's visit-frequency columns, and the gate confirmed it: plus 0.6."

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

**Handoff**
> "So there's always an answer, the big models are decided on evidence, and the planner has its first ideas.
> [Speaker 3], how does the agent improve from here?"

---

### Speaker 3: The thinking loop, choosing, shipping (1:55)

> The question your leg answers: **"How does the agent get better round by round, which model ships, and why can you trust it?"**

#### Slide 7: One round of the planner (0:45)

**On the slide** (six tiles in a loop)
1. **Sees**: fact sheet · top 5 · last 3 tries · failures · budget · diagnostics
2. **Proposes ×2**: two blind calls, each a hypothesis with evidence + predicted gain
3. **Menu**: admits or refuses, and says why
4. **Sandbox**: own process, memory cap, no network
5. **Paired gate**: same 5 folds; pessimistic lower bound of the gain must be > 0
6. **Written down**: confirmed / refuted / inconclusive, fed into the next round

Result card (s81, h04): coupon × expiration **+0.55**, lower bound +0.39 > 0 → **confirmed** · CV 76.11 → 76.66 ·
"105 of 107 ideas refuted" · "this one came from the diagnostics: weakest slice expiration = 2h (accuracy 0.741)"
- Footnote: codegen is also on the menu (one LLM-written feature function behind six gates, at most 3 per run);
  proposed 0 times in the s81 and s83 runs (backup B2)

**Say this** (~94 words)
> "This is the heart of the agent. In one planner round, the LLM sees a compact summary, including diagnostics of
> where the current best model fails. It proposes twice, in two blind calls, each a hypothesis with a predicted
> gain. The menu admits or refuses each proposal and says why. The winner runs in a sandbox. Then the paired gate:
> on the same five folds, is the gain still above zero when read pessimistically? On coupon the diagnostics showed
> the weakest slice was two-hour coupons; the planner proposed crossing coupon type with expiration: plus 0.55,
> lower bound plus 0.39, confirmed, and that model shipped at 76.66. Most ideas fail: 105 of 107 were refuted."

**What this means**
- **Paired gate, step by step:** per fold, new score minus old score → 5 differences → the lower end of an 80%
  one-sided t-interval of their mean must be above 0. "+0.39" means even the pessimistic reading gains 0.39 points.
  "Paired" cancels fold difficulty, like comparing two students on the same exam paper.
- **Diagnostics**: a report card of the current best model: which classes it misses, which pairs it confuses,
  whether its confidence is honest, which slices of data it's worst on. This is what makes proposals targeted.
- **Menu**: a whitelist of experiment types (model families and their settings). The LLM orders from a menu instead
  of walking into the kitchen. A refusal reason goes back into the next prompt, so the planner learns.
- **Why two proposals?** One call tends to repeat its first instinct; two blind calls give more variety.
- **Stop rules** the LLM can't override (`planner.py`): two "stop" answers or four non-confirmed rounds in a row
  (in hybrid+ neither before half the budget), three empty rounds, 80% of the time budget, a round cap of 15 per
  budget hour (720 min → 180), or 90% of the cost cap. Coupon s81 (420 min) stopped on its 105-round cap.
- **Refuted ideas can return in a new form**: entity-rate features were refuted three times in s81 (h02, h06, h10)
  as the planner varied them; every try is in the log.
- **Diversity rule (added Nov 30, after the runs on these slides):** after 8 runs in a row of one kind of model
  (the family, plus the library for boosted trees, e.g. LightGBM) with no confirmed gain, the menu refuses that
  kind until a different kind has run, and the planner's summary says so. Why: in the s83 coupon run 180 of 184
  experiments were LightGBM variants; XGBoost never ran. The LLM itself noticed ("all top-5 and every recent attempt
  use LightGBM") but kept tweaking. If both proposals are refused, the fixed ladder's next rung of another kind runs.
  `planner.py` `model_kind`, `blocked_kind`; config `planner.diversity_rounds: 8`.

**If they ask**
- *"Isn't this just AutoML with a chat wrapper?"* → "AutoML tries a fixed grid. Our planner reads *why* the model is
  failing and proposes a targeted fix, and every decision and its outcome is logged in `hypotheses.jsonl`. The
  ablation on slide 10 measures what the LLM adds."
- *"What does 'lower bound +0.39' mean?"* → "Even pessimistically, the gain is about 0.4 points. The gate needs
  that lower bound to be above zero."
- *"What if the planner gets stuck on one idea?"* → "Since Nov 30 it can't for long: after eight runs of the same kind
  of model without a gain, that kind is blocked until it tries something else. We added it after a coupon run spent
  180 of 184 experiments on one library."


#### Slide 8: Picking the winner (0:35)

**On the slide**
- Step 1 **Candidates**: the floor + every gate-confirmed experiment (stacks too: built during the search, gated
  like any other)
- Step 2 **Selection**: the simplest candidate within 1 SE of the best wins
- Step 3 **Holdout, opened once**: drops > 2 SE below CV and the floor does as well? ship the floor
- Simplicity ladder: linear < **gbdt** < embed < finetune < stack
- "A rule set before the run picks the final model: the LLM proposes, the evidence decides": coupon shipped gbdt +
  `match_lookup` + coupon × expiration · **CV 76.66**

**Say this** (~71 words)
> "Three steps pick the winner. The candidates are the floor and every experiment the gate confirmed, stacks
> included. Selection takes the simplest one within one standard error of the best: a tie goes to the safer model.
> Then we open the holdout once; a big drop sends us back to the floor. The rule is fixed before the run: the LLM
> proposes, the evidence decides. Coupon shipped a gradient-boosted model with the two confirmed ideas, at 76.66."

**What this means**
- **Stacking**: a committee of models, where a small model learns how much weight each member's vote gets. It
  learns only from OOF predictions, so it never trusts a prediction a model made on data it had seen. The
  big-model stage (slide 5) ends with one such stack.
- **Why the simplest within 1 SE?** Within one SE the scores are statistically tied, and the simpler model is the
  safer bet on unseen data. The ladder on the slide is the order of "simple".
- **Why a holdout if we already have CV?** After dozens of experiments, CV itself can be slightly overfit: we picked
  the winner *because* it scored well there. The holdout is data we never chose anything on.
- The candidates are the floor plus every confirmed experiment, nothing else.
- **Backends stage (added Nov 30, after the runs on these slides; tables only):** right after the schema engineer,
  the agent reruns the current best boosted-tree model's own features on the two other boosting libraries
  (CatBoost, XGBoost; each with settings that suit it, e.g. CatBoost with 1500 trees instead of the menu default
  100, both reading the raw categories),
  then stacks the three. Each run must pass the same paired gate to replace the incumbent. No LLM, no cost.
  Why: a stack only helps when its members make *different* mistakes, and different libraries do; in s83 coupon no
  stack and no XGBoost ever ran. `ladder.backend_stage`; config `planner.backend_stage: true`. Its first full run is
  after the talk, so there is no number for it yet.

**If they ask**
- *"How do you avoid overfitting to CV with so many experiments?"* → "Three layers: the paired gate, then the
  simplest within one SE, then a one-time holdout check against the floor."
- *"Does stacking help on tables?"* → "Only with different members. Since Nov 30, on tables the agent builds one
  stack from three different boosting libraries over the same features; it ships only if it wins on the same folds.
  We have no score for it yet: its first full run is after this talk."

#### Slide 9: Shipping it, and why you can trust it (0:35)

**On the slide**
- **Ship**: `predictions.csv` + `predict.py`, a standalone predictor with no LLM, rerun in a fresh process and
  diffed. Gate 2: identical on 3 of 3 practice runs.
- **Verify**: `superagent verify` re-hashes every input, checks the output files and the cost ledger. verify ok on
  every Gate 2 and ablation run.
- **Cost governor** bar: pro model → flash at 75% → planner stops at 90%; caps 16 per attempt · 18 per task under
  the course's 20 RMB; a full 420-minute coupon run: 105 LLM rounds, CNY 8.46 (s81)
- **Resume + faults**: watchdog restarts up to 3×, cached LLM answers replayed (no double billing), 14 injected
  faults

**Say this** (~75 words)
> "Shipping: a predictions file plus a standalone predict.py with no LLM. We rerun it in a fresh process and
> compare the output with the file; if that check can't pass, the agent ships the floor rather than an unchecked
> model. Verify re-checks every input hash and the cost ledger. The governor switches to the cheaper model at 75% and stops the planner at 90%. A full
> seven-hour coupon run, 105 LLM rounds, cost 8.46 yuan of the 20. And if the process is killed, it resumes and replays cached answers, tested
> against 14 injected faults."

**What this means**
- **Ledger**: a receipt book. One line per AI call: model, tokens the API reported, price at the official Oct 21
  rate (DeepSeek off-peak).
- **Governor**: an automatic spending limit. It checks the *worst-case* cost of the next call before sending it.
  Our caps (16 / 18) sit below the course's 20 for margin.
- **Why replay from cache matters**: without it, a restart would ask the AI the same questions again and pay again.
- The 14 faults include API outages, a revoked key, a kill mid-run, running out of memory, corrupt images and a
  two-million-row table.
- **What happened in s83 headlines, honestly (and the fix, Nov 30):** the selected model (p77) packaged fine, but
  its standalone check crashed while computing text embeddings, most likely because the run's own process still held
  GPU memory (the exact error was cut off in the log; also fixed). So the agent shipped the floor, as designed, and
  verify passed. We then reran only the packaging step for p77: it passed the identical-output check and verify.
  The model, the selection and the numbers are the agent's; the rerun was one manual step. Since then the
  packager retries by itself: once more after freeing GPU memory, then on the CPU (accepted only if at least 99% of
  the predictions agree), and only then falls back to the floor. `package._standalone_check`; verify uses the same
  check.

**If they ask**
- *"How are cached tokens and retries counted?"* → "Cache hits are charged at the full input price, and every retry
  that reported usage is counted. Those are the TA's rules from Nov 19."
- *"Why does your cost differ from the platform bill?"* → "We use the official list prices the course specifies.
  The platform has its own prices, but the token counts must agree within 5%."
- *"Did a human touch any result?"* → "Once, and it's logged: in the s83 headlines run the packaging check crashed and
  the agent shipped its floor, as designed. We reran only the packaging of the model the agent had already
  selected. The fix is in the code now, so the agent retries by itself."

**Handoff**
> "So the answer is valid, cheap and reproducible. [Speaker 4], does each part actually earn its place?"

---

### Speaker 4: The evidence (1:35)

> The question your leg answers: **"Does each part earn its place, and how well does it work?"**

#### Slide 10: What each part adds: the ablation (0:35)

**On the slide**
- Two charts, gain in CV points over each task's own floor:
  coupon (floor 75.51): fixed ladder +0.65 · random search 0.00 · full agent (LLM) +1.15;
  headlines (floor 68.17): ladder +4.83 · random +4.69 · full agent **+9.70** (77.87)
- Naive baseline (no structure routing): coupon −0.87 · headlines −17.80
- "Structure routing matters" · "Breadth matters: random ran 31 experiments vs the ladder's 7 and nearly tied it"

**Say this** (~92 words)
> "The ablation switches parts off and measures the gain over the floor. Structure routing matters most: without it
> the headlines floor falls by almost eighteen points. On coupon the full agent gains 1.15, against 0.65 for the
> fixed ladder; the LLM found match_lookup itself. Random search tried 31 configurations on coupon and none beat the floor,
> so it shipped the floor: zero gain. On headlines the full agent gains 9.7 points, and there random search nearly
> tied the ladder: breadth of search matters."

**What this means**
- **Read the bars as "gain over this task's floor"**: each comparison stays within one task, which is fairer than
  comparing raw scores across runs.
- **Be honest about coupon**: +1.15 vs +0.65 is about one standard error (SE ≈ 0.4–0.6), so call it "ahead, not
  proven". And the arms come from different code: ladder, random and naive are the s69 LLM-free ablation (older
  code, one seed); the full agent is the s81 final-run simulation. The ladder is a hand-written list; the LLM had no
  list and *found* a feature (`match_lookup`) nobody wrote for it. That is the autonomy point.
- **Headlines**: the full-agent bar now includes the big-model stage (DeBERTa, slide 5), which the s69 ladder arm
  did not have. So most of the headlines gap over the ladder comes from the big models (chosen by the LLM's
  decision step), not from the LLM's later search rounds. Say that if asked.
- **Naive** = the first floor with plain stratified folds and library defaults. On headlines (text pairs) grouping
  pairs correctly is worth 17.8 points, far more than any model choice.
- **Random search**: 31 experiments in the time the ladder ran 7. In an earlier run (s32) it even beat the ladder,
  74.93 vs 73.42; in s69 it was 72.86 vs 73.00. Lesson: search breadth matters.
- **The LLM inside the search, honestly**: on coupon s81 it ran 105 rounds; 2 ideas were confirmed and 105 refuted
  (the gate's job). On headlines s83 the planner's re-stacks moved the best stack from DeBERTa's x03 to p77 in five
  confirmed steps (5 of 85 planner experiments confirmed); a later coupon run (s83) found 1 gain in 184 tries, almost
  all LightGBM, which is why the diversity rule exists (slide 7 notes).

**If they ask**
- *"Why is there no random-search bar on coupon?"* → "Its gain is exactly zero. Random search drew 31 configurations
  at random from the same menu, and none passed the paired gate against the floor, so it shipped the floor itself,
  75.51. The floor is already a strong boosted model on this table. The fixed ladder got its gain from a stack after
  7 tries, and the LLM from a feature it invented, match_lookup." (s69 ablation: `runs/ablation/s69/ablation.md`,
  coupon rows: random shipped `floor (gbdt)` +0.00 after 31 experiments; ladder shipped `l06 (stack)` +0.65 after 7.
  Random sampling covers model families, their settings, the detected ordinal maps half the time, and stacks of
  random members: `random_policy.py`.)
- *"Why did random search beat your ladder in one run?"* → "More experiments, 31 against 7, over the same allowed
  choices, found a better fine-tune setting, and the gate kept it. It argues for search breadth, not for random
  over the planner."
- *"So does the LLM help at all?"* → "On the score, a little: about one standard error on coupon. Where it clearly
  helps is ideas nobody wrote down for it: on coupon it found the winning feature itself, and the paired gate
  confirmed it. And every decision it makes is a written, tested hypothesis, which is the autonomy we're graded on."
- *"Then why use an LLM?"* → "Because on an unseen task nobody has written the ladder's features. The fixed ladder
  can only try what we listed; the LLM can propose what the data suggests. A full coupon run cost 8.46 yuan of the
  20."

#### Slide 11: Benchmark: every task beats its floor (0:25)

**On the slide**
- Chart: points gained over the floor by the shipped model: coupon +1.15 · headlines **+9.70** · p03 +5.58 ·
  p05 +0.64 · p07 +4.68
- Table, floor → shipped: coupon 75.51 → 76.66 · headlines 68.17 → **77.87** · p03 text 83.58 → 89.16 ·
  p05 image 95.59 → 96.23 · p07 tabular 76.37 → 81.05
- "Every run: exit 0 + verify ok, standalone predictions identical"

**Say this** (~55 words)
> "Across five tasks, two released and three practice sets, one per modality, the shipped model beats its own
> floor every time: about one point on coupon, half a point on images, five and a half on practice text, nearly
> five on practice tabular, and nearly ten on headlines, at 77.87. Every run passed verify."

**The headlines number (filled in Nov 30)**
- **77.87 ± 0.54** CV accuracy (s83, p77, a stack); floor 68.17, so **+9.70**. Earlier full runs: s80c 77.25, s81 76.83
  (before its disk filled). Run-to-run spread is about 0.4–0.8, so "nearly ten points" is safe; don't claim 77.87
  beats 77.25 by itself.
- Speaker 2 says 77.87 on slide 5; Speaker 4 says "nearly ten points" and 77.87 on slides 10 and 11.

**What this means**
- These are CV scores, not test scores: released-task test labels are read only after the model lock.
- The gains are smallest where the floor is already strong (p05 images at 95.6%) and largest where structure and
  fine-tuning help (headlines, p03, p07). That's the expected pattern, not a weakness.
- **p03 +5.58** comes from a small fine-tuned text encoder (bge-small), which the ladder reached after the heavy
  stage's probe said "no" to the large models (slide 5).
- Sources: coupon s81 (full agent, hybrid+ 420, 4090) and headlines s83 (full agent, hybrid+ 720, 4090); p03 s81
  (LLM-free ladder, 240 min); p05 and p07 s71 Gate 2 (older code). A later coupon run (s83) shipped 76.16, within one
  SE of 76.66; both passed verify.
- Practice sets show generality: one per modality, none of them seen during design. (Careful: this holds for p03,
  p05 and p07 on this slide. The harder image sets p09–p12 were used to *design* the image heavy rung, so never
  present them as unseen evidence.)

**If they ask**
- *"What's your test score?"* → "Each final set is scored once, after the model lock. We report it in the
  final report."

#### Slide 12: A folder in. A verified file out. (0:15)

**On the slide**
- "A folder in. A verified file out. Every decision written down."
- Four owner tiles, 1 / 2 / 3 / 4, with the topics each takes in Q&A · "Thank you. Questions?"
- The full strip (15 steps, the order the agent runs), all lit

**Say this** (~42 words)
> "To sum up: a folder in, a verified file out, and every decision written down. A safe floor first, then
> an agent that decides on evidence, argues with itself, and can only win on the same folds; a rule set before
> the run picks what ships. Thank you. Questions go to whoever
> presented that part."

**What this means**
- The slide stays up for the whole Q&A: the tiles tell the examiners (and you) who answers what.

---

### Backup slides (not counted in the time)

#### Slide B1 (backup, not counted): Is a fixed menu hard coding?

**On the slide**: three tiles, action space (the menu, the same for every task) → policy (LLM planner, fixed
ladder or random search, reading only structure, profile and CV) → evidence (the ablation compares the policies
on the same menu and folds) · "Hard coding would be 'if this is headlines, use DeBERTa'; no name ever chooses
behaviour, a test enforces it" · three grey-area tiles: the ladder's order is a recipe we wrote · the
large-model shortlist was informed by a released task · the agent can't invent a method off the menu

**Say this** (only if asked; Speaker 2 or 4)
> "No. The menu is the action space, the same for every task, like an AutoML model zoo. Hard coding would be a
> choice keyed to a task, and no task name ever chooses behaviour. What chooses is the policy, and the ablation
> tests whether the policy matters. The grey areas are on the slide, and we report them as limitations."

**What this means**
- AutoML systems such as AutoGluon or auto-sklearn also search a fixed set of model families; nobody calls that
  hard coding. What the generality criterion rules out is a *hand-prepared answer for a specific task*.
- Keep the three apart in any answer: what the agent may do (menu), who decides (policy), how we know the decision
  matters (ablation). Then name the grey areas yourself before the examiner does.
- The codegen escape hatch (backup B2) exists for ideas off the menu; it is enabled as a restricted planner
  action (at most 3 per run) and was proposed 0 times in the s81 and s83 runs.

#### Slide B2 (backup, not counted): Codegen, the LLM may write code behind six gates

Shown only if asked about code generation (Speaker 3). Accurate status: enabled as a restricted planner action
(`config.yaml` `codegen: true`, `codegen_max: 3`); proposed 0 times in the s81 and s83 runs.

**On the slide**
- Six gates: **Parse** (no open / eval) → **Imports** (allow-list) → **Dry run** (2% of rows, ≤ 60 s) →
  **Shape + rows** (row-independent) → **Full CV** → **Paired gate**
- "Gate fails → last 40 lines of the error, up to 3 repairs; every attempt saved"
- Cards: the LLM writes ONE function, `make_features(df)` or `augment(X, y)` · ≤ 3 repairs, ≤ 3 codegen
  experiments per run, sandbox · LLM unavailable? default ladder, same gate; fault case 7 recovered in ~11 min

**Say this** (~80 words)
> "When the menu isn't enough, the LLM may write code, but only one function: one that adds columns, or one
> that adds rows. It must pass six gates: parse, allowed imports, a two-percent dry run within a minute, shape and row
> checks so it can't peek at other rows, full cross-validation, then the same paired gate. A failure sends back the
> error, with up to three repairs. If the LLM is down, a fixed default ladder runs through the same loop and gate."

**Transition** (same speaker)
> "After a dozen rounds we have a leaderboard of candidates. Which one ships?"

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

#### Slide R1: Learning roadmap (backup)

**On the slide**: the 12 topics of Part 6 as tiles, in learning order, with the files for each.

**Say this** (only if asked how a new team member would learn the system)
> "We wrote a topic-by-topic roadmap: start from the run command, follow the same journey as this talk, read one
> module per topic with an AI assistant, and check yourself with one question per topic."

---

## Part 4: Q&A ownership

Understanding is graded through Q&A (5 of the 12 presentation points), so each question goes to the speaker who
presented that part. Slide 12 shows this split on screen.

| If they ask about... | Answers | Backup |
|---|---|---|
| The overall idea, constraints, unknown formats, README parsing, leakage, test-label isolation, folds | **1** | 3 |
| Why the floor needs no LLM, the probe, the big-model decision and the devil's advocate (DeBERTa, DINOv2, fine-tuning, hardware), schema engineer, analyst | **2** | 4 |
| The planner round, diagnostics, the menu, the paired gate, codegen, LLM outages and the ladder, final model choice, overfitting to CV, cost accounting, crashes and resume, "isn't this AutoML?" | **3** | 1 |
| The ablation, the benchmark, what the LLM adds, "isn't this hard coding?", generality across modalities, limitations | **4** | 2 |

**Rules when you're unsure:**
1. Repeat the question in one line. It buys a few seconds and checks you understood it.
2. Answer with the idea from the primer, not code details. The "What this means" boxes are your material.
3. If you really don't know: "Good question. [Name] presented that part; they'll take it." Never guess numbers.

More questions with short answers are in `mock_qa.md`.

**Other runs (for Q&A only; not on the slides):** headlines with the earlier fixed big-model rule: LLM-free ladder run **CV 76.76 ±
0.49, holdout 77.84** (s79c); full agent on the previous code **CV 77.25 ± 0.27** (s80c, verified); s81 reached
**76.83 ± 0.46** before its disk filled (fixed: stacks no longer copy their members' models). Coupon earlier full
runs: 76.13 (s44b/46), 76.42 (s78); seed averaging on s81's coupon model gave no gain (76.49–76.66 over five seeds).
Code is frozen as `v1.0` on Dec 1. If asked "is that your best?": "These are final-run simulations on the code we
submit; the frozen v1.0 runs are what we report."

---

## Part 5: Rehearsal plan

| Day | What | Who |
|---|---|---|
| 1 | Everyone reads Part 1 aloud; each person explains two or three primer ideas in their own words | all |
| 2 | Each speaker performs their slides with a stopwatch against the per-slide targets | 1, 2, 3, 4 |
| 3 | Cross-questioning: each speaker is asked 5 questions on **another** speaker's leg (their backup leg) | all |
| 4 | Full run-through with the deck, aim at 7:15, then 10 minutes of Q&A from `mock_qa.md` | all |
| 5 | Headlines 77.87 is in the master deck (slides 5, 10, 11; done Nov 30); one last timed run | all |

**Checklist before Dec 3**
- [ ] Names in Part 0. Deck changes go into the master `Actual Final Presentation.pptx` via `patch_deck.py`
      (never a rebuild: it would undo the team's colours and wording).
- [x] Headlines 77.87 in (slides 5, 10, 11), Nov 30: `Actual Final Presentation (headlines 77.87).pptx`.
- [ ] One sentence on what coupon predicts (from its README) into Part 2.
- [ ] Timed run-through: total ≤ 7:30, each speaker within ±10 s of 1:50.

---

## Part 6: Topic-wise roadmap to learn the whole architecture (with AI assistance)

This roadmap is for **anyone** (a teammate, a grader, a future maintainer) who wants to understand SuperAgent end to
end. It follows the same journey as the talk, one topic at a time. Each topic lists **what to learn**, **what to
read**, **prompts to give an AI assistant** (Claude, ChatGPT, Copilot, or any assistant that can read files), and a
**checkpoint**: a question you must answer in your own words, without looking, before moving on.

### How to use an AI assistant on this repo (read first)

1. **Give it the map first, not the whole repo.** Start a session with `README.md`, `CLAUDE.md` (project rules) and
   this script's Part 1. Then add **one module at a time**. Small context gives better explanations than 13,000
   lines at once.
2. **Ask it to teach, not to summarise.** Good prompt pattern:
   *"Explain `<file>` to someone who knows Python but not ML. First the purpose in two sentences, then the main
   functions in call order, then one concrete example with made-up numbers, then three questions to test me."*
3. **Make it trace real data.** *"Walk me through what happens to one row of the coupon table in `<file>`,
   step by step."*
4. **Verify claims against the code.** Ask: *"Quote the exact lines that do this."* Assistants sometimes invent
   function names; the quote proves it. Check numbers against `runs/<run>/summary.json`, never from memory.
5. **Explain it back.** After each topic, explain it to the assistant and ask: *"What did I get wrong or leave out?"*
6. **Safety rules (from `CLAUDE.md`):** never paste or upload the API key file, and never open `sa_vault/` (test
   labels). Don't paste whole training logs; use `runs/status.json` and `summary.json`.

### The roadmap (12 topics, about 8–10 hours in total)

| # | Topic | Time | Talk slide |
|---|---|---|---|
| 1 | The problem, the rules and the grading | 30 min | 1 |
| 2 | ML foundations: CV, OOF, holdout, metrics, SE | 60 min | 3, 6 |
| 3 | The run lifecycle: one command, stages, state, resume | 45 min | 1, 9 |
| 4 | Understanding the task folder | 45 min | 2 |
| 5 | Structure, profile, seal and folds | 60 min | 3 |
| 6 | The floor and the model families | 60 min | 4 |
| 7 | The LLM layer and cost accounting | 45 min | 5, 9 |
| 8 | Warm-up: schema engineer and analyst | 30 min | 5 |
| 9 | The planner loop and the paired gate | 75 min | 6 |
| 10 | Codegen and the sandbox | 45 min | 7 |
| 11 | Stacking, selection, packaging and verify | 60 min | 8, 9 |
| 12 | Robustness, ablations and the evidence trail | 60 min | 9, 10, 11 |
| ★ | Capstone: run it yourself and trace one decision | 60 min | all |

#### Topic 1: The problem, the rules and the grading (30 min)
- **Learn:** what the course asks for (one general agent, unseen task, ≤ RMB 20 per task, no human help); how the
  40 points are split; why "no task-specific logic" is a hard rule.
- **Read:** `docs/course/AIAA3102 - Final Project - Full Assignment Requirements.md`, `docs/course/Final Project Grading Rubric.md`,
  `README.md`, the "Grading rubric" and "Never" sections of `CLAUDE.md`.
- **Ask the AI:** *"From these two documents, list every constraint the agent must satisfy, and for each one say how
  a program could violate it by accident."*
- **Checkpoint:** Why are valid predictions on all three tasks worth about 4.5 points even if we rank last?

#### Topic 2: ML foundations (60 min)
- **Learn:** classification, labels, train vs test; 5-fold cross-validation; out-of-fold (OOF) predictions; the
  locked holdout; accuracy vs macro-F1; standard error; a paired comparison on the same folds; a one-sided
  t-interval lower bound.
- **Read:** Part 1 of this script; `superagent/metrics.py` (metric registry); `superagent/evaluate.py` (scores,
  paired gate, selection rule); `superagent/folds.py` (folds and holdout).
- **Ask the AI:** *"Using `evaluate.py`, compute the paired gate by hand for these five fold differences:
  +0.8, +0.3, +0.9, +0.4, +0.7. Is it confirmed? Then show me five differences with the same mean that fail."*
- **Checkpoint:** Why compare models on the *same* folds instead of comparing two CV averages?

#### Topic 3: The run lifecycle (45 min)
- **Learn:** `superagent run <task_dir> --out <run_dir>` runs a fixed list of stages (load → weights → floor →
  warm-up → planner → stack → select → package → verify); each stage's result is saved, so a crashed run resumes
  where it stopped; the watchdog restarts a dead run.
- **Read:** `superagent/cli.py` (entry point and stage order), `superagent/state.py` (run state and resume),
  `superagent/watchdog.py`, `config.yaml` (every tunable in one place).
- **Ask the AI:** *"Draw the stage order of `superagent run` as a numbered list from `cli.py`, and for each stage name
  the file that does the work and the files it writes into the run folder."*
- **Checkpoint:** A run is killed in the middle of the planner. What happens when you rerun the same command, and
  why doesn't it pay for the LLM calls twice?

#### Topic 4: Understanding the task folder (45 min)
- **Learn:** the rule-based reader that turns any folder into a `TaskSpec` (data type, target, id, classes, metric);
  LLM loader synthesis for unknown formats and its contract check; the README cross-check where rules win;
  one image reader for every image path.
- **Read:** `superagent/task.py`, `superagent/loadgen.py`, `superagent/parsecheck.py`, `superagent/imgread.py`.
- **Ask the AI:** *"What fields does a TaskSpec have, and for each one, which rule in `task.py` fills it? What makes
  the run stop at minute 0?"*
- **Checkpoint:** Why do the rules beat the LLM when they disagree about the metric?

#### Topic 5: Structure, profile, seal and folds (60 min)
- **Learn:** structure detectors (pairs, groups, ordinal levels, missing-as-signal) use statistics only; the profile
  is the LLM's summary of the data (it never sees individual rows or test labels); leak suspects are dropped; the seal fingerprints every input and keeps
  test labels out; grouped folds keep an entity in one fold.
- **Read:** `superagent/structure.py`, `superagent/profile.py`, `superagent/seal.py`, `superagent/folds.py`,
  `superagent/hygiene.py` (what may leave the machine in a prompt).
- **Ask the AI:** *"Show me how `structure.py` detects an antisymmetric pair without reading column names. Then
  explain why random folds would give a lying CV score on such data."*
- **Checkpoint:** The naive baseline on headlines lost 17.8 points. Which detector prevents that, and how?

#### Topic 6: The floor and the model families (60 min)
- **Learn:** the floor per modality (LightGBM; TF-IDF + logistic regression; frozen DINOv2 + logistic regression);
  pipelines as picklable objects; the menu as a typed list of allowed experiments with guards; frozen encoders vs
  fine-tuned encoders; the run-time weight fetch; the big-model stage (`heavy_decision.py`: probe, LLM proposer,
  devil's advocate; options = the large fine-tunes the menu admits on this GPU and time left).
- **Read:** `superagent/pipelines/__init__.py`, `superagent/pipelines/finetune.py`, `superagent/menu.py`,
  `superagent/encoders.py`, `superagent/features.py`, `superagent/weights.py`, `heavy_rungs` and `heavy_planner`
  in `superagent/ladder.py`.
- **Ask the AI:** *"List every menu family in `menu.py` with one line on what it trains and one line on when the
  guard refuses it."*
- **Checkpoint:** Why is the floor built with zero LLM calls, and what happens if the GPU runs out of memory?

#### Topic 7: The LLM layer and cost accounting (45 min)
- **Learn:** `llm.py` is the only file allowed to call an API (a test enforces it); the pro and flash models; the
  ledger records every call (model, tokens, unit price, cost); the governor switches pro → flash at 75 % and stops
  the planner at 90 %; cached answers are replayed on resume; the TA's cost rules.
- **Read:** `superagent/llm.py`, `superagent/ledger.py`, `superagent/costs.py`, `prices.yaml`, the "Cost accounting"
  section of `CLAUDE.md`.
- **Ask the AI:** *"Trace one planner LLM call from the request to the ledger line. Where is the worst-case cost
  checked before sending?"*
- **Checkpoint:** How are cache hits and failed retries counted toward the RMB 20 budget?

#### Topic 8: Warm-up: schema engineer and analyst (30 min)
- **Learn:** the schema engineer proposes features from column names and the README and keeps each only if
  leave-one-out shows it helps; the analyst writes up to three hypotheses with predicted gains; both are cached.
- **Read:** `superagent/schema.py`, `superagent/analyst.py`.
- **Ask the AI:** *"What exactly does the schema engineer's prompt contain, and what is never allowed in it?
  Show me the leave-one-out loop."*
- **Checkpoint:** What is a hypothesis in this system, and why write it down *before* running the experiment?

#### Topic 9: The planner loop and the paired gate (75 min, the heart)
- **Learn:** one round: the LLM sees the fact sheet, top results, recent tries, failures, budget and diagnostics →
  two blind proposals → the menu admits or refuses → the sandbox runs it → the paired gate decides → the outcome is
  written to `hypotheses.jsonl` and fed back; the stop rules the LLM can't override; the LLM-free alternatives
  (default ladder, random policy, whitelist, portfolio) used as ablation arms.
- **Read:** `superagent/planner.py`, `superagent/diagnostics.py`, `superagent/ladder.py`,
  `superagent/random_policy.py`, the gate in `superagent/evaluate.py`; then one real `hypotheses.jsonl` from `runs/`.
- **Ask the AI:** *"Here is one round's entry from `hypotheses.jsonl`. Explain every field, and tell me which line of
  `planner.py` produced it."*
- **Checkpoint:** Name the four stop rules and explain why the LLM can't overrule them.

#### Topic 10: Codegen and the sandbox (45 min)
- **Learn:** the LLM may write only `make_features(df)` or `augment(X, y)`; six gates (parse, import allow-list, 2 %
  dry run, shape and row-independence, full CV, paired gate); up to 3 repairs; at most 3 codegen experiments per
  run; every experiment runs in its own process with a memory cap, no network and a timeout.
- **Read:** `superagent/codegen.py`, `superagent/sandbox.py`, `superagent/sandbox_site/`, `superagent/executor.py`.
- **Ask the AI:** *"Write three malicious or buggy `make_features` functions and tell me which gate stops each one."*
- **Checkpoint:** How does the row-independence check catch a function that peeks at other rows?

#### Topic 11: Stacking, selection, packaging and verify (60 min)
- **Learn:** the stacker learns from OOF predictions only and must pass the gate; selection takes the simplest
  candidate within 1 SE (linear < gbdt < embed < finetune < stack); the holdout is opened once; the packager writes
  `predictions.csv` and a standalone `predict.py`, reruns it in a fresh process and diffs; `verify` rechecks hashes,
  outputs and the ledger.
- **Read:** `superagent/stack.py`, `superagent/selection.py`, `superagent/postprocess.py`, `superagent/package.py`,
  `superagent/predict_core.py`, `superagent/report.py`.
- **Ask the AI:** *"Given three candidates with CV 76.13 ± 0.40 (gbdt), 76.30 ± 0.45 (stack), 75.90 ± 0.35 (linear),
  which does `selection.py` ship and why?"*
- **Checkpoint:** Why do we need a holdout when we already have cross-validation?

#### Topic 12: Robustness, ablations and the evidence trail (60 min)
- **Learn:** the 14 injected fault cases (API outage, revoked key, kill mid-run, out of memory, corrupt images,
  huge tables) and how each recovers; the ablation (switch one part off, measure the drop); where the evidence for
  the autonomy grade lives.
- **Read:** `faults/suite.py`, `tests/test_faults.py`, `scripts/ablation.py`, one `runs/<run>/summary.json` and
  `final/run_report.md`, the "Current status" of `PLAN.md`, the last ~60 lines of `DEVELOPMENT.md`.
- **Ask the AI:** *"From `faults/suite.py`, make a table: fault, how it is injected, what the agent does, what the
  test checks."*
- **Checkpoint:** On coupon, the LLM-free ladder tied the full agent. What is the honest argument that the LLM
  still adds value?

#### Capstone: run it yourself and trace one decision (60 min)
1. Set up from a clean clone: `uv sync --frozen --extra dev` (see `README.md`).
2. Run a practice set: `.venv\Scripts\superagent run <practice_task_dir> --out <scratch_run_dir>`, then
   `superagent verify <scratch_run_dir>`.
3. Open the run folder with your AI assistant and trace **one** confirmed hypothesis from proposal to gate to the
   shipped model: *"Find the hypothesis that produced the shipped model, show me its gate numbers, and explain why
   selection picked it."*
4. Explain the whole journey (slides 1–13) aloud in five minutes. If you can, you understand the system.

**A good final self-test** (answer all ten without notes): What is a TaskSpec? Why grouped folds? What does the
floor guarantee? What does the LLM never see? What does the paired gate compute? What can codegen write, and what
stops it? Who picks the final model? What does `verify` check? What happens when the API is down? What triggers
the heavy stage, and why isn't it hard coding?
