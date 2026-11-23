# Session 64 Decision Recommendations – Elaborate Brief

**Date:** November 23, 2026  
**Based on:**  
- `open-questions-s64-review.md` (Review 1)  
- `AIAA3102_S64_Rubric_Review.md` (Review 2)  
- `OPEN_QUESTIONS_S64.md` (Decision brief / cross-verification pack)  

**Purpose:** This document consolidates the findings and recommendations from the two independent reviews and adds further analysis to produce a definitive, actionable plan for the team. It expands on the concise “best choice” summary and provides the detailed rationale, evidence, acceptance criteria, risks, and step‑by‑step verification procedures needed before the upcoming freeze (November 30) and the final reproducibility check (December 3).

---

## 1. Executive Summary

Both reviewers reached nearly identical conclusions. The optimal path forward is:

| Decision | Recommended Action | Priority |
|----------|-------------------|----------|
| **A. BLAS thread limit** | **Keep** the implemented `setdefault` change (commit `5d8207d`). | Low‑medium |
| **B. Linux timeout cleanup** | **Implement the subreaper fix** (worker calls `prctl(PR_SET_CHILD_SUBREAPER)`) and verify on a clean Linux clone before the freeze. | **Highest** |
| **C. Fault case 10 skip** | **Apply the narrow test‑only skip guard** (`_QUICK_NEEDS_RATES` includes case 10) **conditional** on confirming the missing image benchmark rate explains the empty ladder. | Medium |
| **Rubric features** | **Keep disabled** unless a pre‑freeze autonomous comparison demonstrates a meaningful validation gain within the RMB 20 budget. | Low |
| **Code‑generation cap** | **Retain the current cap of three** per run until evidence shows a higher cap improves results under identical limits. | Low |
| **Unseen‑task budget** | **Provisionally set to 600 minutes**; confirm fit within 24‑hour window by Nov 30. | Medium |
| **Presentation ownership** | **Assign slide owners immediately** and rehearse Q&A (Nov 26–30). | High (grade impact) |

The most critical engineering task is **B** – without it, the Linux clean‑clone suite will almost certainly fail, directly affecting the reproducibility grade (10% of the assignment) and the rubric’s resource‑cap compliance story.

---

## 2. Detailed Decision Analysis

### A. BLAS Thread Limit Under a Memory Cap

**Background**  
- Problem: On many‑core CPUs with a small memory cap, OpenBLAS reserves a buffer per thread at `import numpy`, exceeding ~1 GB and causing a hard exit. The executor mapped this to `failed:error`, but the test expected `failed:memory`.  
- Implemented fix (commit `5d8207d`, `superagent/sandbox.py`): When a cap is set, `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` are set via `setdefault` to `max(1, min(cpu_count, cap_GB))`. This preserves any existing environment values.  
- Verification: gpu2 full offline suite (commit `2c3e0c6`) passed 545, skipped 2, failed 0. The affected sandbox tests passed.

**Recommendation: KEEP**  
- Both reviews agree the fix should stay. It resolves the classification issue without breaking existing setups.  
- **Acceptance criteria:**  
  1. Verify effective thread values (`OPENBLAS_NUM_THREADS`, etc.) in the submission environment.  
  2. Confirm that a worker started under a tight cap still correctly classifies a genuine memory‑limit failure (i.e., the test `test_memory_cap_stops_a_40gb_allocation` passes with the expected `failed:memory`).  
- **Risk:** Throttling BLAS threads under a tight cap may slow linear‑algebra‑heavy families on many‑core machines. This only applies when `cap_GB < core_count`. No timing comparisons are available, but the trade‑off is acceptable given the correctness improvement.

---

### B. Linux Timeout Cleanup (Stray Orphan Process)

**Background**  
- Failing test: `test_timeout_leaves_no_stray_processes` (Linux only). A child process survives the timeout and continues consuming resources.  
- Root cause (proven by diagnostic on Colab L4): The test plugin spawns a `setsid` grandchild through a short‑lived middle process. The middle process exits immediately, so the grandchild is reparented to PID 1 (`/sbin/docker‑init`) long before the timeout. The worker’s descendant snapshot is empty, so `killpg` misses the orphan.  
- Diagnostic results:  
  - Plain worker: `ppid=1`, snapshot `[]`, after killpg grandchild still alive.  
  - Worker with `prctl(PR_SET_CHILD_SUBREAPER)`: `ppid=<worker>`, snapshot `[grandchild]`, after kill grandchild gone.

**Options Considered**  
1. **Subreaper (recommended):** Worker bootstrap (Linux only) calls `prctl(36, 1)` so orphans reparent to the worker; existing `kill_tree` then finds and kills them. ~5 lines of ctypes.  
2. **Env‑marker scan:** Tag processes with a per‑run token; on kill, scan all processes for the token. No `prctl` needed, but misses children that scrub their env and costs O(all processes).  
3. **Skip on non‑Windows:** Zero product risk, but weakens the clean‑kill guarantee and the rubric’s resource‑cap compliance story.

**Recommendation: IMPLEMENT OPTION 1 (SUBREAPER) BEFORE THE FREEZE**  
- Both reviews identify this as the highest‑priority engineering issue.  
- **Implementation notes:**  
  - Must be called in the worker process itself (`superagent.executor` bootstrap), before user plugin code runs.  
  - The worker must not block exit on zombies (diagnostic shows `sleeping` children, which is fine).  
- **Verification plan:**  
  1. Apply the subreaper change to the worker bootstrap.  
  2. Run the failing timeout test in isolation on Colab (~2 min).  
  3. Run the full Linux suite from a clean clone (~22 min).  
  4. Target: **0 failed**, with explanations for any additional skips.  
- **Impact:** A green Linux suite is essential for the December 3 reproducibility check. Without this fix, the suite will show failures, visible to graders.

---

### C. Fault Case 10 Clean‑Clone Guard

**Background**  
- Fault case 10 fails on Colab and i3 (S60, S62) but passes on gpu2 (S64b). The ladder never starts on the slow CPU floor‑fallback path, so retry assertions are never exercised.  
- Proposed test‑only fix: Add `10: ("embed_image",)` to `_QUICK_NEEDS_RATES` in `tests/test_faults.py`, mirroring the pattern for cases 3 and 9. This skips the test with a named reason when `bench/hardware.json` rates are missing.

**Recommendation: APPLY THE GUARD CONDITIONALLY**  
- Both reviews support a narrow skip, but **only if** the missing image benchmark rate is confirmed as the prerequisite that prevents the ladder from starting.  
- **Required steps:**  
  1. Compare the same quick case **with** and **without** the rate.  
  2. With the rate present, verify:  
     - Successful halved retry.  
     - Terminal out‑of‑memory result after two attempts.  
  3. If the prerequisite is absent, record the specific skip reason in the clean‑clone output.  
- **Rationale:** This keeps the test coverage on environments that have the rates (main/gpu2) while making the clean‑clone result deterministic. It avoids hiding a real timing sensitivity without evidence.  
- **Expected outcome with B+ C:** Clean‑clone Linux suite with 0 failures.

---

## 3. Standing Decisions (Session 58)

These decisions remain open and require team action before the freeze.

### 3.1 LLM Rubric Features (K9)
- **Status:** K9 passed on all three datasets.  
- **Recommendation:** Keep disabled unless an autonomous pre‑freeze comparison shows a meaningful validation gain or better next‑experiment decisions **at an acceptable cost**.  
- **Budget note:** If enabled, annotation calls must be included in the RMB 20 per‑task budget using the assignment’s official‑price accounting.  
- **Action:** Run a comparison under the same time/cost limits; if results are inconclusive, ship disabled with a note “built, K9‑passed, held for time/cost”.

### 3.2 Code‑Generation Cap (`codegen_max`)
- **Status:** K2 recorded zero crashes in 16 trials at the current cap of three.  
- **Recommendation:** Keep the current cap unless a comparison under identical limits demonstrates better validation results or more useful follow‑up experiments.  
- **Design/autonomy requirement:** Maintain a log trace showing how an experiment result influenced the agent’s next decision (required for the 30% design and autonomy component).

### 3.3 Unseen‑Task Budget
- **Proposal:** 600 minutes (10 hours of the allowed 24).  
- **Recommendation:** Use 600 minutes as a provisional launch setting.  
- **Verification:** Check that a representative end‑to‑end run leaves room for setup, prediction export, and log submission within the 24‑hour window. The unseen run must use the frozen SuperAgent and proceed without human intervention.  
- **Deadline:** Confirm by November 30 freeze.

### 3.4 Presentation Ownership
- **Weight:** Presentation accounts for 12 of 40 points (30% of the assignment).  
- **Recommendation:** Assign slide owners now. Rehearse Q&A during November 26–30.  
- **Rehearsal content:** Every team member should be able to explain:  
  - The trace from experiment result to next decision.  
  - Cost accounting (including any LLM annotation calls).  
  - How the agent keeps test data out of model selection.  
- **Deliverable:** Owners listed in `docs/deliverables/`.

---

## 4. Implementation Timeline & Verification Checklist

| Date | Action | Owner(s) |
|------|--------|----------|
| **Nov 23–24** | Implement subreaper fix (B) in `superagent/executor` bootstrap. | Dev |
| **Nov 24–25** | Run isolated timeout test on Colab; if passes, run full Linux suite. | Dev |
| **Nov 25** | Verify clean‑clone Linux suite: 0 failures, documented skips. | Dev |
| **Nov 25** | Confirm fault case 10 prerequisite (run with/without rate). | Dev |
| **Nov 26** | Apply conditional skip guard (C) if prerequisite confirmed. | Dev |
| **Nov 26–30** | Assign presentation slides; rehearse Q&A. | All |
| **Nov 28** | Run pre‑freeze comparison for LLM rubric (if desired). | Dev |
| **Nov 29** | Final autonomous runs on both released tasks with frozen version. | Dev |
| **Nov 30** | Freeze: confirm unseen‑task budget (600 min), finalize all decisions. | Team |
| **Dec 3** | Reproducibility check (clean‑clone Linux run). | Grader |

**Verification Checklist (from brief):**
1. `git log --oneline -10` shows `5d8207d`, `eed9446`, `2c3e0c6`.  
2. `git diff eed9446 5d8207d -- superagent/sandbox.py` is the BLAS change only.  
3. gpu2 log tail shows `545 passed, 2 skipped`.  
4. `runs/colab_s64/pytest.log` has exactly two failure headers (`test_fault_case_quick[10]` and `test_timeout_leaves_no_stray_processes`).  
5. `runs/colab_s64/diag_orphan.out` matches quoted numbers (ppid 1 / empty snapshot / alive vs ppid=worker / found / gone).  
6. `colab sessions` → no active sessions.  
7. Submission runs: both released tasks executed autonomously with the same final version; test accuracy traceable to runnable prediction solution, including preprocessing and execution logs.  
8. Model‑call, token‑usage, and cost records retained for reported runs.

---

## 5. Conclusion

The path to a successful submission is clear:

- **Keep A** – it’s already implemented and verified; just double‑check the environment.  
- **Fix B immediately** – this is the linchpin for a clean Linux reproducibility result.  
- **Conditionally apply C** – but only after documenting the calibrated run that exercises the retry ladder.  
- **Defer the rubric and code‑generation changes** until evidence justifies them within the budget.  
- **Lock in the 600‑minute unseen budget** and **assign presentation owners now** to maximize the 30% presentation score.

By focusing on B first, then validating A and C, and finally polishing the presentation and autonomous runs, the team will meet the freeze requirements and be well positioned for the December 3 reproducibility check.

---

*This document synthesizes the recommendations of two independent reviewers and adds implementation details. It should be treated as the definitive decision record for Session 64.*