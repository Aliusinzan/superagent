# Open questions — decision brief + cross-verification pack (end of session 64, 2026-11-22 ~17:00 +05:30)

Written for the user (to decide) and for an external reviewing agent (to re-verify each claim from the artifacts named).
Nothing below is implemented unless it says "implemented". No LLM call, no paid run, `sa_vault` untouched, no secrets opened this session.

## 0. State at session end (verify with these)
- Repo: `main` = `2c3e0c6` plus this brief's docs-only commit. Product code at `5d8207d` (sandbox BLAS fix) + `eed9446` (Linux kill_tree snapshot). Untracked: `bench/hardware_DESKTOP-U1MNRTJ.json` (machine-local benchmark, intentionally not committed).
- **gpu2 full offline suite, code `2c3e0c6` (queue `s64b-full-suite`, job `pytest_full_s64b`): 545 passed, 2 skipped, 0 failed, 1438 s.** Evidence: `ssh gpu2 "Get-Content D:\superagent\runs\logs\pytest_full_s64b.out.log -Tail 6"`. Skips = fault case 3 (no `bench/hardware.json` rates) and the firewall-rule test (needs admin script). Confirms the S64 BLAS fix (`5d8207d`) on the full suite.
- An earlier gpu2 run, `s64-full-suite`, FAILED to mean anything: 257 errors, all `PermissionError: [WinError 5] Access is denied: 'D:\superagent\.pytest_tmp'`. Cause: that folder had been created by an interactive SSH session; the scheduled task `sa_job` (user Lucky, limited) could not clean it. Fix: deleted the folder, relaunched under a new queue id. Not a code bug.
- **Colab (L4, session `sa_s64b`, bundle at `2c3e0c6`): 2 failed, 526 passed, 19 skipped, 1302 s.** Evidence (downloaded before stop): `runs/colab_s64/{summary.json,pytest.log,run.log,poll.log}`. Failures: `test_fault_case_quick[10]` and `test_timeout_leaves_no_stray_processes`.
- Colab sessions: **none active** (`colab sessions` -> "No active sessions found on server"); `sa_s64b` and `sa_diag` both stopped. Balance 589.83 CU before the diagnostic (~0.7 CU spent since). Earlier sessions `sa_s63`, `sa_s64` vanished before completing (VM recycle; cause unproven — the polled `sa_s64b` survived 22 min, consistent with an idle-reclaim theory but not proof).
- Diagnostic of the Linux orphan failure: `runs/colab_s64/diag_orphan.py` (script) and `diag_orphan.out` (output), run on L4 session `sa_diag`.

## Question A — gpu2 OpenBLAS / memory-cap classification   [ALREADY IMPLEMENTED in S64; confirm or revert]
- Problem: under a small job cap on a many-core CPU, OpenBLAS reserves a buffer per thread at `import numpy`, exceeds ~1 GB, and hard-exits ("OpenBLAS error: Memory allocation still failed after 10 retries") -> executor maps exit code to `failed:error`, test wants `failed:memory` (`tests/test_sandbox.py::test_memory_cap_stops_a_40gb_allocation`, part 2).
- Implemented (`5d8207d`, `superagent/sandbox.py` `worker_env`, ~line 118-125): when a cap is set, `OPENBLAS/OMP/MKL_NUM_THREADS = max(1, min(cpu_count, cap_GB))` via `setdefault`. Auto cap (75% RAM) leaves threads effectively unchanged.
- Verified: gpu2 `tests/test_sandbox.py` 4 passed 1 skipped after the fix; gpu2 full suite 545 passed. Main (i3) already passed this test before the fix, so only gpu2 exercises it.
- Alternative not taken: a machine guard (skip) on the test. Weaker: leaves real runs under a cap dying unclassifiably on big machines.
- Note for the reviewer: the user's explicit go for this implementation is not recorded in the DEVELOPMENT.md text I read; it was committed in session 64. Treat as "implemented, awaiting user confirmation".
- Risk: throttling BLAS threads under a tight cap can slow linear-algebra-heavy families on many-core machines; only applies when a cap < core count (GB) is set. Recommendation: **keep**.

## Question B — Linux stray-orphan kill   [diagnosed; fix NOT implemented — needs decision]
- Failing test: `test_timeout_leaves_no_stray_processes` (Linux only; Windows uses a Job Object and passes). Fails identically at S60 and S64: "orphaned grandchild N survived the timeout kill".
- S63 attempt (`eed9446`: snapshot `psutil` descendants before `killpg`) did NOT fix it. Reason (proven by diagnostic): the test plugin spawns a `setsid` grandchild through a short-lived middle process that exits at once, so the grandchild is re-parented to PID 1 (`/sbin/docker-init` on Colab) long before the timeout; the worker has no descendants left to snapshot. Zombie theory REJECTED: `_wait_gone` already treats zombies as gone, and the grandchild was `sleeping`.
- Diagnostic output (verbatim essentials, `runs/colab_s64/diag_orphan.out`): plain worker: `ppid=1`, snapshot `[]`, after killpg+snapshot-kill grandchild `sleeping (alive=True)`. Worker with `prctl(PR_SET_CHILD_SUBREAPER)`: `ppid=<worker>`, snapshot `[grandchild]`, after kill `gone`. Env-marker scan finds the grandchild in both cases (not tested for actually killing).
- Options:
  1. **Subreaper (recommended):** worker bootstrap (Linux only) calls `prctl(36, 1)` so orphans re-parent to the worker; existing `kill_tree` then finds and kills them. ~5 lines of ctypes. Keeps the strict "no strays" guarantee. Needs a Linux re-verify (Colab, ~2 min for `tests/test_sandbox.py`, ~22 min full). Caveat: must be called in the worker process itself (`superagent.executor` bootstrap), before user plugin code runs; in-worker only; reaping duty: the worker must not block exit on zombies (diagnostic shows `sleeping` children, fine).
  2. **Env-marker scan:** put a per-run token in the worker env; on kill, scan `psutil.process_iter()` and kill processes carrying it. No prctl, works through re-parenting, but misses children that scrub their env and costs an O(all processes) scan.
  3. **Skip on non-Windows + documented limitation:** zero product risk, but weakens the clean-kill guarantee on Linux and the rubric's resource-cap compliance story (rubric: Execution/reproducibility 2 pts mentions clean-clone and cap compliance).
- Why it matters: Colab/Linux is the likely clean-clone environment for the Dec 3 reproducibility check. A red full suite there is visible to graders; B-as-product makes it green by design.

## Question C — fault case 10 clean-clone guard   [test-only, 1 line; needs decision]
- Evidence: fails on Colab (`runs/colab_s64/pytest.log`): `test_fault_case_quick[10]`, checks `"l01 ok after one halved retry": false` and `"a ladder rung ended failed:oom after two attempts": false`, note "floor family image_cnn; ladder results []" (the ladder never ran on the slow CPU floor-fallback path). Also failed on the i3 (S62) and Colab (S60). PASSES on gpu2 (S64b).
- Proposed fix: `tests/test_faults.py:23` -> `_QUICK_NEEDS_RATES = {3: ("embed_text",), 9: ("gbdt_lightgbm",), 10: ("embed_image",)}` (same S59 pattern as cases 3 and 9: skip with a named reason when `bench/hardware.json` rates are missing on a clean clone).
- Trade-off: hides a real-but-environment-dependent timing sensitivity on clean clones; the case still runs wherever rates exist (main/gpu2). Alternative: raise that case's time margin (product/test-timing change, untested). Recommendation: **apply the guard** (consistent with S59, test-only).
- With B(1) + C, expected clean-clone Linux result: 0 failed (verify by re-running the Colab suite).

## Standing decisions from session 58 (unchanged, none implemented)
1. **Enable 4.5 (LLM rubric features):** K9 passed on all three sets; flip `rubric.enabled: true` or ship disabled as "built, K9-passed, held for time/cost". TA Q4 (2026-11-20) allows it under autonomy (no hand-written rubric/keep-drop) and counts annotation cost toward the RMB 20 budget.
2. **Lift `codegen_max` 3:** K2 now PASS (s55, 0/16 failures); lift per-run cap / promote tree search, or stay conservative.
3. **Unseen-task `--budget-min`:** runbook proposes 600; confirm by the Nov 30 freeze (TA allows 24 h; RMB 20/task cap still applies).
4. **Slide owners:** presentation is 12/40 pts; assign [TEAM] owners in `docs/deliverables/`, rehearse Q&A Nov 26-30.

## Other unresolved / unverified items (so nothing is hidden)
- Colab session loss (`sa_s63`, `sa_s64`): cause unproven (idle reclaim vs time limit). Mitigation used: poll every 3 min. Reviewer can check `runs/colab_s64/poll.log`.
- Hygiene fix from S62 (`hygiene.WIN_PATH_RE` space handling) is committed and tested (13 passed, tests/test_hygiene.py); reviewer may sanity-check for false positives on prose containing slashes.
- Alt LLM provider for the new machine (campus API is VPN-only): placeholders exist; needs a matching `config.yaml` `llm` profile — user decision, not blocking tests.
- Migration zip (`C:\Users\Lucky\superagent_migration_ed49bf2.zip`) was built at S61; this machine (DESKTOP-U1MNRTJ) is the migration target; `sa_vault` was hand-carried by the user, never read by the agent.

## Suggested reviewer checklist
1. `git log --oneline -10` shows `5d8207d`, `eed9446`, `2c3e0c6`; `git diff eed9446 5d8207d -- superagent/sandbox.py` is the BLAS change only.
2. gpu2 log tail shows `545 passed, 2 skipped`.
3. `runs/colab_s64/pytest.log` has exactly two `_ test_...` failure headers (the two named above).
4. `runs/colab_s64/diag_orphan.out` matches the numbers quoted in Question B (ppid 1 / empty snapshot / alive vs ppid=worker / found / gone).
5. `colab sessions` -> none active.
