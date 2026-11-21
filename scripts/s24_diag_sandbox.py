"""S24 gpu2 diagnostic (session 59): the one v0.3 nightly failure that is NOT the missing-benchmark class.

tests/test_sandbox.py::test_memory_cap_stops_a_40gb_allocation passed its first part on the gpu2 clean clone
(40 GB under the auto cap -> failed:memory) but its second part returned failed:error after ~0.8 s where the
test expects failed:memory (2 GB under an explicit mem_cap_gb=1.0). executor.py:204 maps every worker exit
code other than EXIT_MEMORY/EXIT_OOM to failed:error, and failed:memory needs the worker to raise a
classifiable MemoryError itself (executor.py:48-49, 302-306). The open question is therefore how the worker
died: a clean "unable to allocate" (exit EXIT_MEMORY, error.json present) versus a hard kill by the job
commit limit while still starting up / importing (raw NTSTATUS code, no error.json, peak_mem_gb pinned near
the 1.0 GB cap). pytest truncates the result repr, so this script prints the full evidence for both the
failing call and the control call (the test's third part, cap off, which the nightly never reached):
  - the worker's raw exit code (captured by wrapping Sandbox.popen; EX._spawn returns only the mapped
    status string, executor.py:180-204),
  - the complete result dict, error.json / cv.json existence, and result["sandbox"] incl. peak_mem_gb,
  - the tail of exps/<id>/log.txt, the worker's merged stdout+stderr (executor.py:184-187; there is no
    stderr.log).

Read-only on the repo: all artifacts go under a fresh temp dir (kept, path printed). Run on gpu2 with the
checkout's venv from the repo root or point argv[1] at it:
    D:\\superagent\\.venv\\Scripts\\python.exe runs\\s24_diag_sandbox.py D:\\superagent
argv[1] defaults to this script's parent's parent (runs/ in a checkout). Needs the dev extra (imports the
test fixtures verbatim: test_executor._run_dir, test_sandbox.PLUGIN).
"""
import json
import sys
import tempfile
from pathlib import Path


def main() -> int:
    here = Path(__file__).resolve()
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parents[1]
    if not (root / "superagent").is_dir():
        print(f"no superagent package under {root}", file=sys.stderr)
        return 2
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "tests"))

    import superagent.executor as EX
    import superagent.sandbox as SB
    from test_executor import _run_dir
    from test_sandbox import PLUGIN

    # _spawn returns only (status, report); keep the Popen objects it hands out so the raw exit code,
    # set by _spawn's proc.wait(), is still readable after run_experiment returns.
    procs: list = []
    real_popen = SB.Sandbox.popen

    def spy_popen(self, args, cwd, stdout, env=None):
        p = real_popen(self, args, cwd=cwd, stdout=stdout, env=env)
        procs.append(p)
        return p

    SB.Sandbox.popen = spy_popen

    tmp = Path(tempfile.mkdtemp(prefix="s24_diag_"))
    run, _ = _run_dir(tmp)
    plugin = tmp / "plugin_sandbox.py"
    plugin.write_text(PLUGIN, encoding="utf-8")
    print(f"repo={root}\ntmp={tmp}\nEXIT_OOM={EX.EXIT_OOM}  EXIT_MEMORY={EX.EXIT_MEMORY}")

    for exp_id, cap in (("hog2_under_cap", 1.0), ("hog2_cap_off", 0)):   # 0 = cap off (executor.py:63)
        del procs[:]
        r = EX.run_experiment(run, exp_id, {"family": "_hog", "gb": 2, "plugin": str(plugin)},
                              timeout_s=300, mem_cap_gb=cap)
        d = run / "exps" / exp_id
        print(f"\n==== {exp_id} (mem_cap_gb={cap}) ====")
        print("returncodes:", [p.returncode for p in procs])
        print("error.json:", (d / "error.json").exists(), "| cv.json:", (d / "cv.json").exists(),
              "| peak_mem_gb:", (r.get("sandbox") or {}).get("peak_mem_gb"))
        print(json.dumps(r, indent=1, ensure_ascii=False)[:6000])
        if (d / "log.txt").exists():   # worker stdout+stderr merged, incl. the "--- sandbox {...}" report line
            print("---- log.txt tail ----")
            print("\n".join((d / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()[-80:]))
    print("\ntemp dir kept for inspection:", tmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
