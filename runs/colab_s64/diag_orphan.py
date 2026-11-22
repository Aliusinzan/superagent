"""Standalone diagnostic: why does kill_tree miss the orphaned grandchild on Linux (Colab)?
Reproduces the _tree_hang pattern: worker -> short-lived middle -> setsid grandchild (orphan).
Reports ppid/status of the grandchild, whether a psutil snapshot finds it, and whether
(a) PR_SET_CHILD_SUBREAPER in the worker or (b) an env-marker scan would find it."""
import ctypes, os, subprocess, sys, time, signal, json
import psutil

print("pid1:", open("/proc/1/cmdline", "rb").read()[:80], flush=True)

MID = ("import subprocess, sys; "
       "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], start_new_session=True); "
       "open('gc.pid', 'w').write(str(p.pid))")


def worker_code(subreaper: bool) -> str:
    pre = ("import ctypes; ctypes.CDLL(None).prctl(36, 1, 0, 0, 0);" if subreaper else "")
    return (pre + "import subprocess, sys, time; subprocess.run([sys.executable, '-c', %r], check=True); "
            "time.sleep(600)" % MID)


def run(label: str, subreaper: bool) -> None:
    for f in ("gc.pid",):
        if os.path.exists(f):
            os.remove(f)
    env = dict(os.environ, SA_SANDBOX_TOKEN="tok-" + label)
    w = subprocess.Popen([sys.executable, "-c", worker_code(subreaper)], start_new_session=True, env=env)
    for _ in range(50):
        if os.path.exists("gc.pid") and open("gc.pid").read().strip():
            break
        time.sleep(0.2)
    gc = int(open("gc.pid").read())
    time.sleep(1)
    g = psutil.Process(gc)
    print(f"[{label}] worker={w.pid} grandchild={gc} ppid={g.ppid()} status={g.status()} "
          f"sid={os.getsid(gc)} pgid={os.getpgid(gc)}", flush=True)
    snap = [p.pid for p in psutil.Process(w.pid).children(recursive=True)]
    print(f"[{label}] psutil snapshot of worker descendants: {snap}  -> finds grandchild: {gc in snap}", flush=True)
    marked = []
    for p in psutil.process_iter():
        try:
            if p.environ().get("SA_SANDBOX_TOKEN") == "tok-" + label:
                marked.append(p.pid)
        except psutil.Error:
            pass
    print(f"[{label}] env-marker scan: {marked}  -> finds grandchild: {gc in marked}", flush=True)
    os.killpg(w.pid, signal.SIGKILL)
    for p in snap:
        try:
            psutil.Process(p).kill()
        except psutil.Error:
            pass
    w.wait()
    time.sleep(1.5)
    alive = psutil.pid_exists(gc) and psutil.Process(gc).status() != psutil.STATUS_ZOMBIE
    st = psutil.Process(gc).status() if psutil.pid_exists(gc) else "gone"
    print(f"[{label}] after killpg+snapshot kill: grandchild {st} (alive={alive})", flush=True)
    for pid in marked:  # cleanup
        try:
            psutil.Process(pid).kill()
        except psutil.Error:
            pass


run("plain", False)
run("subreaper", True)
print("done")
