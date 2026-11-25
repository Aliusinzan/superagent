"""Module 3.1 acceptance: memory cap, no network, clean kill (no stray processes), working directory."""
import json
import os
import sys
import time

import pytest

from superagent.executor import run_experiment
from superagent.sandbox import firewall_rule_active, sandbox_python, worker_env
from test_executor import _run_dir, _wait_gone

PLUGIN = r'''
import json, os, socket, subprocess, sys, time
import numpy as np
from superagent.pipelines import register

class _Prior:
    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))
    def _prior(self, y):
        self.p = np.bincount(y, minlength=self.spec.n_classes) / len(y)
        return self

@register("_hog")
class Hog(_Prior):
    def __init__(self, spec, gb=1.0):
        self.spec, self.gb = spec, gb
    def fit(self, X, y):
        a = np.ones(int(self.gb * 2**30) // 8)   # committed and touched
        a[::4096] = 2.0
        del a
        return self._prior(y)

PROBE = """
import socket, json, sys
out = {}
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3).close(); out["child_ip"] = "connected"
except OSError as e:
    out["child_ip"] = type(e).__name__ + ": " + str(e)
print(json.dumps(out))
"""

@register("_net")
class Net(_Prior):
    def __init__(self, spec):
        self.spec = spec
    def fit(self, X, y):
        out = {"cwd": os.getcwd(), "env_keys": sorted(os.environ), "hf_offline": os.environ.get("HF_HUB_OFFLINE"),
               "exe": sys.executable}
        for name, fn in [("ip", lambda: socket.create_connection(("1.1.1.1", 53), timeout=3).close()),
                         ("dns", lambda: socket.getaddrinfo("example.com", 80)),
                         ("http", lambda: __import__("urllib.request").request.urlopen("http://example.com",
                                                                                         timeout=5).read(10))]:
            try:
                fn(); out[name] = "connected"
            except Exception as e:  # noqa: BLE001
                out[name] = type(e).__name__ + ": " + str(e)
        a, b = socket.socketpair(); a.sendall(b"x"); out["loopback"] = b.recv(1).decode(); a.close(); b.close()
        out.update(json.loads(subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True,
                                             timeout=60).stdout))
        with open("net_probe.json", "w", encoding="utf-8") as f:
            json.dump(out, f)
        return self._prior(y)

@register("_tree_hang")
class TreeHang:
    """Starts a grandchild through a short-lived middle process (so the grandchild is an orphan), then hangs."""
    def __init__(self, spec):
        pass
    def fit(self, X, y):
        mid = ("import subprocess, sys; flags = 0x8 if sys.platform == 'win32' else 0; "
               "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], creationflags=flags, "
               "start_new_session=sys.platform != 'win32'); open('grandchild.pid', 'w').write(str(p.pid))")
        subprocess.run([sys.executable, "-c", mid], check=True)
        time.sleep(600)
'''


@pytest.fixture()
def run(tmp_path):
    run, _ = _run_dir(tmp_path)
    plugin = tmp_path / "plugin_sandbox.py"
    plugin.write_text(PLUGIN, encoding="utf-8")
    return run, str(plugin)


@pytest.mark.skipif(os.name != "nt", reason="memory cap is a Windows Job Object")
def test_memory_cap_stops_a_40gb_allocation(run):
    run, plugin = run
    t = time.time()
    r = run_experiment(run, "hog40", {"family": "_hog", "gb": 40, "plugin": plugin}, timeout_s=300)
    assert r["status"] == "failed:memory", r
    assert r["error"]["kind"] == "memory" and len(r["attempts"]) == 1   # host memory: not retried
    assert r["sandbox"]["job_object"] and r["sandbox"]["mem_cap_gb"] > 1
    assert time.time() - t < 120

    # the cap, not the machine, stops it: 2 GB fails under a 1 GB cap and passes with the cap off
    r = run_experiment(run, "hog2", {"family": "_hog", "gb": 2, "plugin": plugin}, timeout_s=300, mem_cap_gb=1.0)
    assert r["status"] == "failed:memory", r
    r = run_experiment(run, "hog2_free", {"family": "_hog", "gb": 2, "plugin": plugin}, timeout_s=300, mem_cap_gb=0)
    assert r["status"] == "ok", r
    assert r["sandbox"]["mem_cap_gb"] is None and r["sandbox"]["peak_mem_gb"] > 2


def test_network_blocked_offline_env_and_workdir(run, monkeypatch):
    run, plugin = run
    monkeypatch.setenv("SA_LLM_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("SOME_SERVICE_TOKEN", "t")
    r = run_experiment(run, "net", {"family": "_net", "plugin": plugin}, timeout_s=300)
    assert r["status"] == "ok", r
    d = run / "exps" / "net"
    probe = json.loads((d / "net_probe.json").read_text(encoding="utf-8"))
    for k in ("ip", "dns", "child_ip"):                  # the guard refuses, in the worker and in its children
        assert "superagent sandbox" in probe[k], (k, probe[k])
    assert probe["http"] != "connected", probe["http"]   # urllib: dead proxy or the guard
    assert probe["loopback"] == "x"                       # loopback still works (Windows needs it internally)
    assert "SA_LLM_API_KEY" not in probe["env_keys"] and "SOME_SERVICE_TOKEN" not in probe["env_keys"]
    assert probe["hf_offline"] == "1"
    assert os.path.normcase(probe["cwd"]) == os.path.normcase(str(d.resolve()))   # no vault, no test features
    if os.name == "nt":
        assert probe["exe"].endswith("sa_sandbox_python.exe") and r["sandbox"]["interpreter"] == "sandbox copy"
    assert r["sandbox"]["net_guard"] is True


def test_worker_env_drops_secrets():
    env = worker_env({"SA_LLM_API_KEY": "x", "OPENAI_API_KEY": "y", "HF_TOKEN": "z", "PATH": "p", "MY_SECRET": "s"})
    assert set(env) >= {"PATH", "HF_HUB_OFFLINE", "SA_SANDBOX", "PYTHONPATH"}
    assert not {"SA_LLM_API_KEY", "OPENAI_API_KEY", "HF_TOKEN", "MY_SECRET"} & set(env)


def test_timeout_leaves_no_stray_processes(run):
    import psutil
    run, plugin = run
    t = time.time()
    r = run_experiment(run, "tree", {"family": "_tree_hang", "plugin": plugin}, timeout_s=20)
    assert r["status"] == "failed:timeout", r
    assert time.time() - t < 90
    gpid = int((run / "exps" / "tree" / "grandchild.pid").read_text(encoding="utf-8"))
    assert _wait_gone(gpid, 10), f"orphaned grandchild {gpid} survived the timeout kill"
    leftovers = [p for p in psutil.process_iter(["cmdline"])
                 if p.info["cmdline"] and str(run / "exps" / "tree") in " ".join(p.info["cmdline"])]
    assert not leftovers


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_CHILD_SUBREAPER is Linux-only")
def test_worker_bootstrap_sets_child_subreaper():
    """S64 decision B: the worker becomes the child subreaper before plugin code runs (PR_GET_CHILD_SUBREAPER=37)."""
    import subprocess
    code = ("import ctypes, sys; from superagent.executor import _become_subreaper; ok = _become_subreaper(); "
            "v = ctypes.c_int(0); libc = ctypes.CDLL(None); libc.prctl(37, ctypes.byref(v), 0, 0, 0); "
            "print(ok, v.value)")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, cwd=repo)
    assert out.stdout.split() == ["True", "1"], out.stdout + out.stderr


def test_become_subreaper_is_a_noop_off_linux(monkeypatch):
    from superagent import executor
    monkeypatch.setattr(executor.sys, "platform", "win32")
    assert executor._become_subreaper() is False


@pytest.mark.skipif(not (sandbox_python() and firewall_rule_active(str(sandbox_python()))),
                    reason="firewall rule not installed (scripts/sandbox_firewall.ps1, admin)")
def test_firewall_alone_blocks_the_sandbox_interpreter(run, monkeypatch):
    """With the in-process guard switched off, the firewall rule still refuses the connection."""
    run, plugin = run
    monkeypatch.setenv("SA_NET_GUARD", "0")
    r = run_experiment(run, "fw", {"family": "_net", "plugin": plugin}, timeout_s=300)
    assert r["status"] == "ok" and r["sandbox"]["net_guard"] is False and r["sandbox"]["firewall"] is True
    probe = json.loads((run / "exps" / "fw" / "net_probe.json").read_text(encoding="utf-8"))
    assert probe["ip"] != "connected" and "superagent sandbox" not in probe["ip"], probe


def test_blas_threads_capped_even_when_inherited():
    """Audit 2026-11-23: setdefault let an inherited OPENBLAS_NUM_THREADS=64 bypass a 1 GB cap's 1 thread.
    A smaller inherited value is still kept (decision A)."""
    env = worker_env({"PATH": "p", "OPENBLAS_NUM_THREADS": "64", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "x"},
                     mem_bytes=2**30)
    assert env["OPENBLAS_NUM_THREADS"] == "1" and env["OMP_NUM_THREADS"] == "1" and env["MKL_NUM_THREADS"] == "1"
    big = worker_env({"PATH": "p", "OMP_NUM_THREADS": "1"}, mem_bytes=64 * 2**30)
    assert big["OMP_NUM_THREADS"] == "1"                       # smaller deliberate value kept
    assert int(big["OPENBLAS_NUM_THREADS"]) >= 1               # unset -> the cap
    assert "OPENBLAS_NUM_THREADS" not in worker_env({"PATH": "p"})   # no cap -> untouched


def test_default_mem_cap_adds_vram_on_windows_only(monkeypatch):
    """WDDM charges CUDA allocations to the process commit: the default cap adds VRAM there; explicit caps don't."""
    import psutil
    from superagent import sandbox
    monkeypatch.delenv("SA_MEM_CAP_GB", raising=False)
    monkeypatch.setattr(sandbox, "gpu_vram_bytes", lambda: 12 * 2**30)
    ram = int(psutil.virtual_memory().total * sandbox._executor_config().get("mem_cap_frac", 0.75))
    expected = ram + (12 * 2**30 if os.name == "nt" else 0)
    assert sandbox.mem_cap_bytes() == expected
    assert sandbox.mem_cap_bytes(1.0) == 2**30
    monkeypatch.setenv("SA_MEM_CAP_GB", "2")
    assert sandbox.mem_cap_bytes() == 2 * 2**30
