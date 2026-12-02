"""Executor limits (module 3.1): memory cap, network block and clean kill for every experiment.

Layers, each reported in the experiment's result.json under "sandbox":

- **Memory cap + whole-tree kill (Windows).** The worker is placed in a Job Object with a committed-memory limit
  on the whole job (`executor.mem_cap_frac` of physical RAM, config.yaml), kill-on-close (a dead parent takes the
  worker and all its descendants with it) and no error-report dialogs. An allocation past the cap fails inside the
  worker (MemoryError -> status `failed:memory`). On timeout the job is terminated, which kills every process ever
  started inside it, including orphaned grandchildren that `taskkill /T` cannot find. On Linux the worker runs in
  its own session and the process group is killed; no memory cap (RLIMIT_AS breaks CUDA).
- **Network block, in-process (all platforms).** `sandbox_site/sitecustomize.py` is put first on PYTHONPATH with
  SA_SANDBOX=1, so the worker and every Python process it starts refuse socket connections and name lookups to
  anything but loopback. `HF_HUB_OFFLINE=1` (and the transformers / datasets equivalents) is set; proxies point
  nowhere; API keys, tokens and secrets are removed from the worker's environment.
- **Network block, firewall (Windows, optional).** The worker runs on a copy of the interpreter,
  `<venv>/sandbox/sa_sandbox_python.exe` (made here, no admin needed; it finds the venv through `../pyvenv.cfg`, and
  its own `sys.executable` children run on it too). `scripts/sandbox_firewall.ps1` (run once as administrator)
  adds an outbound block rule for that program. The parent's interpreter is untouched, so LLM calls still work.
- **Working directory.** The worker runs in its experiment folder, which holds neither the vault nor test features.

The Job Object is assigned right after the worker starts; Python takes far longer to start than that, so the
worker cannot start a child before it is inside the job.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SITE_DIR = Path(__file__).resolve().parent / "sandbox_site"
SANDBOX_EXE_NAME = "sa_sandbox_python.exe"
FIREWALL_RULE = "superagent_sandbox_block"
DEFAULT_MEM_CAP_FRAC = 0.75

# environment variables never passed to a worker (the LLM key above all)
_SECRET = re.compile(r"(API_KEY|APIKEY|SECRET|TOKEN|PASSWORD|CREDENTIAL)", re.I)
_OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "WANDB_MODE": "disabled",
            "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
            "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9", "NO_PROXY": "", "no_proxy": ""}


# ----------------------------------------------------------------------------- settings

def _executor_config() -> dict:
    p = Path(os.environ.get("SA_CONFIG") or REPO / "config.yaml")
    if not p.exists():
        return {}
    import yaml
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("executor") or {}


@lru_cache(maxsize=1)
def gpu_vram_bytes() -> int:
    """Total VRAM of all NVIDIA GPUs (nvidia-smi; no CUDA context in the parent), 0 without one."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return 0
    try:
        out = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
        return sum(int(float(x)) for x in out.split() if x.strip()) * 2**20
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def mem_cap_bytes(mem_cap_gb: float | None = None) -> int | None:
    """The job memory cap: explicit GB, else env SA_MEM_CAP_GB, else config fraction of physical RAM.
    The default cap on Windows also gets the GPU's VRAM: under WDDM every CUDA allocation is charged to the
    process's committed memory (measured s75b on gpu2: a 7.5 GB CUDA tensor raised private commit by 7.5 GB), so a
    RAM-only cap would count model weights on the GPU as host RAM. VRAM use itself is bounded by menu's guard."""
    if mem_cap_gb is None and os.environ.get("SA_MEM_CAP_GB"):
        mem_cap_gb = float(os.environ["SA_MEM_CAP_GB"])
    if mem_cap_gb is not None:
        return int(mem_cap_gb * 2**30) if mem_cap_gb > 0 else None
    import psutil
    frac = float(_executor_config().get("mem_cap_frac", DEFAULT_MEM_CAP_FRAC))
    if frac <= 0:
        return None
    return int(psutil.virtual_memory().total * frac) + (gpu_vram_bytes() if os.name == "nt" else 0)


# ----------------------------------------------------------------------------- sandbox interpreter

def sandbox_python() -> Path | None:
    """Windows venv only: a private copy of the interpreter for workers (the firewall rule's program).
    Made or refreshed on demand; None where it does not apply (Linux, no venv) or cannot be made."""
    if os.name != "nt" or sys.prefix == sys.base_prefix:
        return None
    base = Path(sys._base_executable if hasattr(sys, "_base_executable") else sys.executable).parent
    if not (base / "python.exe").exists():
        return None
    dest = Path(sys.prefix) / "sandbox"
    exe = dest / SANDBOX_EXE_NAME
    files = [base / "python.exe", *sorted(base.glob("python3*.dll")), *sorted(base.glob("vcruntime*.dll"))]
    try:
        dest.mkdir(exist_ok=True)
        for src in files:
            tgt = exe if src.name == "python.exe" else dest / src.name
            if not tgt.exists() or tgt.stat().st_size != src.stat().st_size:
                tmp = tgt.with_name(tgt.name + ".tmp")
                shutil.copy2(src, tmp)
                os.replace(tmp, tgt)
    except OSError:
        return exe if exe.exists() else None
    return exe


@lru_cache(maxsize=4)
def firewall_rule_active(program: str) -> bool:
    """True when an enabled outbound block rule named FIREWALL_RULE covers `program` (readable without admin)."""
    if os.name != "nt":
        return False
    try:
        out = subprocess.run(["netsh", "advfirewall", "firewall", "show", "rule", f"name={FIREWALL_RULE}", "verbose"],
                             capture_output=True, text=True, timeout=30, errors="replace").stdout
    except (OSError, subprocess.SubprocessError):
        return False
    prog = os.path.normcase(str(program))
    blocks = re.split(r"\n\s*\n", out)
    for b in blocks:
        fields = {k.strip().lower(): v.strip() for k, _, v in (ln.partition(":") for ln in b.splitlines()) if v}
        if (fields.get("enabled", "").lower() == "yes" and fields.get("direction", "").lower() == "out"
                and fields.get("action", "").lower() == "block"
                and os.path.normcase(fields.get("program", "")) == prog):
            return True
    return False


def worker_env(base: dict | None = None, guard: bool = True, mem_bytes: int | None = None) -> dict:
    """The worker's environment: no secrets, offline hubs, dead proxies, the in-process network guard.
    Under a small memory cap the BLAS thread pools are limited too: OpenBLAS reserves a buffer per thread at
    import, and on a many-core box that alone exhausts a ~1 GB job limit, killing the worker with "OpenBLAS error:
    Memory allocation still failed" (a hard exit, never a classifiable MemoryError -> failed:error, not failed:memory)."""
    env = {k: v for k, v in (os.environ if base is None else base).items() if not _SECRET.search(k)}
    env.update(_OFFLINE)
    if mem_bytes:
        n = str(max(1, min(os.cpu_count() or 1, int(mem_bytes / 2**30))))   # ~1 thread per GB of cap
        # an inherited value is kept only when it is a smaller positive count (decision A keeps deliberate
        # settings); a larger or unparsable one would bypass the cap (audit 2026-11-23), so it is lowered
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            try:
                keep = 0 < int(env.get(k, "")) <= int(n)
            except ValueError:
                keep = False
            if not keep:
                env[k] = n
    # the worker imports the same code tree as its parent (REPO), not whatever copy an editable install of the
    # venv points at (a git worktree or a second clone sharing one venv would otherwise run the other tree)
    rest = [p for p in [env.get("PYTHONPATH")] if p]
    if guard:
        env["SA_SANDBOX"] = "1"
        env["PYTHONPATH"] = os.pathsep.join([str(SITE_DIR), str(REPO)] + rest)
    else:
        env.pop("SA_SANDBOX", None)
        env["PYTHONPATH"] = os.pathsep.join([str(REPO)] + rest)
    return env


# ----------------------------------------------------------------------------- Windows Job Object

class _Job:
    """Minimal Job Object wrapper (ctypes, no pywin32)."""

    def __init__(self, mem_bytes: int | None):
        import ctypes
        from ctypes import wintypes as W

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", W.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", W.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", W.DWORD), ("SchedulingClass", W.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes",
                                                         "WriteBytes", "OtherBytes")]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        class ACCOUNTING(ctypes.Structure):
            _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                        ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                        ("TotalPageFaultCount", W.DWORD), ("TotalProcesses", W.DWORD),
                        ("ActiveProcesses", W.DWORD), ("TotalTerminatedProcesses", W.DWORD)]

        self._ct, self._EXT, self._ACC = ctypes, EXTENDED, ACCOUNTING
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.argtypes, k.CreateJobObjectW.restype = [W.LPVOID, W.LPCWSTR], W.HANDLE
        k.SetInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, W.LPVOID, W.DWORD]
        k.QueryInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, W.LPVOID, W.DWORD, W.LPVOID]
        k.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
        k.TerminateJobObject.argtypes = [W.HANDLE, W.UINT]
        k.CloseHandle.argtypes = [W.HANDLE]
        for f in ("SetInformationJobObject", "QueryInformationJobObject", "AssignProcessToJobObject",
                  "TerminateJobObject", "CloseHandle"):
            getattr(k, f).restype = W.BOOL
        self._k = k
        self.handle = k.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = EXTENDED()
        flags = 0x2000 | 0x400  # KILL_ON_JOB_CLOSE | DIE_ON_UNHANDLED_EXCEPTION (no error-report dialog)
        if mem_bytes:
            flags |= 0x200  # JOB_MEMORY
            info.JobMemoryLimit = int(mem_bytes)
        info.Basic.LimitFlags = flags
        if not k.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            err = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(err)

    def assign(self, proc: subprocess.Popen) -> None:
        if not self._k.AssignProcessToJobObject(self.handle, int(proc._handle)):
            raise self._ct.WinError(self._ct.get_last_error())

    def _query(self, cls, kind: int):
        info = cls()
        ok = self._k.QueryInformationJobObject(self.handle, kind, self._ct.byref(info), self._ct.sizeof(info), None)
        return info if ok else None

    def peak_bytes(self) -> int | None:
        info = self._query(self._EXT, 9)
        return None if info is None else int(info.PeakJobMemoryUsed)

    def active_processes(self) -> int | None:
        info = self._query(self._ACC, 1)
        return None if info is None else int(info.ActiveProcesses)

    def terminate(self) -> None:
        if self.handle:
            self._k.TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        """Closing the last handle kills anything still inside the job (KILL_ON_JOB_CLOSE)."""
        if self.handle:
            self._k.CloseHandle(self.handle)
            self.handle = None


# ----------------------------------------------------------------------------- the sandboxed process

def _descendants(pid: int) -> list:
    """All live descendants of `pid` (psutil), [] if it is gone."""
    import psutil
    try:
        return psutil.Process(pid).children(recursive=True)
    except psutil.Error:
        return []


class Sandbox:
    """Start one worker command under every available limit; `wait`, `kill_tree`, `close`, `report`."""

    def __init__(self, mem_cap_gb: float | None = None, guard: bool | None = None):
        self.mem_bytes = mem_cap_bytes(mem_cap_gb)
        # SA_NET_GUARD=0 switches the in-process guard off (only to test the firewall layer on its own)
        self.guard = (os.environ.get("SA_NET_GUARD", "1") != "0") if guard is None else guard
        self.python = sandbox_python()
        self.job: _Job | None = None
        self.proc: subprocess.Popen | None = None
        self.peak: int | None = None
        self.problems: list[str] = []

    def popen(self, args: list[str], cwd: Path, stdout, env: dict | None = None) -> subprocess.Popen:
        """`args` without the interpreter (e.g. ["-m", "superagent.executor", dir])."""
        exe = str(self.python) if self.python else sys.executable
        kw: dict = {}
        if os.name == "nt":
            try:
                self.job = _Job(self.mem_bytes)
            except OSError as e:
                self.problems.append(f"job object unavailable: {e}")
                self.job = None
        else:
            kw["start_new_session"] = True
        self.proc = subprocess.Popen([exe, *args], stdout=stdout, stderr=subprocess.STDOUT, cwd=str(cwd),
                                     env=worker_env(env, guard=self.guard, mem_bytes=self.mem_bytes), **kw)
        if self.job is not None:
            try:
                self.job.assign(self.proc)
            except OSError as e:
                self.problems.append(f"job assign failed: {e}")
                self.job.close()
                self.job = None
        return self.proc

    def kill_tree(self) -> None:
        proc = self.proc
        if proc is None:
            return
        if self.job is not None:
            self.job.terminate()
        elif os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            import signal
            # killpg alone misses a descendant that left the group (setsid / start_new_session): snapshot the
            # tree while the parent is alive (afterwards the orphans are re-parented and unfindable), kill it all
            descendants = _descendants(proc.pid)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            for p in descendants:
                try:
                    p.kill()
                except Exception:
                    pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    def close(self) -> None:
        """After the worker exits: kill anything it left behind (job close / process group) and release."""
        if self.job is not None:
            self.peak = self.job.peak_bytes()
            self.job.terminate()
            self.job.close()
        elif os.name != "nt" and self.proc is not None:
            import signal
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass

    def report(self) -> dict:
        peak = self.peak
        return {
            "interpreter": "sandbox copy" if self.python else "shared",
            "job_object": self.job is not None,
            "mem_cap_gb": round(self.mem_bytes / 2**30, 2) if self.mem_bytes and self.job is not None else None,
            "peak_mem_gb": None if peak is None else round(peak / 2**30, 3),
            "net_guard": self.guard,
            "firewall": bool(self.python) and firewall_rule_active(str(self.python)),
            "problems": self.problems,
        }
