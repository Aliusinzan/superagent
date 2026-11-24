"""Cost ledger and budget governor (module 2.2).

One persistent ledger per task: `<task_ledger_dir>/llm_calls.jsonl`, shared by every attempt,
restart and repetition of that task. Each attempt also writes `<run_dir>/experiments.jsonl`.

Money is course-accounted: tokens as reported by the API times the official list price as of
2026-10-21 (`prices.yaml`, CNY per million tokens, uncached input price, DeepSeek standard (peak) price, not off-peak).
Calls actually go through a serving platform whose model ids map to those official models
(`prices.yaml` `platform:`); the platform's own price, when known, is logged per call as
`platform_cost_cny`, but the caps and the governor use the official price only.
All sums use `Decimal` and every cost is quantised to nine decimals, stored as a string.

Reserve before you call. `reserve()` prices the worst case (estimated prompt tokens plus
`max_tokens`) and raises `BudgetExceeded` if spent + open reservations + this one would cross
the task cap or the attempt cap. The reservation is written to the ledger as a `pending` line
before the request goes out; `settle()` writes the final line. A `pending` line with no
settlement (the process died mid-request) keeps counting at its reserved cost, so a crash can
never make the ledger under-report.

Governor: once spent reaches 75% of a cap, the `pro` role is served by the `flash` model;
at 90% planner calls stop. The fraction is the larger of task and attempt fractions.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import yaml

from .state import append_jsonl, read_jsonl

Q9 = Decimal("0.000000001")
MILLION = Decimal(1_000_000)
ZERO = Decimal(0)


class BudgetExceeded(RuntimeError):
    """A call would cross a cost cap. Raised before any request is sent."""


class PlannerStopped(BudgetExceeded):
    """Planner calls are stopped (spend at or above `stop_planner_at` of a cap)."""


class UnpricedModel(KeyError):
    """The model has no entry in the price file; it cannot be ledgered, so it is not called."""


def q9(x: Decimal) -> Decimal:
    return x.quantize(Q9, rounding=ROUND_HALF_UP)


def fmt(x: Decimal) -> str:
    """Fixed nine-decimal string (never scientific notation) for the ledger files."""
    return f"{q9(x):.9f}"


def dec(x: Any) -> Decimal:
    """Exact decimal from a YAML/JSON number or string (floats via their shortest repr)."""
    if isinstance(x, Decimal):
        return x
    return Decimal(str(x))


@dataclass(frozen=True)
class Tier:
    """One input-length tier: applies while prompt tokens <= `max_input_tokens` (None = no bound)."""
    max_input_tokens: int | None
    input_per_m: Decimal
    output_per_m: Decimal


@dataclass(frozen=True)
class Price:
    """Official price of one model (the course accounting basis; caps use it).

    `tiers` (ascending) replace the flat rates for vendors that price by prompt length; the
    tier is chosen by the call's prompt tokens (for a reservation: the upper-bound estimate).
    `official_id` names the official model this price belongs to (differs from the key when a
    platform serves it under another name). `platform` is that platform's own price, if known:
    logged next to the official cost, never used for the caps."""
    input_per_m: Decimal
    output_per_m: Decimal
    tiers: tuple[Tier, ...] = ()
    official_id: str | None = None
    platform: "Price | None" = None

    def rates(self, prompt_tokens: int) -> tuple[Decimal, Decimal]:
        for t in self.tiers:
            if t.max_input_tokens is None or prompt_tokens <= t.max_input_tokens:
                return t.input_per_m, t.output_per_m
        if self.tiers:  # above the last bounded tier: the last tier's rates
            return self.tiers[-1].input_per_m, self.tiers[-1].output_per_m
        return self.input_per_m, self.output_per_m

    def cost(self, prompt_tokens: int, completion_tokens: int) -> Decimal:
        i, o = self.rates(int(prompt_tokens))
        return q9((Decimal(int(prompt_tokens)) * i + Decimal(int(completion_tokens)) * o) / MILLION)


def _price_entry(p: dict, name: str) -> Price:
    tiers = tuple(Tier(None if t.get("max_input_tokens") is None else int(t["max_input_tokens"]),
                       dec(t["input_per_m"]), dec(t["output_per_m"]))
                  for t in (p.get("tiers") or []))
    bounds = [t.max_input_tokens for t in tiers]
    if any(b is None for b in bounds[:-1]) or bounds[:-1] != sorted(bounds[:-1]):
        raise ValueError(f"{name}: tiers must ascend, only the last may be unbounded")
    if tiers:
        return Price(tiers[0].input_per_m, tiers[0].output_per_m, tiers)
    return Price(dec(p["input_per_m"]), dec(p["output_per_m"]))


def load_prices(path: Path) -> dict[str, Price]:
    """Model id (as sent to the API) -> official price.

    `official:` holds each official model (vendor list price as of `as_of`; release date must be
    on or before it). `platform:` maps a model id the serving platform expects to the official
    model it serves (`official:`), with that platform's own price where known. Every official id
    is callable by its own name too. `models:` (flat, older format) is still read."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    as_of = raw.get("as_of")
    out: dict[str, Price] = {}
    for name, p in (raw.get("models") or {}).items():
        out[str(name)] = Price(dec(p["input_per_m"]), dec(p["output_per_m"]))
    for name, p in (raw.get("official") or {}).items():
        rel = p.get("release_date")
        if as_of is not None and rel is not None and str(rel) > str(as_of):
            raise ValueError(f"{name}: released {rel}, after the price date {as_of}")
        base = _price_entry(p, str(name))
        out[str(name)] = Price(base.input_per_m, base.output_per_m, base.tiers, str(name))
    for name, p in (raw.get("platform") or {}).items():
        off = str(p.get("official") or "")
        if off not in out:
            raise ValueError(f"platform model {name}: official model {off!r} has no price")
        plat = None
        if p.get("input_per_m") is not None or p.get("tiers"):
            plat = _price_entry(p, f"platform {name}")
        o = out[off]
        out[str(name)] = Price(o.input_per_m, o.output_per_m, o.tiers, o.official_id or off, plat)
    return out


def estimate_prompt_tokens(messages: list[dict]) -> int:
    """Upper-bound token estimate without a tokenizer: one token per character
    (Qwen/DeepSeek tokenizers average well under that for English and about 0.6-1 for CJK)
    plus a per-message overhead for role and template tokens."""
    n = 0
    for m in messages:
        c = m.get("content", "")
        n += len(c if isinstance(c, str) else str(c)) + 8
    return n + 8


CAP_TASK_ENV = "SA_CNY_CAP_TASK"        # optional per-run lower caps (official CNY); see Caps.from_config
CAP_ATTEMPT_ENV = "SA_CNY_CAP_ATTEMPT"


@dataclass
class Caps:
    task: Decimal = Decimal("18")
    attempt: Decimal = Decimal("16")
    switch_to_flash_at: Decimal = Decimal("0.75")
    stop_planner_at: Decimal = Decimal("0.90")

    @classmethod
    def from_config(cls, cfg: dict) -> "Caps":
        b = cfg.get("budget", {})
        task, attempt = dec(b.get("cny_cap_task", 18)), dec(b.get("cny_cap_attempt", 16))
        # dev/gate runs: env SA_CNY_CAP_TASK / SA_CNY_CAP_ATTEMPT may LOWER the caps for one run (never raise them)
        for env, cur in ((CAP_TASK_ENV, "task"), (CAP_ATTEMPT_ENV, "attempt")):
            v = os.environ.get(env, "").strip()
            if v:
                lowered = dec(v)
                if lowered <= 0:
                    raise ValueError(f"{env} must be positive, got {v!r}")
                if cur == "task":
                    task = min(task, lowered)
                else:
                    attempt = min(attempt, lowered)
        attempt = min(attempt, task)  # a lowered task cap also bounds the attempt
        caps = cls(task, attempt, dec(b.get("switch_to_flash_at", 0.75)), dec(b.get("stop_planner_at", 0.90)))
        if dec(b.get("cny_cap_attempt", 16)) > dec(b.get("cny_cap_task", 18)):
            raise ValueError("attempt cap may not exceed the task cap")
        return caps


@contextlib.contextmanager
def file_lock(path: Path, poll_s: float = 0.05, timeout_s: float = 120.0):
    """Exclusive cross-process lock on `path` (a sidecar file, created if missing). threading.Lock alone only
    guards threads of one process; two runs sharing a task ledger could both pass a cap check (audit 2026-11-23)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")
    t0 = time.time()
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.time() - t0 > timeout_s:
                    raise TimeoutError(f"could not lock {path} in {timeout_s:.0f} s")
                time.sleep(poll_s)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        f.close()


TASK_ID_ENV = "SA_TASK_ID"
_ID_CHUNK = 1 << 20


def task_identity(task_dir: Path) -> str:
    """Stable ledger id of a task: env SA_TASK_ID if set, else a hash of the task's contents (each file's path
    relative to the task folder, its size, and the first and last MiB). Renaming or moving the folder keeps the
    ledger; two different datasets in folders of the same name get separate ledgers (audit 2026-11-23)."""
    forced = os.environ.get(TASK_ID_ENV, "").strip()
    if forced:
        return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in forced)[:80]
    task_dir = Path(task_dir)
    h = hashlib.sha256()
    for f in sorted(p for p in task_dir.rglob("*") if p.is_file()):
        rel = f.relative_to(task_dir).as_posix()
        if rel.startswith(("_", ".")):  # work dirs / hidden files written next to the data
            continue
        size = f.stat().st_size
        h.update(f"{rel}|{size}|".encode("utf-8"))
        with open(f, "rb") as fh:
            h.update(fh.read(_ID_CHUNK))
            if size > 2 * _ID_CHUNK:
                fh.seek(-_ID_CHUNK, os.SEEK_END)
                h.update(fh.read(_ID_CHUNK))
    return "t-" + h.hexdigest()[:16]


@dataclass
class Reservation:
    call_id: str
    model: str
    reserved: Decimal


class Ledger:
    """Task ledger plus governor for one attempt. Thread-safe, and process-safe through `llm_calls.lock`."""

    def __init__(self, task_ledger_dir: Path, attempt: str, prices: dict[str, Price],
                 caps: Caps | None = None, run_dir: Path | None = None):
        self.path = Path(task_ledger_dir) / "llm_calls.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_name("llm_calls.lock")
        self.attempt = str(attempt)
        self.prices = prices
        self.caps = caps or Caps()
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self._lock = threading.Lock()
        self._open: dict[str, Reservation] = {}
        with file_lock(self.lock_path):
            self._task, self._att = self._sum_file()

    @contextlib.contextmanager
    def _locked(self):
        """Thread lock + cross-process file lock, with the totals re-read from the file: another process's
        reservations and settlements count before any cap check. _task/_att exclude this process's open
        reservations (they are added as `held`), so those pending lines are subtracted from the file sum."""
        with self._lock, file_lock(self.lock_path):
            t, a = self._sum_file()
            own = sum((r.reserved for r in self._open.values()), ZERO)
            self._task = t - own
            self._att = a - own
            yield

    # ---- totals -------------------------------------------------------------------------
    def _sum_file(self) -> tuple[Decimal, Decimal]:
        """Settled costs plus orphaned pending reservations (crash mid-request) at reserve."""
        rows = read_jsonl(self.path)
        settled = {r["call_id"] for r in rows if r.get("status") != "pending"}
        task = att = ZERO
        for r in rows:
            st = r.get("status")
            if st == "pending":
                if r["call_id"] in settled:
                    continue
                c = dec(r["reserved_cny"])
            else:
                c = dec(r.get("cost_cny", "0"))
            task += c
            if r.get("attempt") == self.attempt:
                att += c
        return task, att

    def spent(self) -> tuple[Decimal, Decimal]:
        """(task, attempt) spend including open reservations of this process and, re-read from the file,
        every other process's settled calls and open reservations."""
        with self._locked():
            held = sum((r.reserved for r in self._open.values()), ZERO)
            return self._task + held, self._att + held

    def fraction(self) -> Decimal:
        t, a = self.spent()
        return max(t / self.caps.task, a / self.caps.attempt)

    # ---- governor -----------------------------------------------------------------------
    def model_for(self, role: str, models: dict[str, str]) -> str:
        """Model id that serves `role` now: pro falls back to flash at the switch point."""
        if role == "pro" and self.fraction() >= self.caps.switch_to_flash_at:
            return models["flash"]
        return models[role]

    def planner_allowed(self) -> bool:
        return self.fraction() < self.caps.stop_planner_at

    def price(self, model: str) -> Price:
        if model not in self.prices:
            raise UnpricedModel(f"no price for model {model!r} in the price file")
        return self.prices[model]

    # ---- reserve / settle ---------------------------------------------------------------
    def reserve(self, model: str, prompt_tokens_est: int, max_tokens: int, *, role: str,
                purpose: str, cache_key: str | None = None) -> Reservation:
        """Worst-case cost against both caps; logs a `pending` line. Raises before any send."""
        price = self.price(model)
        worst = price.cost(prompt_tokens_est, max_tokens)
        with self._locked():
            held = sum((r.reserved for r in self._open.values()), ZERO)
            task_after = self._task + held + worst
            att_after = self._att + held + worst
            if task_after > self.caps.task:
                raise BudgetExceeded(f"task cap: {task_after} > {self.caps.task} CNY "
                                     f"(reserve {worst} for {model})")
            if att_after > self.caps.attempt:
                raise BudgetExceeded(f"attempt cap: {att_after} > {self.caps.attempt} CNY "
                                     f"(reserve {worst} for {model})")
            r = Reservation(uuid.uuid4().hex, model, worst)
            self._open[r.call_id] = r
            append_jsonl(self.path, {
                "call_id": r.call_id, "ts": time.time(), "attempt": self.attempt,
                "status": "pending", "role": role, "model": model, "purpose": purpose,
                "prompt_tokens_est": int(prompt_tokens_est), "max_tokens": int(max_tokens),
                "reserved_cny": fmt(worst), "cache_key": cache_key,
            })
        return r

    def settle(self, r: Reservation, *, ok: bool, prompt_tokens: int | None,
               completion_tokens: int | None, role: str, purpose: str,
               cache_key: str | None = None, error: str | None = None,
               request_id: str | None = None, latency_s: float | None = None) -> Decimal:
        """Write the final line for a reservation. Missing usage on a successful call is
        charged at the reserved worst case (flagged); a failed call with no usage costs 0."""
        price = self.price(r.model)
        usage_missing = prompt_tokens is None or completion_tokens is None
        if usage_missing:
            cost = r.reserved if ok else ZERO
        else:
            cost = price.cost(prompt_tokens, completion_tokens)
        rate_in, rate_out = price.rates(int(prompt_tokens or 0))
        extra: dict[str, Any] = {}
        if price.official_id and price.official_id != r.model:
            extra["official_model"] = price.official_id
        if price.platform is not None and not usage_missing:
            extra["platform_cost_cny"] = fmt(price.platform.cost(prompt_tokens, completion_tokens))
        with self._locked():
            self._open.pop(r.call_id, None)
            self._task += cost
            self._att += cost
            append_jsonl(self.path, {
                "call_id": r.call_id, "ts": time.time(), "attempt": self.attempt,
                "status": "ok" if ok else "failed", "role": role, "model": r.model,
                "purpose": purpose, "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens, "usage_missing": usage_missing,
                "price_in_per_m": str(rate_in), "price_out_per_m": str(rate_out),
                "cost_cny": fmt(cost), "cum_task_cny": fmt(self._task),
                "cum_attempt_cny": fmt(self._att), "cache_key": cache_key,
                "request_id": request_id, "latency_s": latency_s, "error": error, **extra,
            })
        return cost

    def log_replay(self, *, role: str, model: str, purpose: str, cache_key: str,
                   replay_of: str | None, code_version: str | None = None,
                   replay_of_attempt: str | None = None) -> None:
        """A cached response was served: no request, no cost, but the call is on record, with its provenance
        (the original call and attempt, and the code version that asked it)."""
        with self._locked():
            append_jsonl(self.path, {
                "call_id": uuid.uuid4().hex, "ts": time.time(), "attempt": self.attempt,
                "status": "replay", "role": role, "model": model, "purpose": purpose,
                "cost_cny": "0.000000000", "cache_key": cache_key, "replay_of": replay_of,
                "replay_of_attempt": replay_of_attempt, "code_version": code_version,
                "cum_task_cny": fmt(self._task), "cum_attempt_cny": fmt(self._att),
            })

    def log_local(self, model: str, tokens: int, *, purpose: str) -> Decimal:
        """Local model use (e.g. Qwen3-Embedding) logged at the API input price of that model.
        Not capped beforehand: the tokens are already spent locally; the cost still counts."""
        price = self.price(model)
        cost = price.cost(tokens, 0)
        with self._locked():
            self._task += cost
            self._att += cost
            append_jsonl(self.path, {
                "call_id": uuid.uuid4().hex, "ts": time.time(), "attempt": self.attempt,
                "status": "local", "role": "local", "model": model, "purpose": purpose,
                "prompt_tokens": int(tokens), "completion_tokens": 0,
                "price_in_per_m": str(price.input_per_m), "price_out_per_m": str(price.output_per_m),
                "cost_cny": fmt(cost), "cum_task_cny": fmt(self._task),
                "cum_attempt_cny": fmt(self._att),
            })
        return cost

    # ---- standing holds (4.5: test-row annotation reserved before the search goes on) --------
    def hold(self, amount: Decimal, *, purpose: str) -> str:
        """Reserve `amount` CNY against both caps until `release`, across processes: the hold is a `pending`
        line with no request behind it (role "hold"), so every later Ledger counts it (`_sum_file`) and the
        governor sees less budget. Raises BudgetExceeded if it does not fit. Returns its call id."""
        amount = q9(dec(amount))
        with self._locked():
            held = sum((r.reserved for r in self._open.values()), ZERO)
            if self._task + held + amount > self.caps.task:
                raise BudgetExceeded(f"task cap: hold {amount} does not fit under {self.caps.task} CNY")
            if self._att + held + amount > self.caps.attempt:
                raise BudgetExceeded(f"attempt cap: hold {amount} does not fit under {self.caps.attempt} CNY")
            r = Reservation(uuid.uuid4().hex, "hold", amount)
            self._open[r.call_id] = r
            append_jsonl(self.path, {"call_id": r.call_id, "ts": time.time(), "attempt": self.attempt,
                                     "status": "pending", "role": "hold", "model": "hold", "purpose": purpose,
                                     "reserved_cny": fmt(amount)})
        return r.call_id

    def release(self, call_id: str) -> bool:
        """End a hold (this process's or one an earlier process wrote): a `released` line at cost 0. False when
        there is no open hold with that id."""
        with self._locked():
            rows = read_jsonl(self.path)
            line = next((r for r in rows if r.get("call_id") == call_id and r.get("status") == "pending"
                         and r.get("role") == "hold"), None)
            if line is None or any(r.get("call_id") == call_id and r.get("status") != "pending" for r in rows):
                self._open.pop(call_id, None)
                return False
            if self._open.pop(call_id, None) is None:  # counted in _task by _sum_file when this Ledger was built
                amt = dec(line["reserved_cny"])
                self._task -= amt
                if line.get("attempt") == self.attempt:
                    self._att -= amt
            append_jsonl(self.path, {"call_id": call_id, "ts": time.time(), "attempt": line.get("attempt"),
                                     "status": "released", "role": "hold", "model": "hold",
                                     "purpose": line.get("purpose"), "cost_cny": fmt(ZERO),
                                     "cum_task_cny": fmt(self._task), "cum_attempt_cny": fmt(self._att)})
        return True

    # ---- experiments --------------------------------------------------------------------
    def experiment(self, record: dict) -> None:
        """Append one experiment record to `<run_dir>/experiments.jsonl`."""
        if self.run_dir is None:
            raise ValueError("Ledger was built without a run_dir")
        append_jsonl(self.run_dir / "experiments.jsonl",
                     {"ts": time.time(), "attempt": self.attempt, **record})


def platform_totals(path: Path) -> dict:
    """What the serving platform bills, from `platform_cost_cny` (the user's real cost; caps use official).

    Returns {"total": Decimal, "per_attempt": {attempt: Decimal}, "unpriced_calls": n}: settled calls with
    usage but no platform price, and reservations never settled (a crash mid-call), are counted as unpriced
    rather than guessed."""
    rows = read_jsonl(Path(path))
    settled = {r["call_id"] for r in rows if r.get("status") != "pending"}
    per: dict[str, Decimal] = {}
    unpriced = 0
    for r in rows:
        if r.get("status") == "pending":
            unpriced += r["call_id"] not in settled
            continue
        a = str(r.get("attempt"))
        per.setdefault(a, ZERO)
        if r.get("platform_cost_cny") is not None:
            per[a] += dec(r["platform_cost_cny"])
        elif dec(r.get("cost_cny", "0")) > ZERO:
            unpriced += 1
    return {"total": sum(per.values(), ZERO), "per_attempt": per, "unpriced_calls": unpriced}


def ledger_total(path: Path) -> Decimal:
    """Task total of a ledger file (used by `verify` and the report)."""
    rows = read_jsonl(Path(path))
    settled = {r["call_id"] for r in rows if r.get("status") != "pending"}
    tot = ZERO
    for r in rows:
        if r.get("status") == "pending":
            if r["call_id"] not in settled:
                tot += dec(r["reserved_cny"])
        else:
            tot += dec(r.get("cost_cny", "0"))
    return tot
