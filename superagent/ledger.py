"""Cost ledger and budget governor (module 2.2).

One persistent ledger per task: `<task_ledger_dir>/llm_calls.jsonl`, shared by every attempt,
restart and repetition of that task. Each attempt also writes `<run_dir>/experiments.jsonl`.

Money is course-accounted: tokens as reported by the API times the official list price as of
2026-10-21 (`prices.yaml`, CNY per million tokens, uncached input price, DeepSeek off-peak).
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
class Price:
    input_per_m: Decimal
    output_per_m: Decimal

    def cost(self, prompt_tokens: int, completion_tokens: int) -> Decimal:
        return q9((Decimal(int(prompt_tokens)) * self.input_per_m
                   + Decimal(int(completion_tokens)) * self.output_per_m) / MILLION)


def load_prices(path: Path) -> dict[str, Price]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out: dict[str, Price] = {}
    for name, p in (raw.get("models") or {}).items():
        out[str(name)] = Price(dec(p["input_per_m"]), dec(p["output_per_m"]))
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


@dataclass
class Caps:
    task: Decimal = Decimal("17")
    attempt: Decimal = Decimal("12")
    switch_to_flash_at: Decimal = Decimal("0.75")
    stop_planner_at: Decimal = Decimal("0.90")

    @classmethod
    def from_config(cls, cfg: dict) -> "Caps":
        b = cfg.get("budget", {})
        caps = cls(dec(b.get("cny_cap_task", 17)), dec(b.get("cny_cap_attempt", 12)),
                   dec(b.get("switch_to_flash_at", 0.75)), dec(b.get("stop_planner_at", 0.90)))
        if caps.attempt > caps.task:
            raise ValueError("attempt cap may not exceed the task cap")
        return caps


@dataclass
class Reservation:
    call_id: str
    model: str
    reserved: Decimal


class Ledger:
    """Task ledger plus governor for one attempt. Thread-safe within a process."""

    def __init__(self, task_ledger_dir: Path, attempt: str, prices: dict[str, Price],
                 caps: Caps | None = None, run_dir: Path | None = None):
        self.path = Path(task_ledger_dir) / "llm_calls.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.attempt = str(attempt)
        self.prices = prices
        self.caps = caps or Caps()
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self._lock = threading.Lock()
        self._open: dict[str, Reservation] = {}
        self._task, self._att = self._sum_file()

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
        """(task, attempt) spend including open reservations of this process."""
        with self._lock:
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
        with self._lock:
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
        with self._lock:
            self._open.pop(r.call_id, None)
            self._task += cost
            self._att += cost
            append_jsonl(self.path, {
                "call_id": r.call_id, "ts": time.time(), "attempt": self.attempt,
                "status": "ok" if ok else "failed", "role": role, "model": r.model,
                "purpose": purpose, "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens, "usage_missing": usage_missing,
                "price_in_per_m": str(price.input_per_m), "price_out_per_m": str(price.output_per_m),
                "cost_cny": fmt(cost), "cum_task_cny": fmt(self._task),
                "cum_attempt_cny": fmt(self._att), "cache_key": cache_key,
                "request_id": request_id, "latency_s": latency_s, "error": error,
            })
        return cost

    def log_replay(self, *, role: str, model: str, purpose: str, cache_key: str,
                   replay_of: str | None) -> None:
        """A cached response was served: no request, no cost, but the call is on record."""
        with self._lock:
            append_jsonl(self.path, {
                "call_id": uuid.uuid4().hex, "ts": time.time(), "attempt": self.attempt,
                "status": "replay", "role": role, "model": model, "purpose": purpose,
                "cost_cny": "0.000000000", "cache_key": cache_key, "replay_of": replay_of,
                "cum_task_cny": fmt(self._task), "cum_attempt_cny": fmt(self._att),
            })

    def log_local(self, model: str, tokens: int, *, purpose: str) -> Decimal:
        """Local model use (e.g. Qwen3-Embedding) logged at the API input price of that model.
        Not capped beforehand: the tokens are already spent locally; the cost still counts."""
        price = self.price(model)
        cost = price.cost(tokens, 0)
        with self._lock:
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

    # ---- experiments --------------------------------------------------------------------
    def experiment(self, record: dict) -> None:
        """Append one experiment record to `<run_dir>/experiments.jsonl`."""
        if self.run_dir is None:
            raise ValueError("Ledger was built without a run_dir")
        append_jsonl(self.run_dir / "experiments.jsonl",
                     {"ts": time.time(), "attempt": self.attempt, **record})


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
