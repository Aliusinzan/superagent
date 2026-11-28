"""The only LLM API client in the repo (module 2.1).

Nothing else may import `openai` or send HTTP requests to a model API (a test greps for it).

- OpenAI-compatible chat completions; base URL and key come from the environment
  (`SA_LLM_BASE_URL`, `SA_LLM_API_KEY`, names set in `config.yaml` `llm`). The HTTP client is
  built lazily, so a full replay needs neither a key nor a network.
- Roles, not model names: callers ask for `pro` or `flash`; the ledger's governor maps `pro`
  to the flash model past 75% of a cap. Planner-purpose calls stop at 90%.
- Response cache keyed by sha256(role, model, messages), one JSON file per key with
  provenance (attempt, call id, time, usage). A hit sends nothing and is logged as a replay.
  On a lookup the governor's current model is tried first, then the role's other model, so a
  re-run of a finished run replays even if the ledger has since crossed the switch point.
- Retries with exponential back-off on connection errors, timeouts, 429 and 5xx; every failed
  attempt is a ledger line. Each attempt reserves its worst case first (`BudgetExceeded`
  is raised before the request is sent).
- Platform extras: `config.yaml` `llm.extra_body` is sent with every request (the HKUST(GZ)
  platform takes `chat_template_kwargs: {enable_thinking: false}` to switch reasoning off on
  thinking models); any `<think>...</think>` left in a reply is stripped before caching.
- JSON-only output: with a Pydantic `schema`, the reply is parsed and validated; on failure one
  cheap retry on the flash model carries the validation error; if that fails too the result
  is `skipped=True` (the caller moves on).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from .hygiene import scrub_messages
from .ledger import Ledger, PlannerStopped, estimate_prompt_tokens
from .state import atomic_write_json

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", flags=re.S)


def strip_think(text: str) -> str:
    """Remove reasoning blocks a thinking model left in its reply (an unclosed one runs to the end)."""
    return _THINK_RE.sub("", text).strip() if "<think>" in text else text
BASE_URL_ENV = "SA_LLM_BASE_URL"   # default names; config.yaml `llm` may rename them
API_KEY_ENV = "SA_LLM_API_KEY"
KEY_FILE_ENV = "SA_LLM_API_KEY_FILE"   # path of a text file holding the key; set to "" to disable the file
DEFAULT_KEY_FILE = Path.home() / ".superagent" / "api_key.txt"   # outside the repo: never committed or bundled
# In the repo root (s79e, user: the TA can paste their own key): gitignored, never committed; template
# `api_key.example.txt`. Besides the key it may set SA_LLM_BASE_URL=... and SA_LLM_PROXY=... lines.
REPO_KEY_FILE = Path(__file__).resolve().parents[1] / "api_key.txt"
PROXY_ENV = "SA_LLM_PROXY"   # optional proxy for LLM requests only, e.g. socks5://127.0.0.1:1080 (campus VPN)
_FILE_SETTINGS = ("SA_LLM_BASE_URL", "SA_LLM_PROXY")
KEY_PLACEHOLDER = "paste-your-api-key-here"   # the template's key line (api_key.example.txt)


def _key_file() -> Path | None:
    """The key file in use: env SA_LLM_API_KEY_FILE when set ("" = no file), else the repo's api_key.txt when it
    exists, else ~/.superagent/api_key.txt."""
    if KEY_FILE_ENV in os.environ:
        return Path(os.environ[KEY_FILE_ENV]) if os.environ[KEY_FILE_ENV] else None
    return REPO_KEY_FILE if REPO_KEY_FILE.exists() else DEFAULT_KEY_FILE


def _read_key_file() -> dict:
    """{"key": ..., "SA_LLM_BASE_URL": ..., "SA_LLM_PROXY": ...} from the key file: '#' lines are comments,
    `NAME=value` lines set the names in _FILE_SETTINGS, the first other non-blank line is the key."""
    path = _key_file()
    if path is None:
        return {}
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return {}
    out: dict = {}
    for ln in (x.strip() for x in lines):
        if not ln or ln.startswith("#"):
            continue
        name, eq, val = ln.partition("=")
        if eq and name.strip() in _FILE_SETTINGS:
            out.setdefault(name.strip(), val.strip())
        elif "key" not in out and ln != KEY_PLACEHOLDER:   # an unedited template line is no key
            out["key"] = ln
    return out


def api_key(env_name: str = API_KEY_ENV) -> str | None:
    """The API key: env `env_name` if set, else the key line of the key file (see _key_file). None when neither
    gives one. The key is never logged."""
    key = os.environ.get(env_name)
    if key:
        return key.strip()
    return _read_key_file().get("key") or None


def setting(name: str) -> str | None:
    """A connection setting (base URL, proxy): env `name` first, else a `name=value` line of the key file."""
    v = os.environ.get(name)
    if v:
        return v.strip()
    return _read_key_file().get(name) or None


class LLMError(RuntimeError):
    """The API refused or kept failing after the retries. `transient` is True when every attempt failed with a
    retryable error (connection, timeout, 429, 5xx): the API may come back, so a caller may try again later.
    False for a refusal (401/403, bad request) or a missing key/URL."""

    def __init__(self, msg: str, transient: bool = False):
        super().__init__(msg)
        self.transient = bool(transient)


_CODE_VERSION: str | None = None


def code_version() -> str:
    """Hash of the agent's own source (every .py under superagent/, line endings normalised so a Windows and a
    Linux checkout agree). Stamped on every cached response: a response is replayed only by the code that
    produced it, so a cache never feeds an old prompt's answer to changed code (audit 2026-11-23)."""
    global _CODE_VERSION
    if _CODE_VERSION is None:
        root = Path(__file__).resolve().parent
        h = hashlib.sha256()
        for f in sorted(root.rglob("*.py")):
            if "__pycache__" in f.parts:
                continue
            h.update(f.relative_to(root).as_posix().encode("utf-8") + b"\n")
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
        _CODE_VERSION = "c-" + h.hexdigest()[:16]
    return _CODE_VERSION


def cache_key(role: str, model: str, messages: list[dict]) -> str:
    blob = json.dumps({"role": role, "model": model, "messages": messages},
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _error_usage(exc: Exception) -> dict:
    """Token usage a provider attached to an error body, if any (billed failures)."""
    body = getattr(exc, "body", None)
    usage = body.get("usage") if isinstance(body, dict) else None
    return usage if isinstance(usage, dict) else {}


PROFILE_ENV = "SA_LLM_PROFILE"


def models_from_config(cfg: dict) -> dict[str, str | None]:
    """{"pro", "flash"} model ids from `config.yaml` `llm`.

    Explicit `llm.models` (both set) wins; otherwise the profile named by env `SA_LLM_PROFILE`,
    else `llm.profile`, is looked up in `llm.profiles`. An unknown profile name raises."""
    llm = cfg.get("llm") or {}
    explicit = llm.get("models") or {}
    if explicit.get("pro") and explicit.get("flash"):
        return {"pro": explicit["pro"], "flash": explicit["flash"]}
    name = os.environ.get(PROFILE_ENV) or llm.get("profile")
    if not name:
        return {"pro": None, "flash": None}
    profiles = llm.get("profiles") or {}
    if name not in profiles:
        raise ValueError(f"LLM profile {name!r} not in config.yaml llm.profiles {sorted(profiles)}")
    p = profiles[name] or {}
    return {"pro": p.get("pro"), "flash": p.get("flash")}


def _usage_dict(u: Any) -> dict:
    if u is None:
        return {}
    det = getattr(u, "completion_tokens_details", None)
    return {"prompt_tokens": getattr(u, "prompt_tokens", None),
            "completion_tokens": getattr(u, "completion_tokens", None),
            "reasoning_tokens": getattr(det, "reasoning_tokens", None) if det is not None else None}


def extract_json(text: str) -> Any:
    """Parse a JSON reply, tolerating a ```json fence or prose around one object/array."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
        if not starts:
            raise
        s = min(starts)
        e = max(t.rfind("}"), t.rfind("]"))
        return json.loads(t[s:e + 1])


@dataclass
class LLMResult:
    text: str | None
    parsed: Any = None
    model: str | None = None
    role: str | None = None
    replay: bool = False
    skipped: bool = False
    finish_reason: str | None = None      # "length" = cut at max_tokens (thinking models eat it)
    usage: dict | None = None             # prompt / completion / reasoning tokens of the last call
    error: str | None = None
    call_ids: list[str] = field(default_factory=list)


class LLMClient:
    def __init__(self, ledger: Ledger, cache_dir: Path, models: dict[str, str], *,
                 base_url: str | None = None, api_key: str | None = None,
                 base_url_env: str = "SA_LLM_BASE_URL", api_key_env: str = "SA_LLM_API_KEY",
                 max_retries: int = 3, backoff_s: float = 1.0, timeout_s: float = 120.0,
                 json_mode: bool = True, extra_body: dict | None = None, redact: tuple[str, ...] = ()):
        if not models.get("pro") or not models.get("flash"):
            raise ValueError("models must name both a 'pro' and a 'flash' model")
        self.ledger = ledger
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.models = dict(models)
        self._base_url, self._api_key = base_url, api_key
        self._base_url_env, self._api_key_env = base_url_env, api_key_env
        self.max_retries = int(max_retries)
        self.backoff_s = float(backoff_s)
        self.timeout_s = float(timeout_s)
        self.json_mode = json_mode
        self.extra_body = dict(extra_body) if extra_body else None
        self._client = None
        self.requests_sent = 0
        self.redact = tuple(redact)  # protected names (the task folder name): see hygiene.scrub

    @classmethod
    def from_config(cls, cfg: dict, ledger: Ledger, cache_dir: Path, **kw) -> "LLMClient":
        llm = cfg.get("llm", {})
        return cls(ledger, cache_dir, models_from_config(cfg),
                   base_url_env=llm.get("base_url_env", "SA_LLM_BASE_URL"),
                   api_key_env=llm.get("api_key_env", "SA_LLM_API_KEY"),
                   **{"extra_body": llm.get("extra_body"), **kw})

    # ---- transport ----------------------------------------------------------------------
    def _http(self):
        if self._client is None:
            import openai  # the only import of openai in the repo

            base = self._base_url or setting(self._base_url_env)
            key = self._api_key or api_key(self._api_key_env)
            if not base or not key:
                raise LLMError(f"set {self._base_url_env} and {self._api_key_env} (or the key file {REPO_KEY_FILE} / "
                               f"{DEFAULT_KEY_FILE}) to call the API (replays need neither)")
            proxy = setting(PROXY_ENV)
            extra = {"http_client": openai.DefaultHttpxClient(proxy=proxy)} if proxy else {}  # LLM calls only
            self._client = openai.OpenAI(base_url=base, api_key=key, max_retries=0,
                                         timeout=self.timeout_s, **extra)
        return self._client

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        import openai

        if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
            return True
        if isinstance(exc, openai.APIStatusError):
            return exc.status_code in RETRYABLE_STATUS
        return False

    # ---- cache --------------------------------------------------------------------------
    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _cache_get(self, role: str, messages: list[dict], first_model: str):
        order = [first_model] + [m for m in (self.models[role], self.models["flash"])
                                 if m != first_model]
        for model in dict.fromkeys(order):
            key = cache_key(role, model, messages)
            p = self._cache_path(key)
            if p.exists():
                try:
                    rec = json.loads(p.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue  # torn write: treat as a miss
                if rec.get("code_version") != code_version():
                    continue  # written by other code (or before versioning): a miss, re-asked and overwritten
                return model, key, rec
        return None

    # ---- one completion -----------------------------------------------------------------
    def _complete(self, role: str, messages: list[dict], max_tokens: int, temperature: float,
                  purpose: str, json_out: bool, res: LLMResult) -> str:
        """Cached completion; sends at most 1 + max_retries requests on a miss."""
        if role not in ("pro", "flash"):
            raise ValueError(f"role must be 'pro' or 'flash', got {role!r}")
        messages = scrub_messages(messages, self.redact)  # 2.14: no paths, URLs or task names leave the agent
        model = self.ledger.model_for(role, self.models)
        hit = self._cache_get(role, messages, model)
        if hit is not None:
            model, key, rec = hit
            self.ledger.log_replay(role=role, model=model, purpose=purpose, cache_key=key,
                                   replay_of=rec.get("call_id"), code_version=rec.get("code_version"),
                                   replay_of_attempt=rec.get("attempt"))
            res.replay, res.model = True, model
            res.finish_reason, res.usage = rec.get("finish_reason"), rec.get("usage")
            return rec["text"]

        if purpose == "planner" and not self.ledger.planner_allowed():
            raise PlannerStopped(f"planner calls stop at {self.ledger.caps.stop_planner_at:.0%} of a cap")
        key = cache_key(role, model, messages)
        est = estimate_prompt_tokens(messages)
        kwargs: dict[str, Any] = dict(model=model, messages=messages, max_tokens=int(max_tokens),
                                      temperature=temperature)
        if json_out and self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        http = self._http()  # missing key/URL raises here, before any reservation
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            r = self.ledger.reserve(model, est, max_tokens, role=role, purpose=purpose,
                                    cache_key=key)  # raises BudgetExceeded before sending
            res.call_ids.append(r.call_id)
            t0 = time.time()
            try:
                self.requests_sent += 1
                resp = http.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 - every failure is logged
                usage = _error_usage(exc)
                self.ledger.settle(r, ok=False, prompt_tokens=usage.get("prompt_tokens"),
                                   completion_tokens=usage.get("completion_tokens"),
                                   role=role, purpose=purpose, cache_key=key,
                                   error=f"{type(exc).__name__}: {exc}"[:500],
                                   latency_s=round(time.time() - t0, 3))
                last = exc
                if not self._retryable(exc) or attempt == self.max_retries:
                    break
                time.sleep(self.backoff_s * (2 ** attempt) * (1 + 0.25 * random.random()))
                continue
            u = getattr(resp, "usage", None)
            text = strip_think(resp.choices[0].message.content or "")
            finish = getattr(resp.choices[0], "finish_reason", None)
            usage = _usage_dict(u)
            self.ledger.settle(r, ok=True, prompt_tokens=getattr(u, "prompt_tokens", None),
                               completion_tokens=getattr(u, "completion_tokens", None),
                               role=role, purpose=purpose, cache_key=key,
                               request_id=getattr(resp, "id", None),
                               latency_s=round(time.time() - t0, 3))
            atomic_write_json(self._cache_path(key), {
                "key": key, "role": role, "model": model, "messages": messages, "text": text,
                "call_id": r.call_id, "attempt": self.ledger.attempt, "purpose": purpose,
                "request_id": getattr(resp, "id", None), "created": time.time(),
                "usage": usage, "finish_reason": finish, "code_version": code_version(),
            })
            res.model, res.finish_reason, res.usage = model, finish, usage
            return text
        raise LLMError(f"{type(last).__name__}: {last}", transient=self._retryable(last)) from last

    # ---- public -------------------------------------------------------------------------
    def list_models(self) -> list[str]:
        """Model ids the serving endpoint offers (GET /models). Free: no tokens, no ledger line."""
        return sorted(m.id for m in self._http().models.list())

    def chat(self, role: str, messages: list[dict], *, max_tokens: int = 1024,
             temperature: float = 0.0, purpose: str = "other",
             schema: type[BaseModel] | None = None) -> LLMResult:
        """One chat call. With `schema`, returns the validated model in `parsed`, or
        `skipped=True` after one failed repair. `BudgetExceeded`/`PlannerStopped` propagate:
        the caller decides what a stopped budget means."""
        res = LLMResult(text=None, role=role)
        res.text = self._complete(role, messages, max_tokens, temperature, purpose,
                                  schema is not None, res)
        if schema is None:
            return res
        try:
            res.parsed = schema.model_validate(extract_json(res.text))
            return res
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            err = str(exc)[:1500]
        if res.finish_reason == "length":
            # Cut off at max_tokens (often a runaway list): sending the cut text back only invites another
            # cut-off continuation, so ask afresh for a shorter complete answer (K2, s51).
            repair = list(messages) + [
                {"role": "user", "content": f"Your previous reply was cut off at the {int(max_tokens)}-token "
                 "limit before the JSON object was complete. Reply again with a SHORTER, complete JSON "
                 "object only: keep it well under the limit (no long enumerations of literal values)."}]
        else:
            repair = list(messages) + [
                {"role": "assistant", "content": res.text},
                {"role": "user", "content": "Your reply failed validation:\n" + err
                 + "\nReply again with only the corrected JSON object, nothing else."},
            ]
        cut1 = res.finish_reason == "length"
        try:
            text2 = self._complete("flash", repair, max_tokens, temperature, purpose + ":repair",
                                   True, res)
            res.text = text2
            res.parsed = schema.model_validate(extract_json(text2))
            return res
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            cut = " (both replies cut off at max_tokens)" if cut1 and res.finish_reason == "length" else ""
            res.skipped, res.error, res.parsed = True, f"validation failed twice{cut}: {exc}"[:1500], None
            return res
