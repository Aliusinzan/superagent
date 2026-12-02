"""Prompt hygiene (2.14): outgoing LLM text carries modality, profile facts and the metric, never where the task
lives or what it is called.

`scrub(text, names)` is applied by `llm.LLMClient` to every message it sends (system, user, repair, and the
model's own echoed reply), so no prompt builder can leak by mistake:
  - absolute paths (Windows drive / UNC, POSIX) keep only their last component: `<path>/train.csv`;
  - URLs become `<url>` (a task file's "source" link names the dataset);
  - each protected name (the task folder name; set by `cli.build_llm`) becomes `<task>`, matched
    case-insensitively with `_`, `-`, `+`, `.` or spaces between its tokens.
Names too generic to scrub safely (one token under 8 characters, e.g. `data`, `p01`) are skipped.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

URL_RE = re.compile(r"\b(?:https?|ftp|file)://[^\s\"'<>)\]}]+", re.IGNORECASE)
# Windows: C:\a\b or C:/a/b (a separator must follow the drive) and \\server\share; POSIX: /a/b/... with at least two
# segments, not preceded by a word character, dot, slash or colon (so URLs and relative paths are left alone).
# A space is part of the path when a separator still follows within the next few words (`D:\My Data\x\y.csv`);
# otherwise a path ends at whitespace, so prose after a path is left alone.
_WIN_CH = r"[^\s\"'<>|*?:,;()\[\]{}]"
_WIN_WORD = r"[^\s\"'<>|*?:,;()\[\]{}\\/]"
WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/]|\\\\)(?:" + _WIN_CH + r"| (?=(?:" + _WIN_WORD
                         + r"+ ){0,6}" + _WIN_WORD + r"*[\\/]))*")
POSIX_PATH_RE = re.compile(r"(?<![\w.~/\\:])/(?:[\w.\-+@]+/)+[\w.\-+@]*")

PATH_TOKEN = "<path>"
URL_TOKEN = "<url>"
NAME_TOKEN = "<task>"


def _last(p: str) -> str:
    parts = [x for x in re.split(r"[\\/]+", p) if x]
    tail = parts[-1] if parts else ""
    if re.fullmatch(r"[A-Za-z]:", tail):
        tail = ""
    return f"{PATH_TOKEN}/{tail}" if tail else PATH_TOKEN


def redact_paths(text: str) -> str:
    """Absolute paths -> `<path>/<last component>`; URLs -> `<url>`."""
    if not text:
        return text or ""
    text = URL_RE.sub(URL_TOKEN, text)
    text = WIN_PATH_RE.sub(lambda m: _last(m.group(0)), text)
    return POSIX_PATH_RE.sub(lambda m: _last(m.group(0)), text)


def name_tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[\s_\-+.]+", str(name).strip()) if t]


def protectable(name: str) -> bool:
    toks = name_tokens(name)
    return len(toks) >= 2 or (len(toks) == 1 and len(toks[0]) >= 8)


def name_pattern(names: Iterable[str]) -> re.Pattern | None:
    alts = []
    for n in names:
        if n and protectable(n):
            alts.append(r"[\s_\-+.]*".join(re.escape(t) for t in name_tokens(n)))
    if not alts:
        return None
    alts.sort(key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(alts) + r")(?![A-Za-z0-9])", re.IGNORECASE)


def scrub(text: str, names: Iterable[str] = ()) -> str:
    """Paths and URLs first (a path may contain the name), then the protected names."""
    out = redact_paths(text)
    pat = name_pattern(names)
    return pat.sub(NAME_TOKEN, out) if pat else out


def scrub_messages(messages: list[dict], names: Iterable[str] = ()) -> list[dict]:
    """A new message list with every string `content` scrubbed (other keys copied unchanged)."""
    names = list(names)
    out = []
    for m in messages:
        c = m.get("content")
        out.append({**m, "content": scrub(c, names)} if isinstance(c, str) else dict(m))
    return out


def leaks(text: str, names: Iterable[str] = ()) -> list[str]:
    """What `scrub` would still change: protected names, absolute paths or URLs found in text (for tests)."""
    found = []
    pat = name_pattern(names)
    if pat:
        found += [m.group(0) for m in pat.finditer(text)]
    found += [m.group(0) for m in URL_RE.finditer(text)]
    found += [m.group(0) for m in WIN_PATH_RE.finditer(URL_RE.sub("", text))]
    found += [m.group(0) for m in POSIX_PATH_RE.finditer(URL_RE.sub("", text))]
    return found
