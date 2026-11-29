"""A local OpenAI-compatible stub API for the fault suite (loopback only; no real model, no key).

Behaviour is a list of phases; each request is answered by the first phase whose condition holds:
    {"until_s": 600, "status": 503}           every request in the first 600 s after the first request gets 503
    {"until_s": 20, "min_fails": 4, "status": 503}   ... and on past 20 s until at least 4 requests other than the
                                               load parse check got it (one whole call with its client retries
                                               fails in the search, however fast the stages before it ran; s81)
    {"after_requests": 2, "status": 401}       every request after the first 2 gets HTTP 401
otherwise the next scripted reply (`script`), then `default`.

Analyst, schema-engineer, parse-check and run-report calls (2.13, 2.8, 2.3; told apart by their system prompt) get a
fixed neutral reply (no opening hypotheses; no feature ops; a summary without numbers) and never take a scripted reply; phases still apply to
them, but `after_requests` counts only the other requests, so the scripts address planner/codegen calls.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USAGE = {"prompt_tokens": 3000, "completion_tokens": 150}
FIXED = {"analyst": json.dumps({"hypotheses": []}), "report": "The run finished; see the sections above.",
         "schema": json.dumps({"names_meaningful": True, "ops": []}),
         "parse_check": json.dumps({"metric": None, "target": None, "column_names": None})}


def kind(body: dict) -> str:
    """'analyst', 'report', 'schema', 'parse_check' or 'scripted', from the system prompt of a chat request."""
    sys_ = next((m.get("content") or "" for m in body.get("messages") or [] if m.get("role") == "system"), "")
    if sys_.startswith("You are the analyst of an AutoML agent"):
        return "analyst"
    if sys_.startswith("You read the README of a classification task"):
        return "parse_check"
    if sys_.startswith("You are the schema engineer of an AutoML agent"):
        return "schema"
    if sys_.startswith("You write the summary section of an AutoML run report"):
        return "report"
    return "scripted"


def proposal(action: str = "experiment", config: dict | None = None, gain: float = 0.0,
             hyp: str = "fault-suite hypothesis", ev: str = "fault-suite evidence") -> str:
    """A planner reply in the Proposal schema."""
    return json.dumps({"action": action, "config": config, "hypothesis": hyp, "evidence": ev,
                       "predicted_gain": gain, "est_minutes": None})


class StubAPI:
    def __init__(self, script: list[str] | None = None, default: str | None = None,
                 phases: list[dict] | None = None):
        self.script = list(script or [])
        self.default = default if default is not None else proposal("stop")
        self.phases = list(phases or [])
        self.t0 = time.time()
        self.t_first: float | None = None  # the outage clock starts at the first request
        self.log: list[dict] = []  # one entry per request: time, status, model
        self._lock = threading.Lock()
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                k = kind(body)
                status, content = stub._answer(k)
                if status != 200:
                    out = {"error": {"message": f"fault-suite stub {status}", "type": "stub", "code": status}}
                else:
                    out = {"id": f"stub-{len(stub.log)}", "object": "chat.completion", "created": 0,
                           "model": body.get("model"),
                           "choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": content}}],
                           "usage": {**USAGE, "total_tokens": sum(USAGE.values())}}
                with stub._lock:
                    stub.log.append({"t": round(time.time() - stub.t0, 2), "status": status,
                                     "model": body.get("model"), "kind": k})
                data = json.dumps(out).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _answer(self, k: str = "scripted") -> tuple[int, str | None]:
        with self._lock:
            n = sum(1 for r in self.log if r.get("kind", "scripted") == "scripted")
            if self.t_first is None:
                self.t_first = time.time()
            age = time.time() - self.t_first
            for ph in self.phases:
                if "until_s" in ph:
                    fails = sum(1 for r in self.log if r["status"] == ph["status"] and r.get("kind") != "parse_check")
                    if age < ph["until_s"] or fails < ph.get("min_fails", 0):
                        return ph["status"], None
                if "after_requests" in ph and n >= ph["after_requests"]:
                    return ph["status"], None
            if k in FIXED:
                return 200, FIXED[k]
            return 200, (self.script.pop(0) if self.script else self.default)

    def count(self, status: int | None = None, kind: str | None = None) -> int:
        return sum(1 for r in self.log if (status is None or r["status"] == status)
                   and (kind is None or r.get("kind") == kind))

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
