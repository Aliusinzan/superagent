"""2.14 prompt hygiene: prompts carry modality, profile facts and the metric, never task or dataset names.

Three layers: (1) the prompt templates and every other string literal in the package name no released task or
dataset; (2) the client scrubs every message it sends (paths, URLs, the task folder name), repair messages included;
(3) end to end, a hybrid+ run on a folder named like a released task, with the name in its README and a source URL
in a side file, sends nothing to the (stub) API that names it or says where it lives.
"""
import ast
import json
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from superagent import cli, hygiene
from superagent.codegen import _trace
from superagent.ledger import Caps, Ledger, load_prices
from superagent.llm import LLMClient
from test_llm_ledger import MODELS, PRICES_YAML, Stub
from test_loadgen import GOOD, WRONG, _odd_task

PKG = Path(__file__).resolve().parents[1] / "superagent"
RELEASED = ["in_vehicle_coupon_recommendation", "headlines_ctr_clean"]
# released tasks, the practice sets' sources, and the candidate public sets (P5): none may steer a prompt
DATASET_TERMS = ["coupon", "headline", "click-through", "beans", "fake job", "fake_job", "chnsenticorp",
                 "emotion", "adult income", "census income", "covertype", "bank marketing", "oxford", "pets",
                 "tweet_eval", "banking77", "eurosat", "dtd", "product_sentiment", "scientist salary", "students' dropout",
                 "online shoppers", "dermamnist", "medmnist", "fer2013", "fer-2013", "fgvc"]


def _string_literals(path: Path):
    """(lineno, text) of every string constant except docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docs.add(id(first.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            yield node.lineno, node.value


def _term_re():
    alts = [re.escape(t) for t in DATASET_TERMS] + [r"[\s_\-]*".join(n.split("_")) for n in RELEASED]
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(alts) + r")(?![a-z0-9])", re.IGNORECASE)


def test_no_task_or_dataset_name_in_any_package_string():
    """Prompt templates (SYSTEM_PROMPT etc.) and every other literal: no task-name logic and nothing to leak."""
    pat = _term_re()
    hits = [f"{p.relative_to(PKG.parent)}:{ln}: {m.group(0)!r}"
            for p in sorted(PKG.rglob("*.py")) for ln, s in _string_literals(p) for m in pat.finditer(s)]
    assert not hits, hits


# ---------------------------------------------------------------- scrub unit tests
@pytest.mark.parametrize("text,expect", [
    (r'File "C:\sa_data\tasks\in_vehicle_coupon_recommendation\load.py", line 3', 'File "<path>/load.py", line 3'),
    ('"C:\\\\sa_data\\\\tasks\\\\x\\\\C_train.npy"', '"<path>/C_train.npy"'),
    ("see D:/superagent/runs/a.json:12", "see <path>/a.json:12"),
    ('File "/content/sa/runs/x/exps/p01/run.py", line 9', 'File "<path>/run.py", line 9'),
    ("src https://archive.ics.uci.edu/dataset/603/in+vehicle", "src <url>"),
    ('{"a": 1, "b": "x"}', '{"a": 1, "b": "x"}'),  # a one-letter key before a colon is not a drive
    ("train/<class>/ and val/<class>/; ratio 3:1; C: drive", "train/<class>/ and val/<class>/; ratio 3:1; C: drive"),
])
def test_redact_paths(text, expect):
    assert hygiene.scrub(text) == expect


def test_redact_paths_with_spaces_in_directory_names():
    p = r"D:\Superagent\Superagent Main working folder\superagent\ledgers\t\llm_calls.jsonl"
    assert hygiene.redact_paths(f"wrote {p} ok") == "wrote <path>/llm_calls.jsonl ok"
    esc = json.dumps(p)[1:-1]  # JSON-escaped (doubled backslashes), as in a request body
    assert hygiene.leaks(hygiene.redact_paths(f"wrote {esc} ok")) == []
    assert hygiene.redact_paths(r"read C:\a\b.csv and then stop") == "read <path>/b.csv and then stop"


def test_task_name_variants_scrubbed_generic_names_kept():
    names = ["in_vehicle_coupon_recommendation"]
    t = "The In Vehicle Coupon Recommendation task (in-vehicle-coupon-recommendation; in_vehicle_coupon_recommendation)"
    assert hygiene.scrub(t, names) == "The <task> task (<task>; <task>)"
    assert hygiene.scrub("data p01 task train", ["data", "p01", "task", "train"]) == "data p01 task train"
    assert hygiene.scrub("predict the label", ["headlines_ctr_clean"]) == "predict the label"
    assert hygiene.leaks(hygiene.scrub(t, names), names) == []


def test_codegen_repair_traceback_has_no_paths():
    tb = ("Traceback (most recent call last):\n"
          '  File "C:\\superagent\\runs\\cli_in_vehicle_coupon_recommendation\\codegen\\p01\\a0\\gen.py", line 4\n'
          "KeyError: 'x'")
    out = _trace(tb)
    assert "superagent" not in out and "coupon" not in out and 'File "<path>/gen.py", line 4' in out


# ---------------------------------------------------------------- client layer
class Ans(BaseModel):
    ok: int


def test_client_scrubs_every_outgoing_message_including_repairs(tmp_path):
    stub = Stub()
    stub.script = [(200, "not json", {"prompt_tokens": 10, "completion_tokens": 2}),
                   (200, '{"ok": 1}', {"prompt_tokens": 10, "completion_tokens": 2})]
    try:
        (tmp_path / "p.yaml").write_text(PRICES_YAML, encoding="utf-8")
        led = Ledger(tmp_path / "led", "a1", load_prices(tmp_path / "p.yaml"), Caps(), run_dir=tmp_path / "a1")
        name = "in_vehicle_coupon_recommendation"
        llm = LLMClient(led, tmp_path / "led" / "cache", MODELS, base_url=stub.url, api_key="k", backoff_s=0,
                        redact=(name,))
        msgs = [{"role": "system", "content": "Reply in JSON."},
                {"role": "user", "content": f"task {name} at C:\\sa_data\\tasks\\{name}\\train.csv, "
                                            f"source https://example.org/{name}"}]
        res = llm.chat("pro", msgs, schema=Ans, purpose="other")
        assert res.parsed.ok == 1 and len(stub.requests) == 2  # second request is the validation repair
        for body in stub.requests:
            text = "\n".join(m["content"] for m in body["messages"])
            assert hygiene.leaks(text, [name]) == [] and "sa_data" not in text, text
        assert msgs[1]["content"].startswith(f"task {name}")  # the caller's list is not mutated
    finally:
        stub.close()


# ---------------------------------------------------------------- end to end
def test_hybrid_run_on_a_released_task_name_sends_nothing_that_names_it(tmp_path, monkeypatch):
    """Loader synthesis (with a repair carrying a traceback), and every later call, through the real client."""
    name = "in_vehicle_coupon_recommendation"
    stub = Stub()
    stub.script = [(200, json.dumps({"code": WRONG, "rationale": "first guess"}), {"prompt_tokens": 2000,
                                                                                   "completion_tokens": 300}),
                   (200, json.dumps({"code": GOOD, "rationale": "labels file"}), {"prompt_tokens": 2000,
                                                                                  "completion_tokens": 300})]
    try:
        (tmp_path / "root").mkdir()
        (tmp_path / "root" / "prices.yaml").write_text(PRICES_YAML, encoding="utf-8")
        import superagent.menu as M
        monkeypatch.setattr(M, "ROOT", tmp_path / "root")
        cfg = cli.load_config()
        cfg["llm"]["models"] = dict(MODELS)
        monkeypatch.setattr(cli, "load_config", lambda: cfg)
        monkeypatch.setenv("SA_LLM_BASE_URL", stub.url)
        monkeypatch.setenv("SA_LLM_API_KEY", "k")
        monkeypatch.setenv("SA_LEDGER_ROOT", str(tmp_path / "ledgers"))
        root, _, _ = _odd_task(tmp_path / "data" / name)
        readme = root / "README.md"
        readme.write_text("In-Vehicle Coupon Recommendation (in_vehicle_coupon_recommendation). "
                          + readme.read_text(encoding="utf-8"), encoding="utf-8")
        (root / "info.json").write_text(json.dumps({"source": f"https://archive.example.org/dataset/{name}"}),
                                        encoding="utf-8")
        run = tmp_path / "runs" / f"cli_{name}"
        assert cli.main(["run", str(root), "--out", str(run), "--timeout-min", "5", "--budget-min", "0.01"]) == 0
        assert cli.main(["verify", str(run)]) == 0
        assert len(stub.requests) >= 2
        assert any("Traceback" in m["content"] for b in stub.requests for m in b["messages"])  # repair went out
        for body in stub.requests:
            text = "\n".join(m["content"] for m in body["messages"])
            assert hygiene.leaks(text, [name]) == [], hygiene.leaks(text, [name])
            assert str(tmp_path) not in text and "coupon" not in text.lower() and "archive.example" not in text
    finally:
        stub.close()
