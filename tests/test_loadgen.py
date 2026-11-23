"""Module 3.3 loader synthesis: folder view, sandboxed load() under the audit guard, contract, repairs, CLI."""
import json

import numpy as np
import pandas as pd
import pytest

from superagent import cli
from superagent import loadgen as LG
from superagent.codegen import CodegenRejected
from superagent.state import read_jsonl
from superagent.task import TARGET_COL, TaskContractError, load_task
from test_codegen import ScriptedLLM
from test_llm_ledger import MODELS, PRICES_YAML, Stub

RNG = np.random.default_rng(7)

GOOD = '''import pandas as pd
from pathlib import Path


def load(task_dir):
    root = Path(task_dir)
    train = pd.read_csv(root / "train_feats.csv")
    answers = pd.read_csv(root / "answers_trn.dat", header=None, names=["repaid"])
    train["repaid"] = answers["repaid"].to_numpy()
    test = pd.read_csv(root / "test_feats.csv")
    return {"train": train, "test": test, "target": "repaid", "id_col": "app_id"}
'''
# first guess: the label file read with a header row -> one label short -> length error in the dry run
WRONG = GOOD.replace(', header=None, names=["repaid"]', "").replace('answers["repaid"]', "answers.iloc[:, 0]")


def _odd_task(root, n_train=300, n_test=40):
    """Labels in a separate, oddly named file the built-in reader cannot place (`.dat`, no label token)."""
    root.mkdir(parents=True)

    def frame(n, start):
        return pd.DataFrame({"app_id": np.arange(start, start + n), "income": RNG.normal(50, 15, n).round(3),
                             "region": RNG.choice(["n", "s", "e"], n), "debt": RNG.normal(10, 4, n).round(4)})
    tr, te = frame(n_train, 1), frame(n_test, 10_000)
    y = np.where(tr["income"] - 2 * tr["debt"] + RNG.normal(0, 5, n_train) > 30, "yes", "no")
    tr.to_csv(root / "train_feats.csv", index=False)
    te.to_csv(root / "test_feats.csv", index=False)
    (root / "answers_trn.dat").write_text("\n".join(y) + "\n", encoding="utf-8")
    (root / "test_labels.csv").write_text("app_id,repaid\n" + "\n".join(f"{i},yes" for i in te["app_id"]),
                                          encoding="utf-8")  # must stay hidden and unreadable
    (root / "README.md").write_text(
        "Each row of `train_feats.csv` is one loan application. Whether the loan was repaid is given in "
        "`answers_trn.dat`, one value per line, in the same order. Predict it for `test_feats.csv`. "
        "Report accuracy.", encoding="utf-8")
    return root, tr, y


def test_builtin_reader_fails_on_the_odd_task(tmp_path):
    root, _, _ = _odd_task(tmp_path / "task")
    with pytest.raises(TaskContractError):
        load_task(root, work_dir=tmp_path / "w")


def test_folder_view_hides_test_labels_and_shows_heads_only(tmp_path):
    root, tr, _ = _odd_task(tmp_path / "task")
    listing, hidden = LG.folder_view(root)
    assert hidden == ["test_labels.csv"]
    paths = [e.get("path") for e in listing]
    assert "test_labels.csv" not in paths and {"train_feats.csv", "answers_trn.dat", "README.md"} <= set(paths)
    head = next(e["head"] for e in listing if e.get("path") == "train_feats.csv")
    assert len(head.splitlines()) == LG.HEAD_LINES and str(tr["income"].iloc[100]) not in head
    assert LG.expected_test_rows(root) == [40, 41]  # rows read; line count with / without a header line


def test_synthesis_repairs_then_loads_the_odd_task(tmp_path):
    """3.3 acceptance: labels in a separate, oddly named file -> loaded within three attempts."""
    root, tr, y = _odd_task(tmp_path / "task")
    run = tmp_path / "run"
    llm = ScriptedLLM([WRONG, GOOD])
    lt, summary = LG.LoaderSynth(root, run, llm).attempt("built-in reader failed")
    assert lt is not None and summary["accepted"] and summary["attempts"] == 2 <= 3
    assert [c["role"] for c in llm.calls] == ["pro", "flash"]
    assert "Traceback" in llm.calls[1]["messages"][-1]["content"]  # the repair carries the error
    assert lt.spec.classes == ["no", "yes"] and lt.spec.id_col == "app_id" and lt.spec.metric == "accuracy"
    assert lt.spec.feature_cols == ["income", "region", "debt"] and lt.spec.n_rows["test"] == 40
    assert (np.asarray(lt.spec.classes, dtype=object)[lt.train[TARGET_COL]] == y).all()
    assert lt.spec.sources["layout"] == "generated_loader" and lt.spec.sources["loader"]["attempts"] == 2
    # the LLM saw README, listing and heads; never the hidden test labels or a data row beyond the head
    prompt = json.dumps(llm.calls[0]["messages"])
    assert "answers_trn.dat" in prompt and "loan application" in prompt
    assert "test_labels.csv" not in prompt and str(tr["income"].iloc[150]) not in prompt
    recs = read_jsonl(run / "loader" / "attempts.jsonl")
    assert [r["outcome"] for r in recs] == ["rejected", "accepted"] and recs[0]["stage"] == "dry_run"
    assert (run / "loader" / "a0" / "code.py").exists() and (run / "loader" / "accepted.json").exists()
    # resume: the accepted frames are reused, no LLM
    again = LG.load_or_synthesize(root, run, llm_factory=lambda: pytest.fail("no LLM on resume"))
    assert again.spec.n_rows == lt.spec.n_rows and again.spec.sources["loader"]["reloaded"]
    pd.testing.assert_frame_equal(again.train, lt.train)


@pytest.mark.parametrize("body,needle", [
    ('    return pd.read_csv(str(Path(task_dir).parent / "vault" / "secret.csv"))\n', "outside the task folder"),
    ('    return pd.read_csv(str(Path(task_dir) / "test_labels.csv"))\n', "test label file"),
    ('    with open(str(Path(task_dir) / "x.txt"), "w") as f:\n        f.write("x")\n', "writing"),
    ('    return pd.read_parquet(str(Path(task_dir).parent / "vault" / "s.parquet"))\n', "outside the task folder"),
    ('    return [p.name for p in Path(task_dir).parent.iterdir()]\n', "outside the task folder"),
    ('    return Path(task_dir, "train_feats.csv").replace(Path(task_dir, "t.csv"))\n', "os.rename"),
])
def test_runtime_guard_confines_the_loader(tmp_path, body, needle):
    root, _, _ = _odd_task(tmp_path / "task")
    (tmp_path / "vault").mkdir()
    (tmp_path / "vault" / "secret.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "vault" / "s.parquet")
    adir = tmp_path / "a"
    adir.mkdir()
    (adir / "code.py").write_text("import pandas as pd\nfrom pathlib import Path\n\n\ndef load(task_dir):\n" + body,
                                  encoding="utf-8")
    (adir / "request.json").write_text(json.dumps({"root": str(root), "deny": ["test_labels.csv"]}),
                                       encoding="utf-8")
    res = LG.run_loader(adir, timeout_s=120)
    assert not res["ok"] and needle in res["error"], res
    assert not (root / "x.txt").exists() and (root / "train_feats.csv").exists()


def test_top_level_code_runs_under_the_guard(tmp_path):
    root, _, _ = _odd_task(tmp_path / "task")
    (tmp_path / "secret.txt").write_text("s", encoding="utf-8")
    adir = tmp_path / "a"
    adir.mkdir()
    (adir / "code.py").write_text(f"S = open({str(tmp_path / 'secret.txt')!r}).read()\n\n\ndef load(task_dir):\n"
                                  "    return S\n", encoding="utf-8")
    (adir / "request.json").write_text(json.dumps({"root": str(root), "deny": []}), encoding="utf-8")
    res = LG.run_loader(adir, timeout_s=120)
    assert not res["ok"] and "outside the task folder" in res["error"]


@pytest.mark.parametrize("src,needle", [
    ("import os\ndef load(task_dir):\n    return os.listdir(task_dir)\n", "'os'"),
    ("import pandas as pd\ndef load(task_dir):\n    pd.DataFrame().to_csv('x')\n", "to_csv"),
    ("import zipfile\ndef load(task_dir):\n    zipfile.ZipFile('a.zip').extractall()\n", "extractall"),
    ("import pandas as pd\ndef load(task_dir):\n    return pd.read_pickle('x')\n", "read_pickle"),
    ("def load(task_dir):\n    return eval('1')\n", "'eval'"),
    ("def load(a, b):\n    return {}\n", "exactly 1"),
])
def test_loader_static_gate(src, needle):
    with pytest.raises(CodegenRejected, match=needle):
        LG.CG.static_check(src, LG.KIND, LG.POLICY)


def test_static_gate_allows_reading():
    LG.CG.static_check(GOOD, LG.KIND, LG.POLICY)
    LG.CG.static_check("import json\ndef load(task_dir):\n    with open(task_dir + '/m.json') as f:\n"
                       "        return json.load(f)\n", LG.KIND, LG.POLICY)


@pytest.mark.parametrize("edit,needle", [
    (('"test": test,', '"test": train,'), "label column"),               # labels in test
    (('test = pd.read_csv(root / "test_feats.csv")', 'test = pd.read_csv(root / "test_feats.csv").head(10)'),
     "test has 10 rows"),
    (('to_numpy()', 'to_numpy()\n    train.loc[3, "repaid"] = None'), "no label"),
    (('"target": "repaid"', '"target": "nope"'), "not in train"),
])
def test_contract_rejections(tmp_path, edit, needle):
    root, _, _ = _odd_task(tmp_path / "task")
    src = GOOD.replace(*edit)
    assert src != GOOD
    lt, summary = LG.LoaderSynth(root, tmp_path / "run", ScriptedLLM([]), max_repairs=0).attempt("x", source=src)
    assert lt is None and summary["final_stage"] == "contract" and needle in summary["final_error"]


def test_failed_synthesis_is_not_retried(tmp_path):
    root, _, _ = _odd_task(tmp_path / "task")
    run = tmp_path / "run"
    llm = ScriptedLLM([WRONG] * 4)
    with pytest.raises(TaskContractError, match="failed after 4 attempt"):
        LG.load_or_synthesize(root, run, llm_factory=lambda: (llm, None))
    assert len(llm.calls) == 4 and [c["role"] for c in llm.calls] == ["pro", "flash", "flash", "flash"]
    with pytest.raises(TaskContractError, match="failed earlier"):
        LG.load_or_synthesize(root, run, llm_factory=lambda: pytest.fail("not again"))


def test_clean_task_never_asks_and_no_llm_keeps_the_builtin_error(tmp_path):
    from test_search import _task
    task = _task(tmp_path / "clean")
    lt = LG.load_or_synthesize(task, tmp_path / "r1", llm_factory=lambda: pytest.fail("no synthesis"))
    assert lt.spec.sources["layout"] == "tables"
    root, _, _ = _odd_task(tmp_path / "odd")
    with pytest.raises(TaskContractError):
        LG.load_or_synthesize(root, tmp_path / "r2", llm_factory=None)
    with pytest.raises(TaskContractError, match="unavailable"):
        LG.load_or_synthesize(root, tmp_path / "r3", llm_factory=lambda: (None, "no models"))


def test_cli_hybrid_run_loads_the_odd_task_through_the_api(tmp_path, monkeypatch):
    """End to end: the real LLMClient against a stub API answers the loader; the run packages a valid file."""
    stub = Stub()
    stub.script = [(200, json.dumps({"code": GOOD, "rationale": "labels file"}),
                    {"prompt_tokens": 2000, "completion_tokens": 300})]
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
        root, _, _ = _odd_task(tmp_path / "task")
        run = tmp_path / "run"
        assert cli.main(["run", str(root), "--out", str(run), "--timeout-min", "5", "--budget-min", "0.01"]) == 0
        st = json.loads((run / "state.json").read_text(encoding="utf-8"))
        assert all(s["status"] == "done" for s in st["stages"].values())
        spec = json.loads((run / "spec.json").read_text(encoding="utf-8"))
        assert spec["sources"]["layout"] == "generated_loader" and spec["id_col"] == "app_id"
        assert cli.main(["verify", str(run)]) == 0
        pred = pd.read_csv(run / "final" / "predictions.csv")
        assert len(pred) == 40 and list(pred.columns) == ["app_id", "repaid"]
        led = read_jsonl(next((tmp_path / "ledgers").glob("t-*/llm_calls.jsonl")))
        assert any(r.get("purpose") == "loader" and r["status"] == "ok" for r in led)
    finally:
        stub.close()
