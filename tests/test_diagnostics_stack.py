"""Modules 2.9 diagnostics and 2.12 stacker, plus the hand-feature pair runner (text_repr stats)."""
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from superagent import diagnostics as D
from superagent import folds as F
from superagent import menu as M
from superagent import pipelines as P
from superagent import stack as S
from superagent.evaluate import cross_validate
from superagent.executor import run_experiment
from superagent.metrics import get_metric
from superagent.task import TARGET_COL, TaskSpec

ACC = get_metric("accuracy")
RNG = np.random.default_rng(7)


def _spec(feats, text=(), classes=(0, 1), metric="accuracy"):
    return TaskSpec(task_dir="synthetic", modality="text" if text else "tabular", target="y", classes=list(classes),
                    metric=metric, feature_cols=list(feats), text_cols=list(text), image_col=None, id_col=None,
                    has_val=False, n_rows={"train": 0})


def _plan(y, structure=None):
    return F.make_folds(np.asarray(y), structure or {"entities": {"candidates": []}})


# ----------------------------------------------------------------------------- diagnostics: headline numbers

def test_per_class_and_confusions():
    y = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 2])
    p = np.array([0, 0, 1, 1, 1, 2, 2, 1, 1, 0])
    pc = D.per_class(y, p, ["a", "b", "c"])
    assert [r["support"] for r in pc] == [3, 2, 5]
    assert pc[1]["recall"] == 1.0 and pc[2]["recall"] == 0.4
    conf = D.confusions(y, p, ["a", "b", "c"])
    assert conf[0] == {"true": "c", "pred": "b", "count": 2, "share_of_errors": 0.5}
    assert D.confusions(y, y, ["a", "b", "c"]) == []


def test_calibration_separates_calibrated_from_overconfident():
    n = 20_000
    q = RNG.random(n)
    y = (RNG.random(n) < q).astype(int)
    good = D.calibration(y, np.column_stack([1 - q, q]))
    over = np.clip((q - 0.5) * 3 + 0.5, 0.01, 0.99)
    bad = D.calibration(y, np.column_stack([1 - over, over]))
    assert good["ece"] < 0.02 < 0.08 < bad["ece"]
    assert good["basis"] == "p(class 1)" and sum(b["n"] for b in good["bins"]) == n
    multi = D.calibration(np.array([0, 1, 2]), np.eye(3))
    assert multi["basis"] == "top-class confidence" and multi["ece"] == 0.0


# ----------------------------------------------------------------------------- diagnostics: slices

def _tab(n=3000):
    df = pd.DataFrame({"grp": RNG.choice(["u", "v", "w", "hard"], n), "x": RNG.normal(size=n),
                       "txt": [" ".join(["w"] * int(k)) for k in RNG.integers(1, 30, n)]})
    df.loc[RNG.random(n) < 0.03, "x"] = np.nan
    y = RNG.integers(0, 2, n)
    hit = np.where(df["grp"] == "hard", RNG.random(n) < 0.5, RNG.random(n) < 0.85)
    pred = np.where(hit, y, 1 - y)
    proba = np.column_stack([1 - pred * 0.8 - 0.1, pred * 0.8 + 0.1])
    return df, y, proba, pred


def test_slices_flag_the_weak_level_and_cover_kinds():
    df, y, proba, pred = _tab()
    spec = _spec(["grp", "x", "txt"], text=["txt"])
    tabs = D.slices(spec, df, y, proba, pred, ACC)
    dims = {t["dimension"]: t for t in tabs}
    assert set(dims) == {"categorical:grp", "numeric:x", "length:txt"}
    grp = {b["value"]: b for b in dims["categorical:grp"]["bins"]}
    assert grp["hard"]["weak"] and grp["hard"]["z"] < -5
    assert not any(grp[v]["weak"] for v in "uvw")
    assert "(missing)" in {b["value"] for b in dims["numeric:x"]["bins"]}
    assert len(dims["length:txt"]["bins"]) == 4
    ws = D.weak_slices(tabs)
    assert ws[0]["dimension"] == "categorical:grp" and ws[0]["value"] == "hard"
    assert sum(b["n"] for b in dims["numeric:x"]["bins"]) == len(y)


def test_slices_ignore_column_names():
    """Same data under other names and column order: same slice numbers."""
    df, y, proba, pred = _tab()
    a = D.slices(_spec(["grp", "x", "txt"], text=["txt"]), df, y, proba, pred, ACC)
    df2 = df.rename(columns={"grp": "q1", "x": "q2", "txt": "q3"})[["q3", "q1", "q2"]]
    b = D.slices(_spec(["q3", "q1", "q2"], text=["q3"]), df2, y, proba, pred, ACC)
    key = lambda ts: sorted((t["kind"], tuple((x["n"], x["accuracy"]) for x in t["bins"])) for t in ts)  # noqa: E731
    assert key(a) == key(b)


def test_small_bins_never_flagged_and_categorical_other():
    n = 2000
    df = pd.DataFrame({"c": [f"L{i % 40}" for i in range(n)]})
    y = np.zeros(n, dtype=int)
    pred = y.copy()
    pred[df["c"] == "L39"] = 1          # 50 rows, all wrong, but folded into (other)
    tabs = D.slices(_spec(["c"]), df, y, np.column_stack([1 - pred, pred]), pred, ACC)
    vals = {b["value"] for b in tabs[0]["bins"]}
    assert len(vals) == D.MAX_LEVELS + 1 and "(other)" in vals
    tiny = D._slice_table("d", "k", pd.Series(["a"] * 10 + ["b"] * 990), np.zeros(1000, int),
                          np.ones((1000, 2)) / 2, np.r_[np.ones(10, int), np.zeros(990, int)], ACC, 0.99)
    assert not any(b["weak"] for b in tiny["bins"])


def test_pair_similarity_near_duplicate_slice():
    n = 3000
    vocab = [f"w{i}" for i in range(400)]
    A, B, near = [], [], []
    for i in range(n):
        a = list(RNG.choice(vocab, 10, replace=False))
        if i % 4 == 0:   # near-duplicate: one word changed
            b = a[:9] + ["zz"]
            near.append(True)
        else:
            b = list(RNG.choice(vocab, 10, replace=False))
            near.append(False)
        A.append(" ".join(a)); B.append(" ".join(b))
    near = np.array(near)
    y = RNG.integers(0, 2, n)
    hit = np.where(near, RNG.random(n) < 0.5, RNG.random(n) < 0.8)
    pred = np.where(hit, y, 1 - y)
    df = pd.DataFrame({"a": A, "b": B})
    st = {"parallel": [{"a": "a", "b": "b", "kind": "text"}]}
    tabs = D.slices(_spec(["a", "b"], text=["a", "b"]), df, y, np.column_stack([1 - pred, pred]), pred, ACC, st)
    sim = next(t for t in tabs if t["kind"] == "pair similarity")
    nd = next(b for b in sim["bins"] if b["value"].startswith("near_duplicate"))
    assert nd["n"] == near.sum() and nd["weak"]
    assert D.pair_similarity(pd.Series(["a b", "x"]), pd.Series(["b a", "y"]), "text").tolist() == [1.0, 0.0]
    assert D.pair_similarity(pd.Series(["p", "q"]), pd.Series(["p", "r"]), "categorical").tolist() == [1.0, 0.0]
    assert D.pair_similarity(pd.Series([2.0, 1.0]), pd.Series([2.0, 3.0]), "numeric").tolist() == [1.0, 0.5]


def test_entity_frequency_bins():
    groups = np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3] + list(range(10, 30)))
    n = len(groups)
    tabs = D.slices(_spec(["c"]), pd.DataFrame({"c": ["x"] * n}), np.zeros(n, int), np.ones((n, 2)) / 2,
                    np.zeros(n, int), ACC, groups=groups)
    ef = next(t for t in tabs if t["kind"] == "entity frequency")
    assert {b["value"]: b["n"] for b in ef["bins"]} == {"1": 21, "2": 2, "3-4": 3, "5-9": 5}


# ----------------------------------------------------------------------------- diagnostics: noise floor

def test_noise_floor_counts_forced_errors_and_swapped_pairs():
    df = pd.DataFrame({"a": ["p", "p", "p", "q", "r", "s"], "b": ["x", "x", "x", "y", "z", "t"]})
    y = np.array([1, 1, 0, 1, 0, 1])
    nf = D.noise_floor(df, y)
    assert nf == {"duplicate_groups": 1, "conflicting_groups": 1, "forced_errors": 1}
    # antisymmetric pair: (s, t, 1) and (t, s, 1) are the same comparison with contradicting labels
    df2 = pd.DataFrame({"a": ["s", "t", "m"], "b": ["t", "s", "n"]})
    st = {"antisymmetry": {"antisymmetric": True, "pair": ["a", "b"]}}
    assert D.noise_floor(df2, np.array([1, 1, 0]), st)["forced_errors"] == 1
    assert D.noise_floor(df2, np.array([1, 0, 0]), st)["forced_errors"] == 0
    assert D.noise_floor(df2, np.array([1, 1, 0]))["forced_errors"] == 0   # without the structure: distinct rows


# ----------------------------------------------------------------------------- diagnostics: end to end

def _run_dir(tmp_path, n=600, k=2):
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    (run / "sealed").mkdir()
    def frame(m):
        d = pd.DataFrame({"x1": RNG.normal(size=m), "x2": RNG.normal(size=m), "c": RNG.choice(["a", "b", "z"], m)})
        return d
    tr = frame(n)
    s = tr["x1"] + tr["x2"] + (tr["c"] == "a") * 0.5 + RNG.normal(0, 0.7, n)
    tr[TARGET_COL] = (s > 0).astype(int) if k == 2 else np.digitize(s, [-0.7, 0.7])
    tr.to_parquet(run / "data" / "train.parquet")
    frame(80).to_parquet(run / "sealed" / "test_X.parquet")
    spec = TaskSpec(task_dir=str(tmp_path), modality="tabular", target="y", classes=list(range(k)), metric="accuracy",
                    feature_cols=["x1", "x2", "c"], text_cols=[], image_col=None, id_col=None, has_val=False,
                    n_rows={"train": n})
    (run / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    (run / "structure.json").write_text(json.dumps({"parallel": [], "entities": {"candidates": []}}), encoding="utf-8")
    F.save(F.make_folds(tr[TARGET_COL].to_numpy(), {"entities": {"candidates": []}}), run)
    return run, spec, tr


def test_diagnose_experiment_end_to_end_with_learning_curve(tmp_path):
    run, spec, tr = _run_dir(tmp_path)
    res = run_experiment(run, "lin", {"family": "linear", "name": "lin"}, timeout_s=300)
    assert res["status"] == "ok"
    d = D.diagnose_experiment(run, "lin", learning=True)
    plan = F.load(run)
    assert d["rows"] == int((~plan.holdout_mask).sum())               # the holdout is never looked at
    assert abs(d["score"] - res["cv"]["mean"]) < 0.02
    lc = d["learning"]
    assert [p["frac"] for p in lc["points"]] == [0.25, 0.5, 1.0] and "train_valid_gap" in lc
    assert "train_to_valid" in d["gaps"]
    assert (run / "exps" / "lin" / "diagnostics.json").exists()
    text = D.digest(d)
    assert "Per class" in text and "Noise floor" in text and "Learning curve" in text


# ----------------------------------------------------------------------------- stacker

def test_member_logits_shapes():
    p2 = np.array([[0.2, 0.8], [1.0, 0.0]])
    z = S.member_logits(p2)
    assert z.shape == (2, 1) and np.isclose(z[0, 0], np.log(4)) and np.isfinite(z).all()
    p3 = np.array([[0.2, 0.3, 0.5]])
    z3 = S.member_logits(p3)
    assert z3.shape == (1, 3) and np.isclose(z3.sum(), 0)


def _members(n=2000, k=2):
    """Two members that each see half the signal (complementary) + a near-copy of the first."""
    u, v = RNG.normal(size=n), RNG.normal(size=n)
    y = ((u + v + RNG.normal(0, 0.3, n)) > 0).astype(int)
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    pa, pb = sig(1.5 * u), sig(1.5 * v)
    pc = sig(1.5 * u + RNG.normal(0, 0.01, n))
    plan = _plan(y)
    def mem(name, p):
        prob = np.column_stack([1 - p, p])
        oof = np.full_like(prob, np.nan)
        scores = []
        for _, va in plan.splits():
            oof[va] = prob[va]
            scores.append(ACC(y[va], prob[va]))
        return {"name": name, "oof": oof, "fold_scores": scores}
    return y, plan, [mem("a", pa), mem("b", pb), mem("a_copy", pc)]


def test_stack_drops_near_copies_and_beats_each_member():
    y, plan, members = _members()
    st = S.build_stack(members, y, plan, ACC)
    assert set(st["kept"]) == {"a", "b"} or set(st["kept"]) == {"a_copy", "b"}
    assert st["dropped"][0]["corr"] > 0.98
    best = max(np.mean(m["fold_scores"]) for m in members)
    assert st["cv"]["mean"] > best + 0.05
    assert st["keep"] and st["gate"]["accept"] and st["gate"]["incumbent"] in {"a", "a_copy"}
    assert "test_proba" not in st                                    # test predicted after the lock (packager)
    assert np.isnan(st["cv"]["oof"][plan.holdout_mask]).all()         # holdout untouched


def test_stack_rejected_when_no_gain_or_too_few_members():
    y, plan, members = _members()
    a, copy = members[0], members[2]
    st = S.build_stack([a, copy], y, plan, ACC)
    assert not st["keep"] and "fewer than two" in st["reason"] and "cv" not in st
    noise = {"name": "noise", "oof": np.where(np.isnan(a["oof"]), np.nan, 0.5 + RNG.normal(0, 0.01, a["oof"].shape)),
             "fold_scores": [0.5] * len(a["fold_scores"])}
    st2 = S.build_stack([a, noise], y, plan, ACC)
    assert not st2["keep"] and st2["gate"]["incumbent"] == "a"


def test_stack_refuses_unpaired_members():
    y, plan, members = _members()
    bad = dict(members[1], fold_scores=members[1]["fold_scores"][:3])
    with pytest.raises(ValueError, match="fold plan"):
        S.build_stack([members[0], bad], y, plan, ACC)


def test_stack_multiclass():
    n = 1500
    u = RNG.normal(size=(n, 3))
    y = u.argmax(1)
    plan = _plan(y)
    def soft(z):
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    ma = soft(2 * (u + RNG.normal(0, 0.8, u.shape)))
    mb = soft(2 * (u + RNG.normal(0, 0.8, u.shape)))
    def mem(name, p):
        oof = np.full_like(p, np.nan)
        sc = []
        for _, va in plan.splits():
            oof[va] = p[va]; sc.append(ACC(y[va], p[va]))
        return {"name": name, "oof": oof, "fold_scores": sc}
    st = S.build_stack([mem("a", ma), mem("b", mb)], y, plan, ACC)
    assert len(st["kept"]) == 2 and np.array(st["weights"]).shape == (3, 6)
    assert st["cv"]["mean"] > max(np.mean(mem("a", ma)["fold_scores"]), np.mean(mem("b", mb)["fold_scores"]))


def test_stack_experiment_writes_a_packageable_model(tmp_path):
    run, spec, tr = _run_dir(tmp_path)
    for eid, cfg in [("lin", {"family": "linear"}), ("gb", {"family": "gbdt", "n_estimators": 60})]:
        assert run_experiment(run, eid, cfg, timeout_s=300)["status"] == "ok"
    cfg = {"family": "stack", "members": ["lin", "gb"], "C": 1.0, "drop_corr_above": 0.98}
    a = M.admit(cfg, spec, run_dir=run, switches={"stack": True}, hw={"cuda": False, "vram_guard_gb": 0,
                                                                    "ram_total_gb": 16, "families": {}})
    res = run_experiment(run, "stk", a.runner)
    assert res["status"] == "ok", res.get("error")
    exp = run / "exps" / "stk"
    for f in ("cv.json", "oof.npy", "model.pkl", "result.json"):
        assert (exp / f).exists(), f
    assert not (exp / "test_pred.npy").exists()   # the test set is predicted after the lock, by the packager
    cv = json.loads((exp / "cv.json").read_text(encoding="utf-8"))
    assert len(cv["fold_scores"]) == 5 and "gate" in cv["stack"] and isinstance(cv["keep"], bool)
    with open(exp / "model.pkl", "rb") as fh:
        bundle = pickle.load(fh)
    test = pd.read_parquet(run / "sealed" / "test_X.parquet")
    # s81: members are stored by reference (no copies of their fitted models) and resolved for prediction
    assert bundle["model"].members is None and bundle["model"].names
    with pytest.raises(RuntimeError, match="references"):
        bundle["model"].predict_proba(test[spec.feature_cols])
    p = S.resolve(bundle["model"], run).predict_proba(test[spec.feature_cols])
    assert p.shape == (len(test), 2) and np.allclose(p.sum(1), 1.0)
    # a stack of stacks resolves recursively; its file stays small (no member models inside)
    if res["cv"]["keep"]:
        res2 = run_experiment(run, "stk3", {"family": "stack", "members": ["stk", "lin"], "C": 1.0,
                                            "drop_corr_above": 0.999999})
        if res2["status"] == "ok" and (run / "exps" / "stk3" / "model.pkl").exists():
            with open(run / "exps" / "stk3" / "model.pkl", "rb") as fh:
                b3 = pickle.load(fh)
            p3 = S.resolve(b3["model"], run).predict_proba(test[spec.feature_cols])
            assert p3.shape == (len(test), 2)
    assert (exp / "model.pkl").stat().st_size < (run / "exps" / "gb" / "model.pkl").stat().st_size
    # packaging writes the resolved stack: the solution predicts on its own
    from superagent.package import package
    (run / "manifest.json").write_text(json.dumps({"test_rows": len(test)}), encoding="utf-8")
    out = package(run, "stk")
    sol = pd.read_csv(run / "final" / "predictions.csv")
    assert len(sol) == len(test) and out
    with open(run / "final" / "solution" / "model" / "model.pkl", "rb") as fh:
        assert pickle.load(fh)["model"].members is not None
    # a missing member is rejected by the menu, and a failing stack is recorded, not raised
    with pytest.raises(M.MenuRejected, match="without a finished experiment"):
        M.admit({"family": "stack", "members": ["lin", "nope"]}, spec, run_dir=run, switches={"stack": True},
                hw={"cuda": False, "vram_guard_gb": 0, "ram_total_gb": 16, "families": {}})
    bad = run_experiment(run, "stk2", {"family": "stack", "members": ["lin", "nope"]})
    assert bad["status"] == "failed:error" and (run / "exps" / "stk2" / "error.json").exists()


# ----------------------------------------------------------------------------- hand-feature pair runner

def test_text_stats_values():
    z = P.text_stats(pd.Series(["Hello WORLD 42?!", None]))
    row = dict(zip(P.TEXT_STATS, z[0]))
    assert row["chars"] == 16 and row["words"] == 3 and row["caps_words"] == 1 and row["number_tokens"] == 1
    assert row["q_marks"] == 1 and row["excl_marks"] == 1 and row["digits"] == 2
    assert z.shape == (2, len(P.TEXT_STATS)) and (z[1] == 0).all()


@pytest.mark.parametrize("base", [{"family": "linear"}, {"family": "gbdt", "n_estimators": 60}])
def test_pairwise_stats_difference_antisymmetric_and_learns(base):
    n = 600
    A = [" ".join(["w"] * int(k)) + "!" * int(e) for k, e in zip(RNG.integers(2, 12, n), RNG.integers(0, 3, n))]
    B = [" ".join(["w"] * int(k)) + "!" * int(e) for k, e in zip(RNG.integers(2, 12, n), RNG.integers(0, 3, n))]
    X = pd.DataFrame({"a": A, "b": B})
    y = np.array([int(a.count("!") > b.count("!")) for a, b in zip(A, B)])
    spec = _spec(["a", "b"], text=["a", "b"])
    m = P.build({"family": "pairwise", "mode": "difference", "a": "a", "b": "b", "text_repr": "stats",
                 "base": base}, spec).fit(X, y)
    p = m.predict_proba(X)
    assert np.allclose(p[:, 1], 1 - m.predict_proba(X.rename(columns={"a": "b", "b": "a"}))[:, 1], atol=1e-12)
    assert (p.argmax(1) == y).mean() > 0.8
    assert np.allclose(pickle.loads(pickle.dumps(m)).predict_proba(X.head(5)), p[:5])


def test_pairwise_stats_refusals_and_menu():
    spec = _spec(["a", "b", "n1", "n2"], text=["a", "b"])
    with pytest.raises(ValueError, match="base linear or gbdt"):
        P.build({"family": "pairwise", "a": "a", "b": "b", "text_repr": "stats", "base": {"family": "tfidf_linear"}}, spec)
    with pytest.raises(ValueError, match="two text columns"):
        P.build({"family": "pairwise", "a": "n1", "b": "n2", "text_repr": "stats", "base": {"family": "linear"}}, spec)
    hw = {"cuda": False, "vram_guard_gb": 0, "ram_total_gb": 16, "families": {}}
    a = M.admit({"family": "pairwise", "a": "a", "b": "b", "text_repr": "stats", "base": {"family": "gbdt"}}, spec,
                hw=hw, switches={"pairwise": True, "gbdt": True})
    assert a.runner["text_repr"] == "stats" and a.runner["base"]["family"] == "gbdt"
    with pytest.raises(M.MenuRejected, match="text_repr stats needs two text columns"):
        M.admit({"family": "pairwise", "a": "n1", "b": "n2", "text_repr": "stats", "base": {"family": "linear"}},
                spec, hw=hw, switches={"pairwise": True, "linear": True})
    w = M.admit({"family": "tfidf_linear", "word_ngrams": None}, spec, hw=hw, switches={"tfidf_linear": True})
    assert w.runner["word_ngrams"] is None
    cv = cross_validate(w.runner, spec, pd.DataFrame({"a": ["x y"] * 20 + ["z q"] * 20, "b": ["k"] * 40,
                                                      "n1": 0, "n2": 0, TARGET_COL: [0] * 20 + [1] * 20}),
                        None, _plan(np.array([0] * 20 + [1] * 20)), ACC)
    assert cv["mean"] > 0.9


def test_disk_full_detection_and_prune_keeps_candidates_and_members(tmp_path):
    """s81: on ENOSPC the run frees model files selection cannot pick, keeping candidates and their members."""
    import errno
    from superagent.cli import _disk_full, prune_models
    assert _disk_full(OSError(errno.ENOSPC, "No space left on device"))
    try:
        try:
            raise OSError(errno.ENOSPC, "No space left on device")
        except OSError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as e:
        assert _disk_full(e)
    assert not _disk_full(OSError(errno.ENOENT, "missing"))
    run = tmp_path / "run"
    for e, cfg in [("floor", {"family": "linear"}), ("a", {"family": "gbdt"}), ("b", {"family": "gbdt"}),
                   ("s1", {"family": "stack", "members": ["a", "floor"]}),
                   ("s2", {"family": "stack", "members": ["s1", "b"]}), ("junk", {"family": "stack"})]:
        d = run / "exps" / e
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (d / "result.json").write_text(json.dumps({"status": "ok", "config": cfg}), encoding="utf-8")
        (d / "cv.json").write_text(json.dumps({"fold_scores": [0.5], "mean": 0.5, "se": 0.0}), encoding="utf-8")
        (d / "model.pkl").write_bytes(b"x" * 100)
    hyp = [{"id": "h1", "exp_id": "s2", "status": "confirmed"}, {"id": "h2", "exp_id": "junk", "status": "refuted"}]
    (run / "hypotheses.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hyp), encoding="utf-8")
    assert prune_models(run, "floor") == 100
    left = sorted(p.parent.name for p in (run / "exps").glob("*/model.pkl"))
    assert left == ["a", "b", "floor", "s1", "s2"]
