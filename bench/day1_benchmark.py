"""Day-1 hardware benchmark (module 1.1).

Writes `bench/hardware.json` (read by `superagent.menu`'s hardware guard and time estimates) and a copy
`bench/hardware_<machine>.json` that is committed, so the report can say where each result came from.

Measures: GPU name, total / free / usable VRAM (probed by allocating 128 MB blocks until out of memory),
RAM, CPU threads, and one timed fit per family on synthetic data. Each family records `seconds` and the
`units` of work it did, so later estimates scale as seconds_per_unit * units (units defined per family
in `superagent.menu.work_units`).

    python bench/day1_benchmark.py --machine main
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MARGIN_GB = 1.5
BLOCK_MB = 128


def probe_vram() -> dict:
    try:
        import torch
    except ImportError:
        return {"cuda": False}
    if not torch.cuda.is_available():
        return {"cuda": False}
    free, total = torch.cuda.mem_get_info()
    blocks, n = [], 0
    try:
        while n * BLOCK_MB < total / 2**20:
            blocks.append(torch.empty(BLOCK_MB * 2**20, dtype=torch.uint8, device="cuda"))
            n += 1
    except torch.OutOfMemoryError:
        pass
    # Windows (WDDM) lets allocations spill into shared system memory, so the probe can pass the card's
    # size; usable = the smaller of the probe and the free memory the driver reports.
    probed = n * BLOCK_MB / 1024
    usable = min(probed, free / 2**30)
    del blocks
    torch.cuda.empty_cache()
    return {"cuda": True, "gpu_name": torch.cuda.get_device_name(0), "vram_total_gb": round(total / 2**30, 2),
            "vram_free_gb": round(free / 2**30, 2), "vram_probed_gb": round(probed, 2),
            "vram_usable_gb": round(usable, 2),
            "vram_guard_gb": round(max(0.0, usable - MARGIN_GB), 2), "torch": torch.__version__,
            "cuda_version": torch.version.cuda}


def _timed(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def _tab_data(rows=20_000, feats=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, feats)).astype("float32")
    y = (X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + rng.normal(scale=0.5, size=rows) > 0).astype(int)
    return X, y


def bench_families(quick: bool = False) -> dict:
    out: dict[str, dict] = {}
    rows, feats, trees = (5_000, 20, 50) if quick else (20_000, 40, 200)
    X, y = _tab_data(rows, feats)

    def rec(name, units, fn, **extra):
        try:
            s = _timed(fn)
            out[name] = {"seconds": round(s, 3), "units": units, "sec_per_unit": s / units, **extra}
        except Exception as e:  # a missing backend is recorded, not fatal
            out[name] = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(f"[bench] {name}: {out[name]}", flush=True)

    import lightgbm as lgb
    rec("gbdt_lightgbm", rows * feats * trees,
        lambda: lgb.LGBMClassifier(n_estimators=trees, verbose=-1, n_jobs=-1).fit(X, y),
        rows=rows, feats=feats, trees=trees)

    import torch
    cuda = torch.cuda.is_available()
    import xgboost as xgb
    rec("gbdt_xgboost", rows * feats * trees,
        lambda: xgb.XGBClassifier(n_estimators=trees, tree_method="hist", device="cuda" if cuda else "cpu",
                                  max_depth=6).fit(X, y), device="cuda" if cuda else "cpu")

    from catboost import CatBoostClassifier
    rec("gbdt_catboost", rows * feats * trees,
        lambda: CatBoostClassifier(iterations=trees, depth=6, verbose=0, thread_count=-1, allow_writing_files=False).fit(X, y), device="cpu")

    from sklearn.linear_model import LogisticRegression
    rec("linear", rows * feats, lambda: LogisticRegression(max_iter=1000).fit(X, y))

    # text: synthetic documents of ~80 characters from a 2,000-word vocabulary
    rng = np.random.default_rng(1)
    vocab = np.array([f"w{i}" for i in range(2000)])
    docs = [" ".join(rng.choice(vocab, 15)) for _ in range(rows // 2)]
    ty = rng.integers(0, 2, len(docs))
    chars = sum(len(d) for d in docs)

    def tfidf():
        from superagent.pipelines import _tfidf_union
        Z = _tfidf_union().fit_transform(docs)
        LogisticRegression(C=4.0, max_iter=2000).fit(Z, ty)
    rec("tfidf_linear", chars, tfidf, docs=len(docs))

    # image: the from-scratch CNN on random images at the reference config
    if cuda:
        rec_cnn(out, quick)
    return out


REF_CNN = {"size": 96, "width": 32, "batch_size": 64}


def rec_cnn(out: dict, quick: bool) -> None:
    import torch
    import torch.nn.functional as F
    from superagent.pipelines import _small_cnn
    n, epochs = (512, 1) if quick else (2048, 3)
    s, w, bs = REF_CNN["size"], REF_CNN["width"], REF_CNN["batch_size"]
    try:
        torch.manual_seed(0)
        net = _small_cnn(4, w, 0.3).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        xs = torch.randn(n, 3, s, s, device="cuda")
        ys = torch.randint(0, 4, (n,), device="cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(epochs):
            for i in range(0, n, bs):
                loss = F.cross_entropy(net(xs[i:i + bs]), ys[i:i + bs])
                opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        units = n * epochs
        out["image_cnn"] = {"seconds": round(sec, 3), "units": units, "sec_per_unit": sec / units,
                            "images_per_s": round(units / sec, 1), "peak_vram_gb": round(peak, 3), "ref": REF_CNN}
        del net, opt, xs, ys
        torch.cuda.empty_cache()
    except Exception as e:
        out["image_cnn"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    print(f"[bench] image_cnn: {out['image_cnn']}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default=os.environ.get("SA_MACHINE") or socket.gethostname())
    ap.add_argument("--out", default=str(ROOT / "bench" / "hardware.json"))
    ap.add_argument("--quick", action="store_true", help="small sizes (tests)")
    a = ap.parse_args(argv)
    import psutil
    t0 = time.time()
    hw = {"machine": a.machine, "hostname": socket.gethostname(), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
          "os": platform.platform(), "python": platform.python_version(),
          "cpu": platform.processor(), "cpu_threads": os.cpu_count(),
          "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 2),
          "ram_available_gb": round(psutil.virtual_memory().available / 2**30, 2),
          "margin_gb": MARGIN_GB}
    hw.update(probe_vram())
    hw["families"] = bench_families(a.quick)
    hw["bench_minutes"] = round((time.time() - t0) / 60, 2)
    from superagent.state import atomic_write_json
    out = Path(a.out)
    atomic_write_json(out, hw)
    if not a.quick:
        atomic_write_json(out.with_name(f"hardware_{a.machine}.json"), hw)
    print(json.dumps({k: v for k, v in hw.items() if k != "families"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
