"""Day-1 hardware benchmark (module 1.1).

Writes `bench/hardware.json` (read by `superagent.menu`'s hardware guard and time estimates) and a copy
`bench/hardware_<machine>.json` that is committed, so the report can say where each result came from.

Measures: GPU name, total / free / usable VRAM (probed by allocating 128 MB blocks until out of memory),
RAM, CPU threads, and one timed fit per family on synthetic data. Each family records `seconds` and the
`units` of work it did, so later estimates scale as seconds_per_unit * units (units defined per family
in `superagent.menu.work_units`).

    python bench/day1_benchmark.py --machine main
    python bench/day1_benchmark.py --machine main --only embed   # re-measure the encoders, keep the rest
    python bench/day1_benchmark.py --machine main --only finetune   # fine-tuning train-step rates (P4 rest)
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

    import torch
    cuda = torch.cuda.is_available()
    bench_gbdt(out, quick, cuda)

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
    rec_embed(out, quick)  # frozen encoders (P4); CPU too
    rec_finetune(out, quick)  # fine-tuning train-step rates (P4 rest)
    return out


def _cat_data(rows: int, seed=2):
    """Four native categoricals (500, 20, 10, 5 levels) with a signal in the first two."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    levels = (500, 20, 10, 5)
    codes = [rng.integers(0, k, rows) for k in levels]
    eff = rng.normal(size=levels[0])
    y = (eff[codes[0]] + (codes[1] % 2) + rng.normal(scale=0.5, size=rows) > 0.5).astype(int)
    X = pd.DataFrame({f"c{j}": pd.Categorical([f"v{v}" for v in c], categories=[f"v{i}" for i in range(k)])
                      for j, (c, k) in enumerate(zip(codes, levels))})
    return X, y


def bench_gbdt(out: dict, quick: bool, cuda: bool) -> None:
    """Every backend x device through the real runner core (`GBDTCore`, same parameter mapping as runs).
    Time per fit is modelled as trees * (sec_per_tree + sec_per_unit * rows * numeric_cols
    + sec_per_cat_unit * rows * native_categorical_cols); three reference fits give the three rates:
    small numeric (per-tree overhead), large numeric, categorical. `first_fit_s` is the one-off cost of the
    first fit in a fresh process (imports, CUDA context), added once per experiment."""
    from superagent.pipelines import GBDTCore
    rows, feats, trees = (5_000, 20, 50) if quick else (20_000, 40, 200)
    X, y = _tab_data(rows, feats)
    Xs, ys = X[:1000, :2], y[:1000]
    cat_rows = 2_000 if quick else 10_000
    C, yc = _cat_data(cat_rows)
    combos = [("lightgbm", "cpu"), ("xgboost", "cpu"), ("catboost", "cpu")]
    combos += [("xgboost", "gpu"), ("catboost", "gpu")] if cuda else []
    for backend, device in combos:
        key = f"gbdt_{backend}" + ("_gpu" if device == "gpu" else "")
        try:
            def fit(Z, yy, n=trees):
                GBDTCore(2, backend=backend, device=device, n_estimators=n).fit(Z, yy)
            first = _timed(lambda: fit(Xs, ys, 5))
            s_small, s_big, s_cat = _timed(lambda: fit(Xs, ys)), _timed(lambda: fit(X, y)), _timed(lambda: fit(C, yc))
            c1 = max(1e-12, (s_big - s_small) / trees / (rows * feats - 2 * 1000))
            c0 = max(0.0, s_small / trees - c1 * 2 * 1000)
            c2 = max(c1, (s_cat / trees - c0) / (cat_rows * C.shape[1]))
            out[key] = {"seconds": round(s_big, 3), "units": rows * feats * trees, "sec_per_unit": c1,
                        "sec_per_tree": c0, "sec_per_cat_unit": c2, "first_fit_s": round(first, 3),
                        "small_s": round(s_small, 3), "cat_s": round(s_cat, 3), "device": device,
                        "rows": rows, "feats": feats, "trees": trees, "cat_rows": cat_rows}
        except Exception as e:  # a missing backend or device is recorded, not fatal
            out[key] = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(f"[bench] {key}: {out[key]}", flush=True)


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


REF_EMBED = {"text": ("BAAI/bge-small-en-v1.5", 128), "image": ("facebook/dinov2-small", 224)}


def rec_embed(out: dict, quick: bool) -> None:
    """Frozen-encoder inference rate (P4). Units (menu.estimate): text = rows x params_m x tokens / 128,
    image = rows x params_m x (size / 224)^2. load_s = first call (weights from disk, CUDA warm-up)."""
    import tempfile
    from PIL import Image
    from superagent import encoders as E
    rng = np.random.default_rng(3)
    n_txt, n_img = (128, 64) if quick else (1024, 512)
    words = [f"word{i}" for i in range(3000)]
    texts = [" ".join(rng.choice(words, 200)) for _ in range(n_txt)]  # > 128 tokens: every row truncated to 128
    for kind, n in (("text", n_txt), ("image", n_img)):
        model, ref = REF_EMBED[kind]
        try:
            E.enable_cache(None)
            if kind == "text":
                t0 = time.perf_counter(); E.embed_texts(model, texts[:8], max_len=ref); load = time.perf_counter() - t0
                t0 = time.perf_counter(); E.embed_texts(model, texts, max_len=ref); sec = time.perf_counter() - t0
            else:
                with tempfile.TemporaryDirectory() as d:
                    paths = []
                    for i in range(n):
                        p = Path(d) / f"{i}.png"
                        Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(p)
                        paths.append(str(p))
                    t0 = time.perf_counter(); E.embed_images(model, paths[:8], size=ref); load = time.perf_counter() - t0
                    t0 = time.perf_counter(); E.embed_images(model, paths, size=ref); sec = time.perf_counter() - t0
            units = n * E.REGISTRY[model]["params_m"]
            out[f"embed_{kind}"] = {"seconds": round(sec, 3), "units": units, "sec_per_unit": sec / units,
                                    "rows_per_s": round(n / sec, 1), "load_s": round(load, 2),
                                    "ref": {"model": model, "tokens" if kind == "text" else "size": ref}}
        except Exception as e:
            out[f"embed_{kind}"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(f"[bench] embed_{kind}: {out[f'embed_{kind}']}", flush=True)


def rec_finetune(out: dict, quick: bool) -> None:
    """Fine-tuning train-step rate (P4 rest): one epoch, no inner split, bf16 where available. Units: rows x
    params_m; text measured at 128 and at 16 tokens (menu.estimate interpolates linearly in tokens), image at
    224 px (scaled by (size / 224)^2).
    load_s = a fit on 8 rows (weights from disk, CUDA warm-up), subtracted from the timed fit."""
    import tempfile
    from types import SimpleNamespace

    import pandas as pd
    from PIL import Image
    from superagent import encoders as E
    from superagent.pipelines.finetune import FinetuneImage, FinetuneText
    rng = np.random.default_rng(4)
    n_txt, n_img = (64, 32) if quick else (1024, 256)
    words = [f"word{i}" for i in range(3000)]
    for kind, n in (("text", n_txt), ("image", n_img)):
        model, ref = REF_EMBED[kind]
        try:
            E.enable_cache(None)
            with tempfile.TemporaryDirectory() as d:
                if kind == "text":
                    spec = SimpleNamespace(text_cols=["t"], image_col=None, n_classes=2)
                    X = pd.DataFrame({"t": [" ".join(rng.choice(words, 200)) for _ in range(n)]})
                    mk = lambda: FinetuneText(spec, model, max_len=ref, batch_size=16, epochs=1,  # noqa: E731
                                              early_stopping=False)
                else:
                    spec = SimpleNamespace(text_cols=[], image_col="img", n_classes=2)
                    paths = []
                    for i in range(n):
                        q = Path(d) / f"{i}.png"
                        Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(q)
                        paths.append(str(q))
                    X = pd.DataFrame({"img": paths})
                    mk = lambda: FinetuneImage(spec, model, size=ref, batch_size=32, epochs=1,  # noqa: E731
                                               early_stopping=False)
                y = rng.integers(0, 2, n)
                mk().fit(X.iloc[:8], y[:8])  # warm-up: imports, CUDA context
                t0 = time.perf_counter(); mk().fit(X.iloc[:8], y[:8]); load = time.perf_counter() - t0
                t0 = time.perf_counter(); mk().fit(X, y); sec = max(1e-3, time.perf_counter() - t0 - load)
                if kind == "text":  # short rows: the fixed per-step cost dominates (menu interpolates in tokens)
                    m16 = FinetuneText(spec, model, max_len=16, batch_size=16, epochs=1, early_stopping=False)
                    t0 = time.perf_counter(); m16.fit(X, y); sec16 = max(1e-3, time.perf_counter() - t0 - load)
            units = n * E.REGISTRY[model]["params_m"]
            out[f"finetune_{kind}"] = {"seconds": round(sec, 3), "units": units, "sec_per_unit": sec / units,
                                       "rows_per_s": round(n / sec, 1), "load_s": round(load, 2),
                                       "ref": {"model": model, "tokens" if kind == "text" else "size": ref}}
            if kind == "text":
                out["finetune_text"].update(sec_per_unit_16=sec16 / units, rows_per_s_16=round(n / sec16, 1))
        except Exception as e:
            out[f"finetune_{kind}"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(f"[bench] finetune_{kind}: {out[f'finetune_{kind}']}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default=os.environ.get("SA_MACHINE") or socket.gethostname())
    ap.add_argument("--out", default=str(ROOT / "bench" / "hardware.json"))
    ap.add_argument("--quick", action="store_true", help="small sizes (tests)")
    ap.add_argument("--only", choices=["embed", "finetune"], help="re-measure one group and merge it into --out")
    a = ap.parse_args(argv)
    if a.only:
        from superagent.state import atomic_write_json
        out = Path(a.out)
        hw = json.loads(out.read_text(encoding="utf-8"))
        (rec_embed if a.only == "embed" else rec_finetune)(hw.setdefault("families", {}), a.quick)
        atomic_write_json(out, hw)
        if not a.quick:
            atomic_write_json(out.with_name(f"hardware_{a.machine}.json"), hw)
        return 0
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
