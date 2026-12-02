"""Copy the evidence of a finished final run into the repo's `results/<task>/` (text logs only, no binaries).

Usage: python scripts/collect_final_results.py <raw_final_dir> <run_name> <task_name> [--out results]

<raw_final_dir> is the folder the final chain wrote (on the 4090: ~/sa/final; the local mirror:
D:/Superagent/final_runs_v1.0/final). It holds runs/<run_name>/, runs/ledgers/<task_id>/, <run_name>.log,
<run_name>_costs.txt, <run_name>_verify.txt and k4/<run_name>_*.json.

Copied: every text/json/log file of the run folder (hypotheses, experiments, planner rounds and prompts, selection,
per-experiment config/cv/result/log), the task's LLM ledger (llm_calls.jsonl + cached request/response JSON), the
chain logs, costs, verify and K4 recount. Left out: binary artefacts (*.pkl, *.npy, weights, parquet), `cache/`,
`sealed/`, `data/` (the run's private copies of the task data). The packaged solution is copied whole when every
file is < 90 MB (GitHub limit 100 MB); otherwise its `model/` is listed in `MODEL_WEIGHTS.md` with the SHA-256
from final/hashes.json instead.
"""
import argparse
import json
import shutil
from pathlib import Path

SKIP_DIRS = {"cache", "sealed", "data", "__pycache__"}
SKIP_EXT = {".pkl", ".npy", ".npz", ".bin", ".safetensors", ".pt", ".pth", ".joblib", ".cbm", ".onnx",
            ".parquet", ".lock", ".pyc"}
MAX_BYTES = 90 * 1024 * 1024


def copy_text_tree(src: Path, dst: Path) -> int:
    n = 0
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if not f.is_file() or SKIP_DIRS & set(rel.parts[:-1]) or f.suffix.lower() in SKIP_EXT:
            continue
        if rel.parts[0] == "final":
            continue  # handled separately
        t = dst / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
        n += 1
    return n


def copy_final(src_final: Path, dst: Path) -> str:
    sol = src_final / "solution"
    files = [f for f in sol.rglob("*") if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc"]
    big = [f for f in files if f.stat().st_size >= MAX_BYTES]
    for name in ("predictions.csv", "run_report.md", "hashes.json"):
        if (src_final / name).exists():
            shutil.copy2(src_final / name, dst / name)
    for f in files:
        rel = f.relative_to(src_final)
        if big and rel.parts[1] == "model":
            continue
        t = dst / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
    if not big:
        return "solution copied whole (model included)"
    hashes = json.loads((src_final / "hashes.json").read_text(encoding="utf-8"))
    model = sorted(f for f in files if f.relative_to(src_final).parts[1] == "model")
    total = sum(f.stat().st_size for f in model)
    lines = ["# Model weights not in git",
             "",
             f"`solution/model/` of this run is {total / 1e9:.2f} GB ({len(model)} files, the largest "
             f"{max(f.stat().st_size for f in model) / 1e9:.2f} GB), above GitHub's 100 MB file limit, so it is kept "
             "outside the repository (the full run folder is archived by the team; `predict.py` expects it at "
             "`solution/model/`). `superagent verify` and `scripts/score_test.py` check these SHA-256 values.",
             "",
             "| file | bytes | sha256 |", "|---|---:|---|"]
    for f in model:
        k = f.relative_to(src_final).as_posix()
        lines.append(f"| `{k}` | {f.stat().st_size:,} | `{hashes.get(k, '?')}` |")
    (dst / "solution" / "MODEL_WEIGHTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"solution copied without model/ ({total / 1e9:.2f} GB, listed in solution/MODEL_WEIGHTS.md)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("run_name")
    ap.add_argument("task_name")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    a = ap.parse_args()

    run = a.raw / "runs" / a.run_name
    dst = a.out / a.task_name
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "logs").mkdir(parents=True)

    print("final:", copy_final(run / "final", dst))
    if (run / "test_metrics.json").exists():  # written once by scripts/score_test.py after the lock
        shutil.copy2(run / "test_metrics.json", dst / "test_metrics.json")
        print("test_metrics.json copied")
    print("run logs:", copy_text_tree(run, dst / "logs" / "run_dir"), "files")

    for led in sorted((a.raw / "runs" / "ledgers").glob("*/task.json")):
        info = json.loads(led.read_text(encoding="utf-8"))
        if any(Path(p).name == a.task_name for p in info.get("task_folders", [])):
            ldst = dst / "logs" / "ledger"
            ldst.mkdir(parents=True)
            shutil.copy2(led, ldst / "task.json")
            shutil.copy2(led.parent / "llm_calls.jsonl", ldst / "llm_calls.jsonl")
            shutil.copytree(led.parent / "cache", ldst / "cache")
            print("ledger:", info["task_id"])
    for src, name in [(f"{a.run_name}.log", "run.log"), (f"{a.run_name}_costs.txt", "costs.txt"),
                      (f"{a.run_name}_verify.txt", "verify.txt")]:
        if (a.raw / src).exists():
            shutil.copy2(a.raw / src, dst / "logs" / name)
    for k in sorted((a.raw / "k4").glob(f"{a.run_name}_*.json")):
        (dst / "logs" / "k4_recount").mkdir(exist_ok=True)
        shutil.copy2(k, dst / "logs" / "k4_recount" / k.name.replace(f"{a.run_name}_", ""))
    size = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
    print(f"-> {dst} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
