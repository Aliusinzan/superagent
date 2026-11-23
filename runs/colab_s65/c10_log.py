import glob
import os

for cond in ("rates",):
    base = f"/content/sa/c10/{cond}/case10"
    print("==", cond, sorted(os.listdir(base)))
    log = os.path.join(base, "run.log")
    if os.path.exists(log):
        lines = open(log, errors="replace").read().splitlines()
        keep = [ln for ln in lines if any(k in ln.lower() for k in
                ("ladder", "rung", "refus", "skip", "budget", "estimate", "left", "floor", "stop", "device", "cuda"))]
        print("\n".join(keep[-60:])[-6000:])
    print("exps:", sorted(glob.glob(base + "/run/exps/*")))
