import glob
import os

base = "/content/sa/c10/rates/case10/run"
for p in sorted(glob.glob(base + "/**/*.jsonl", recursive=True)):
    if "rounds" in p or "hypotheses" in p:
        print("==", p)
        print(open(p, errors="replace").read()[-3000:])
for p in sorted(glob.glob(base + "/**/queue.json", recursive=True)):
    print("==", p, open(p, errors="replace").read()[-1500:])
print(sorted(os.listdir(base)))
