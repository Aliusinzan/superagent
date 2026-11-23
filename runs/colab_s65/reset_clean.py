import os
import shutil

for d in ("~/.cache/huggingface", "~/.cache/torch", "/content/sa/clone"):
    p = os.path.expanduser(d)
    shutil.rmtree(p, ignore_errors=True)
    print(d, "exists after reset:", os.path.exists(p))
for f in ("/content/sa/summary.json", "/content/sa/run.log"):
    if os.path.exists(f):
        os.remove(f)
print("HF_HOME env:", os.environ.get("HF_HOME"))
