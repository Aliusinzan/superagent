"""K4 cross-check (TA Q5): recount every sent LLM call of one day with the model's official tokenizer and
compare with the API-reported usage in the ledger. Input = DeepSeek chat format over the cached messages;
output = reply text + EOS. Usage: python k4_recount.py <day YYYY-MM-DD> <tokenizer root> <ledger files...>"""
import json
import sys
import datetime
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

day, tok_root, files = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
toks = {}


def tok(model):
    if model not in toks:
        toks[model] = Tokenizer.from_file(str(tok_root / model / "tokenizer.json"))
    return toks[model]


def render(messages):
    sys_txt = "".join(m["content"] for m in messages if m["role"] == "system")
    s = BOS + sys_txt
    for m in messages:
        if m["role"] == "user":
            s += "<｜User｜>" + m["content"]
        elif m["role"] == "assistant":
            s += "<｜Assistant｜>" + m["content"] + EOS
    return s + "<｜Assistant｜>"


def n(model, text):
    return len(tok(model).encode(text, add_special_tokens=False).ids)


agg = defaultdict(lambda: defaultdict(int))
per_call = []
for f in files:
    f = Path(f)
    for line in f.open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("status") != "ok" or d.get("replay_of") or d.get("model") == "hold":
            continue
        if datetime.datetime.fromtimestamp(d["ts"]).strftime("%Y-%m-%d") != day:
            continue
        a = agg[d["model"]]
        cp = f.parent / "cache" / f"{d['cache_key']}.json"
        if not cp.exists():
            a["no_cache"] += 1
            continue
        c = json.loads(cp.read_text(encoding="utf-8"))
        ti, to = n(d["model"], render(c["messages"])), n(d["model"], c.get("text") or "") + 1
        ri, ro = int(d.get("prompt_tokens") or 0), int(d.get("completion_tokens") or 0)
        a["calls"] += 1; a["api_in"] += ri; a["api_out"] += ro; a["tok_in"] += ti; a["tok_out"] += to
        per_call.append((ri and ti / ri, ro and to / ro))

out = {}
for m, a in agg.items():
    a = dict(a)
    a["in_diff_pct"] = round(100 * (a["tok_in"] - a["api_in"]) / a["api_in"], 2)
    a["out_diff_pct"] = round(100 * (a["tok_out"] - a["api_out"]) / a["api_out"], 2)
    out[m] = a
tot = {k: sum(a[k] for a in out.values()) for k in ("calls", "api_in", "api_out", "tok_in", "tok_out")}
tot["in_diff_pct"] = round(100 * (tot["tok_in"] - tot["api_in"]) / tot["api_in"], 2)
tot["out_diff_pct"] = round(100 * (tot["tok_out"] - tot["api_out"]) / tot["api_out"], 2)
out["TOTAL"] = tot
ratios_in = sorted(r[0] for r in per_call if r[0])
out["per_call_in_ratio_p5_p50_p95"] = [round(ratios_in[int(q * (len(ratios_in) - 1))], 4) for q in (0.05, 0.5, 0.95)]
print(json.dumps(out, indent=1))
