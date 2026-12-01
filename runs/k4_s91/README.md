# K4 token cross-check, 2026-12-01 (s91)

Platform usage page not accessible to the team; per TA Q5 (2026-11-25) the cross-check is an offline recount with the
model's official tokenizer. Every sent call of 2026-12-01 (Beijing time; all on the rented 4090: s88 tail, s89, s89
heavy replay, s89b, smoke; no other machine called the API that day) recounted from its cached messages and reply
with `scripts/k4_recount.py` (DeepSeek chat format; reply + EOS).

Tokenizers (hf-mirror, deepseek-ai/<model>, main): tokenizer.json sha256
DeepSeek-V4-Pro 8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf,
DeepSeek-V4.1-Flash c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b.

Result (`k4_dec01.json`): 1345 calls; input -0.07 %, output +0.02 % vs the API-reported usage (Flash -0.13 / +0.03,
Pro -0.01 / 0.00); per-call input ratio p5/p50/p95 0.9986/0.9987/0.9999. **K4 PASS (threshold 5 %).**
1 failed Pro call returned no usage and is logged but not counted (TA cost rule).
