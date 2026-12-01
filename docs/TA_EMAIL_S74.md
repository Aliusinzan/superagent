# TA email draft (session 74, 2026-11-25): Qwen3-Embedding eligibility + cost-ledger questions (K4)

Status: **SENT; TA (Chengwei) answered 2026-11-25 (below).** Original status: DRAFT, not sent. The user sends it. Record the TA's answers in `PLAN.md` "Open questions" (S74 PRIORITY item) and here.
Part B rebuilds the K4 questions from the repo record (the session 70 draft was given in chat only and was never saved); the user checks that it matches what they meant to ask.

To: (TA, Chengwei; same address as the 2026-11-19 thread)
Subject: AIAA 3102 Final Project - two questions: Qwen3-Embedding eligibility and cost-ledger accounting

---

Dear Chengwei,

Thank you for your earlier answers on pretrained encoders and cost accounting. We have two follow-up questions before our submission freeze on November 30.

**A. Is Qwen3-Embedding allowed, and under which rule?**

Our SuperAgent uses frozen and fine-tuned general-purpose text encoders for downstream classification, under your ruling that encoders such as BGE, DeBERTa, DINOv2 and CLIP are allowed. One of the encoders in our registry is Qwen3-Embedding-0.6B, the open-weight model from the Qwen team, released in 2025 and run locally. We are also considering the larger Qwen3-Embedding-4B. Because it is a Qwen model, we are not sure which rule applies:

1. Is Qwen3-Embedding (0.6B / 4B, open weights, run locally) treated like the other general-purpose pretrained encoders, so it may be used with no token cost, the same as BGE?
2. Or does it fall under the rule "Qwen or DeepSeek models officially released on or before October 21, 2026, with official standard API pricing"? If so, is it allowed even though the open-weight version has no official standalone API price of its own? And which price should we charge locally embedded tokens at (for example, Alibaba Cloud's text-embedding-v4)?
3. To confirm: are larger non-Qwen general-purpose encoders (for example, bge-large-en-v1.5 or e5-large-v2, around 335M parameters) covered by your encoder ruling?

If Qwen3-Embedding is not allowed, we will remove it from the system before the freeze.

**B. Cost ledger: which token counts are authoritative?**

We call DeepSeek models through the HKUST(GZ) AIGC platform. For every call our ledger records the model, the input and output token counts reported in the API response, the official price as of October 21, 2026 (DeepSeek off-peak, as you confirmed), and the resulting cost. The platform bills us at its own lower price, so the money totals naturally differ from official-price costs.

4. Are the token counts reported in each API response the accepted basis for the RMB 20 budget, or must our ledger also match the token totals on the platform's usage page? If a match is expected, what tolerance is acceptable (we check for within 5%)?
5. If the platform's usage page does not give per-call or per-run totals we can compare against, is an offline recount with the model's official tokenizer acceptable as a cross-check?
6. Some early development calls were logged at the standard DeepSeek price, before we switched to the off-peak price. In our report we recompute every call's cost from its token counts at the current off-peak price, and keep the originally recorded figure alongside it. Is this restatement acceptable? (All of these calls are development runs, which do not count toward any task's RMB 20.)

An answer before November 30 would help us a great deal.

Best regards,
[Name], on behalf of [group]


---

## TA answer (Chengwei, received 2026-11-25)

- **Deadline:** submission deadline December 3, 2026, 23:59 Beijing time; the submitted SuperAgent version is frozen then.
- **Q1-3 (encoders): allowed.** Qwen3-Embedding-0.6B and 4B are allowed as locally run general-purpose encoders for downstream classification, under the same encoder ruling (TA Q1). Local use does **not** count toward the RMB 20 budget; no official API price or substitute rate needed. The ruling also covers bge-large-en-v1.5 and e5-large-v2.
- **Q4 (token counts): open.** TA asks us to explain in more detail how API-reported counts might differ from the platform usage page; their understanding is they should be consistent on the same calls and basis. Reply drafted (session 75, in chat): no observed discrepancy; concerns were the page's per-day/per-model aggregation, the cache-hit/miss split, and failed calls without usage. Send after the K4 comparison.
- **Q5 (offline cross-check): yes**, the model's official tokenizer may be used if the platform gives no per-call or per-run totals.
- **Q6 (restatement): yes**, development-call costs may be recalculated at the official DeepSeek off-peak prices as of 2026-10-21, keeping the originally recorded amounts alongside.

- **s91 (2026-12-01): K4 done by the Q5 route** (team cannot access the platform usage page): official DeepSeek tokenizer recount of all 1345 calls of 2026-12-01 agrees with the API-reported usage within 0.13 % (total input -0.07 %, output +0.02 %); `runs/k4_s91/README.md`. Q4 reply can now state: API-reported counts are the ledger basis; independently recounted with the official tokenizer, no discrepancy beyond chat-template tokens.
