# TA email draft (session 74, 2026-11-25): is Qwen3-Embedding allowed?

Status: **DRAFT, not sent.** The user sends it. Record the TA's answer in `PLAN.md` "Open questions" (S74 item) and here.

To: (TA, Chengwei; same address as the 2026-11-19 thread)
Subject: AIAA 3102 Final Project - is Qwen3-Embedding covered by the pretrained-encoder ruling?

---

Dear Chengwei,

Thank you for your earlier answers on pretrained encoders and cost accounting. We have one follow-up question about which rule covers a specific model.

Our SuperAgent uses frozen and fine-tuned general-purpose text encoders for downstream classification, under your ruling that encoders such as BGE, DeBERTa, DINOv2 and CLIP are allowed. One of the encoders in our registry is Qwen3-Embedding-0.6B, the open-weight model from the Qwen team, released in 2025 and run locally. We are also considering the larger Qwen3-Embedding-4B.

Because it is a Qwen model, we are not sure which rule applies:

1. Is Qwen3-Embedding (0.6B / 4B, open weights, run locally) treated like the other general-purpose pretrained encoders, so it may be used with no token cost, the same as BGE?
2. Or does it fall under the rule "Qwen or DeepSeek models officially released on or before October 21, 2026, with official standard API pricing"? If so, is it allowed even though the open-weight version has no official standalone API price of its own? And which price should we charge locally embedded tokens at (for example, Alibaba Cloud's text-embedding-v4)?
3. To confirm: are larger non-Qwen general-purpose encoders (for example, bge-large-en-v1.5 or e5-large-v2, around 335M parameters) covered by your encoder ruling?

We freeze our submission on November 30, so an answer before then would help us a great deal. If Qwen3-Embedding is not allowed, we will remove it from the system before the freeze.

Best regards,
[Name], on behalf of [group]
