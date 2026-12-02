"""Fine-tuned pretrained encoders (work queue P4; TA Q1 2026-11-17: general-purpose pretrained encoders allowed;
fine-tuning treated as allowed by the user, 2026-11-18).

  finetune_text   a registered text encoder (encoders.REGISTRY, pooling per entry) + linear head, all weights
                  trained. Input: every text column joined ('a [SEP] b'), or a pair of columns:
                    pair_mode="cross"       one sequence, the tokenizer's text-pair input (a cross-encoder);
                                            binary target (s78e): score = g(a, b) - g(b, a) with no bias, both
                                            orders in every step, so p(a, b) = 1 - p(b, a) exactly;
                    pair_mode="difference"  shared encoder f, score = w . (f(a) - f(b)) with no bias, so swapping
                                            the sides negates the score: p(a, b) = 1 - p(b, a) exactly (binary).
  finetune_image  a registered image encoder (DINOv2: CLS + mean patch token; CLIP: projected embedding; timm:
                  pooled features) + linear head; light / standard / strong augmentation; flip test-time average.

Training (both): AdamW, linear warm-up (6% of steps), then linear decay (text) or cosine (image); mixed
precision (bf16 where the GPU has it, else fp16 with loss scaling; fp32 on CPU); gradient clipping 1.0;
epochs shrink so optimizer steps stay under `max_steps`. Early stopping on an inner split (10% of the training
rows of the fold, stratified, seeded): the inner loss is read after each epoch, the best epoch's weights are
kept, and training stops after `patience` epochs without improvement. Fewer than MIN_ROWS_INNER rows: no inner
split, all epochs.

Weights are stored as float16 numpy arrays inside the pickle (CPU, loads with or without a GPU) and loaded back
into the network right after training, so the worker's predictions, the packager's and the standalone
predict.py all use the same rounded weights. The base encoder is named by `encoder_id`, so the packager ships
its files (architecture, tokenizer); its weights are then replaced by the fine-tuned ones.
"""
from __future__ import annotations

import math

import numpy as np

MIN_ROWS_INNER = 100
INNER_FRAC = 0.10


def _proba_full_k(p: np.ndarray, k: int) -> np.ndarray:
    return p.astype(np.float64) if p.shape[1] == k else np.pad(p, ((0, 0), (0, k - p.shape[1])))


class _Finetune:
    """Shared training loop. Subclasses provide _build_net(), _prepare(X) -> data, _forward(net, data, idx,
    train) -> logits (n, K), and set self.spec, self.encoder_id and the hyper-parameters used here."""

    def _dev(self):
        import torch
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _amp(self, dev):
        """(autocast enabled, dtype, use grad scaler)."""
        import torch
        if dev.type != "cuda" or self.precision == "fp32":
            return False, torch.float32, False
        if self.precision == "bf16" and torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        return True, torch.float16, True

    def _inner_split(self, y: np.ndarray):
        n = len(y)
        if not self.early_stopping or n < MIN_ROWS_INNER:
            return np.arange(n), None
        from sklearn.model_selection import train_test_split
        counts = np.bincount(y)
        strat = y if counts[counts > 0].min() >= 2 else None
        tr, ho = train_test_split(np.arange(n), test_size=INNER_FRAC, random_state=self.seed, stratify=strat)
        return np.sort(tr), np.sort(ho)

    def _schedule(self, total: int):
        warm = max(1, int(round(0.06 * total)))

        def f(step: int) -> float:
            if step < warm:
                return (step + 1) / warm
            t = (step - warm) / max(1, total - warm)
            return max(0.0, 1.0 - t) if self.decay == "linear" else 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
        return f

    def _loss_weights(self, y: np.ndarray, k: int, dev):
        import torch
        if self.class_weight in (None, "none"):
            return None
        counts = np.bincount(y, minlength=k).astype(np.float64)
        w = len(y) / (k * np.maximum(counts, 1.0))
        return torch.tensor(w, dtype=torch.float32, device=dev)

    def _fit_loop(self, data, y: np.ndarray) -> None:
        import torch
        import torch.nn.functional as F
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        dev = self._dev()
        k = self.spec.n_classes
        net = self._build_net(dev)
        tr, ho = self._inner_split(y)
        bs = max(1, min(self.batch_size, len(tr)))
        batches = math.ceil(len(tr) / bs)
        per_epoch = max(1, batches // self.grad_accum)
        epochs = max(1, min(self.epochs, self.max_steps // per_epoch))
        total = epochs * per_epoch
        head = [p for n_, p in net.named_parameters() if n_.startswith("head.")]
        body = [p for n_, p in net.named_parameters() if not n_.startswith("head.")]
        opt = torch.optim.AdamW([{"params": body, "lr": self.lr},
                                 {"params": head, "lr": self.lr * self.head_lr_mult}], weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, self._schedule(total))
        amp_on, amp_dtype, use_scaler = self._amp(dev)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        cw = self._loss_weights(y[tr], k, dev)
        y_t = torch.from_numpy(y.astype(np.int64))
        rng = np.random.default_rng(self.seed)
        best, best_state, bad, step = math.inf, None, 0, 0
        self.history_ = []
        for ep in range(epochs):
            net.train()
            order = tr[rng.permutation(len(tr))]
            opt.zero_grad(set_to_none=True)
            for bi in range(per_epoch * self.grad_accum):
                idx = order[bi * bs:(bi + 1) * bs]
                if len(idx) == 0:
                    break
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_on):
                    logits = self._forward(net, data, idx, True)
                loss = F.cross_entropy(logits.float(), y_t[idx].to(dev), weight=cw,
                                       label_smoothing=self.label_smoothing) / self.grad_accum
                scaler.scale(loss).backward()
                if (bi + 1) % self.grad_accum == 0 or (bi + 1) * bs >= len(tr):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    if step < total:
                        sched.step()
                    step += 1
            if ho is None:
                self.history_.append({"epoch": ep + 1})
                continue
            p = self._predict_net(net, data, ho, dev)
            inner = float(-np.mean(np.log(np.clip(p[np.arange(len(ho)), y[ho]], 1e-12, None))))
            self.history_.append({"epoch": ep + 1, "inner_loss": round(inner, 6)})
            if inner < best - 1e-6:
                best, bad = inner, 0
                best_state = {n_: v.detach().to("cpu", copy=True) for n_, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.epochs_run_, self.steps_ = len(self.history_), step
        self.best_epoch_ = (int(np.argmin([h["inner_loss"] for h in self.history_])) + 1 if ho is not None
                            else self.epochs_run_)
        # store rounded weights, and predict from exactly those weights everywhere
        self.state = {n_: v.detach().cpu().to(torch.float16).numpy() if v.is_floating_point()
                      else v.detach().cpu().numpy() for n_, v in net.state_dict().items()}
        self._load_state(net)
        net.eval()
        self._net = net
        self.classes_ = np.arange(k)

    def _load_state(self, net) -> None:
        import torch
        ref = net.state_dict()
        net.load_state_dict({n_: torch.from_numpy(np.asarray(v)).to(ref[n_].dtype) for n_, v in self.state.items()})

    def _net_for_predict(self):
        if getattr(self, "_net", None) is None:
            dev = self._dev()
            net = self._build_net(dev)
            self._load_state(net)
            self._net = net.eval()
        return self._net

    def _predict_net(self, net, data, idx: np.ndarray, dev) -> np.ndarray:
        import torch
        amp_on, amp_dtype, _ = self._amp(dev)
        was = net.training
        net.eval()
        out = []
        step = max(1, 2 * self.batch_size)
        with torch.inference_mode(), torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_on):
            for s in range(0, len(idx), step):
                out.append(self._predict_batch(net, data, idx[s:s + step]).double().cpu().numpy())
        net.train(was)
        return np.concatenate(out) if out else np.zeros((0, self.spec.n_classes))

    def _predict_batch(self, net, data, idx):
        import torch
        return torch.softmax(self._forward(net, data, idx, False).float(), 1)

    def fit(self, X, y):
        self._net = None
        y = np.asarray(y, dtype=np.int64)
        self._fit_loop(self._prepare(X), y)
        return self

    def predict_proba(self, X):
        import torch
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        net = self._net_for_predict()
        dev = next(net.parameters()).device
        data = self._prepare(X)
        p = self._predict_net(net, data, np.arange(len(X)), dev)
        return _proba_full_k(p, self.spec.n_classes)

    def __getstate__(self):
        d = self.__dict__.copy()
        for k in ("_net", "_tok"):
            d[k] = None
        return d


# ----------------------------------------------------------------------------- text

def _text_net(model_id: str, k_out: int, dropout: float, dev, bias: bool = True):
    import torch.nn as nn

    from ..encoders import _load, info

    meta = info(model_id)
    tok, backbone = _load(model_id, dev, fresh=True)  # base encoder (solution copy or local hub cache)
    backbone = backbone.float().train()

    class TextNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(backbone.config.hidden_size, k_out, bias=bias)

        def embed(self, enc):
            h = self.backbone(**enc).last_hidden_state
            if meta["pool"] == "cls":
                return h[:, 0]
            if meta["pool"] == "last":
                return h[:, -1]  # left padding: the last position is every row's final token
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp(min=1.0)

        def forward(self, enc):
            return self.head(self.drop(self.embed(enc)))

    return tok, TextNet().to(dev)


class FinetuneText(_Finetune):
    def __init__(self, spec, model: str, max_len: int = 256, batch_size: int = 16, grad_accum: int = 1,
                 epochs: int = 3, lr: float = 2e-5, precision: str = "bf16", max_steps: int = 3000,
                 weight_decay: float = 0.01, head_lr_mult: float = 1.0, dropout: float = 0.1,
                 label_smoothing: float = 0.0, early_stopping: bool = True, patience: int = 2,
                 pair: list | None = None, pair_mode: str = "cross", class_weight: str | None = None,
                 seed: int = 42, device: str = "auto"):
        from ..encoders import info, max_tokens
        if info(model)["kind"] != "text":
            raise ValueError(f"finetune_text needs a text encoder; {model} is {info(model)['kind']}")
        if precision not in ("fp32", "bf16", "fp16"):
            raise ValueError(f"precision must be fp32, bf16 or fp16, got {precision!r}")
        if pair is not None:
            pair = list(pair)
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError("pair must name two different columns")
            if not set(pair) <= set(spec.text_cols):
                raise ValueError(f"finetune_text pair needs two text columns, got {pair}")
            if pair_mode not in ("cross", "difference"):
                raise ValueError(f"pair_mode must be cross or difference, got {pair_mode!r}")
            if pair_mode == "difference" and spec.n_classes != 2:
                raise ValueError("pair_mode difference needs a binary target (swapping sides flips the label)")
        elif not spec.text_cols:
            raise ValueError("finetune_text needs at least one text column")
        self.spec, self.encoder_id, self.max_len = spec, model, max_tokens(model, max_len)
        self.batch_size, self.grad_accum, self.epochs, self.lr = batch_size, grad_accum, epochs, lr
        self.precision, self.max_steps, self.weight_decay, self.head_lr_mult = precision, max_steps, weight_decay, \
            head_lr_mult
        self.dropout, self.label_smoothing, self.early_stopping, self.patience = dropout, label_smoothing, \
            early_stopping, patience
        self.pair, self.pair_mode, self.class_weight, self.seed, self.device = pair, pair_mode, class_weight, seed, \
            device
        self.decay = "linear"
        self._net = self._tok = None

    def _diff(self) -> bool:
        return self.pair is not None and self.pair_mode == "difference"

    def _sym_cross(self) -> bool:
        """Cross-encoder over a binary pair: antisymmetric score over both orders (swapping flips the label)."""
        return self.pair is not None and self.pair_mode == "cross" and self.spec.n_classes == 2

    def _build_net(self, dev):
        one = self._diff() or self._sym_cross()
        _, net = _text_net(self.encoder_id, 1 if one else self.spec.n_classes, self.dropout, dev, bias=not one)
        return net

    def _tokenizer(self):
        if self._tok is None:
            from ..encoders import tokenizer
            self._tok = tokenizer(self.encoder_id)
        return self._tok

    def _prepare(self, X):
        """Token ids per row (no padding; batches are padded on the fly)."""
        from ..encoders import info
        from . import _join_text
        tok = self._tokenizer()
        pre, cut = info(self.encoder_id).get("prefix", ""), self.max_len * 16

        def clean(s):
            return [pre + ("" if v is None else str(v))[:cut] for v in s.fillna("").tolist()]

        kw = {"truncation": True, "max_length": self.max_len}
        if self.pair is None:
            return {"one": tok(clean(_join_text(X, self.spec.text_cols)), **kw)["input_ids"]}
        a, b = clean(X[self.pair[0]]), clean(X[self.pair[1]])
        if self.pair_mode == "cross":
            if self._sym_cross():
                return {"ab": tok(a, b, **kw)["input_ids"], "ba": tok(b, a, **kw)["input_ids"]}
            return {"one": tok(a, b, **kw)["input_ids"]}
        return {"a": tok(a, **kw)["input_ids"], "b": tok(b, **kw)["input_ids"]}

    def _batch(self, ids, idx, dev):
        enc = self._tokenizer().pad({"input_ids": [ids[i] for i in idx]}, padding=True, return_tensors="pt")
        return {k: v.to(dev) for k, v in enc.items()}

    def _forward(self, net, data, idx, train):
        import torch
        dev = next(net.parameters()).device
        if "one" in data:
            return net(self._batch(data["one"], idx, dev))
        ka, kb = ("ab", "ba") if "ab" in data else ("a", "b")
        s = (net.head(net.drop(net.embed(self._batch(data[ka], idx, dev))))
             - net.head(net.drop(net.embed(self._batch(data[kb], idx, dev))))).squeeze(1)
        return torch.stack([-s / 2, s / 2], dim=1)  # softmax = sigmoid(s): antisymmetric in the sides


# ----------------------------------------------------------------------------- image

AUGMENT = ("none", "light", "standard", "strong")


def _image_net(model_id: str, k: int, dropout: float, dev):
    import torch.nn as nn

    from ..encoders import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, _load, info

    meta = info(model_id)
    base = _load(model_id, dev, fresh=True).float().train()
    if meta["loader"] == "dinov2":
        dim, norm = 2 * base.config.hidden_size, (IMAGENET_MEAN, IMAGENET_STD)
    elif meta["loader"] == "clip":
        dim, norm = base.config.projection_dim, (CLIP_MEAN, CLIP_STD)
    else:
        dim, norm = base.num_features, getattr(base, "sa_norm", (IMAGENET_MEAN, IMAGENET_STD))

    class ImageNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = base
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(dim, k)

        def forward(self, x):
            if meta["loader"] == "dinov2":
                h = self.backbone(pixel_values=x).last_hidden_state
                v = __import__("torch").cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
            elif meta["loader"] == "clip":
                v = self.backbone(pixel_values=x).image_embeds
            else:
                v = self.backbone(x)
            return self.head(self.drop(v))

    return ImageNet().to(dev), norm


class FinetuneImage(_Finetune):
    def __init__(self, spec, model: str, size: int = 224, batch_size: int = 32, grad_accum: int = 1,
                 epochs: int = 10, lr: float = 1e-4, precision: str = "bf16", max_steps: int = 3000,
                 augment: str = "standard", weight_decay: float = 0.05, head_lr_mult: float = 10.0,
                 dropout: float = 0.1, label_smoothing: float = 0.1, early_stopping: bool = True, patience: int = 3,
                 class_weight: str | None = None, seed: int = 42, device: str = "auto"):
        from ..encoders import info
        if info(model)["kind"] != "image":
            raise ValueError(f"finetune_image needs an image encoder; {model} is {info(model)['kind']}")
        if not spec.image_col:
            raise ValueError("finetune_image needs an image column")
        if augment not in AUGMENT:
            raise ValueError(f"augment must be one of {AUGMENT}, got {augment!r}")
        if precision not in ("fp32", "bf16", "fp16"):
            raise ValueError(f"precision must be fp32, bf16 or fp16, got {precision!r}")
        if info(model)["loader"] == "dinov2" and size % 14:
            raise ValueError(f"DINOv2 needs an input size divisible by 14 (patch size), got {size}")
        self.spec, self.encoder_id, self.size = spec, model, size
        self.batch_size, self.grad_accum, self.epochs, self.lr = batch_size, grad_accum, epochs, lr
        self.precision, self.max_steps, self.augment = precision, max_steps, augment
        self.weight_decay, self.head_lr_mult, self.dropout = weight_decay, head_lr_mult, dropout
        self.label_smoothing, self.early_stopping, self.patience = label_smoothing, early_stopping, patience
        self.class_weight, self.seed, self.device = class_weight, seed, device
        self.decay = "cosine"
        self._net = None

    def _build_net(self, dev):
        net, self.norm_ = _image_net(self.encoder_id, self.spec.n_classes, self.dropout, dev)
        return net

    def _prepare(self, X):
        from ..encoders import _load_image
        paths = X[self.spec.image_col].astype(str).tolist()
        out = np.zeros((len(paths), self.size, self.size, 3), np.uint8)
        for i, p in enumerate(paths):
            out[i] = _load_image(p, self.size)
        return out

    def _augment(self, x):
        """Per-sample random transforms on a (n, 3, H, W) float batch in [0, 1] (torch RNG, seeded in fit)."""
        import torch
        from torchvision.transforms import v2 as T
        if self.augment == "none":
            return x
        ops = [T.RandomHorizontalFlip()]
        if self.augment in ("standard", "strong"):
            lo = 0.6 if self.augment == "standard" else 0.35
            ops.insert(0, T.RandomResizedCrop(self.size, scale=(lo, 1.0), antialias=True))
        if self.augment == "strong":
            ops.append(T.ColorJitter(0.4, 0.4, 0.4, 0.05))
        tf = T.Compose(ops)
        return torch.stack([tf(x[i]) for i in range(x.shape[0])])

    def _tensor(self, arr, dev, train: bool):
        import torch
        x = torch.from_numpy(arr).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
        if train:
            x = self._augment(x)
        mean = torch.tensor(self.norm_[0], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(self.norm_[1], device=dev).view(1, 3, 1, 1)
        return (x - mean) / std

    def _forward(self, net, data, idx, train):
        dev = next(net.parameters()).device
        return net(self._tensor(data[idx], dev, train))

    def _predict_batch(self, net, data, idx):
        import torch
        dev = next(net.parameters()).device
        x = self._tensor(data[idx], dev, False)
        return (torch.softmax(net(x).float(), 1) + torch.softmax(net(x.flip(3)).float(), 1)) / 2
