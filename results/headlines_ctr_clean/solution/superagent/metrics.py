"""Metric registry (module 1.3).

All metrics take integer class indices `y` (0..K-1) and a probability matrix `proba` of shape (n, K).
Label metrics use argmax unless explicit predictions are given. Every entry carries
`needs_proba` and `greater_is_better`; all comparisons elsewhere read `better()` / `sign`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn import metrics as skm


class UnknownMetricError(ValueError):
    pass


@dataclass(frozen=True)
class Metric:
    name: str
    needs_proba: bool
    greater_is_better: bool
    _fn: Callable[[np.ndarray, np.ndarray, np.ndarray, int], float]

    @property
    def sign(self) -> float:
        """+1 if higher is better, -1 otherwise. Multiply a score by this to get 'higher is better'."""
        return 1.0 if self.greater_is_better else -1.0

    def __call__(self, y: np.ndarray, proba: np.ndarray, pred: np.ndarray | None = None) -> float:
        y = np.asarray(y).astype(int)
        proba = np.asarray(proba, dtype=float)
        if proba.ndim == 1:  # binary given as P(class 1)
            proba = np.column_stack([1.0 - proba, proba])
        k = proba.shape[1]
        if pred is None:
            pred = proba.argmax(axis=1)
        return float(self._fn(y, proba, np.asarray(pred).astype(int), k))

    def better(self, a: float, b: float) -> bool:
        """True if score a is strictly better than score b."""
        return (a > b) if self.greater_is_better else (a < b)


def _roc_auc(y, p, _pred, k):
    if len(np.unique(y)) < 2:
        return float("nan")
    if k == 2:
        return skm.roc_auc_score(y, p[:, 1])
    present = np.unique(y)
    if len(present) < k:  # a fold missing a class: renormalise over present classes
        sub = p[:, present]
        sub = sub / np.clip(sub.sum(axis=1, keepdims=True), 1e-12, None)
        yi = np.searchsorted(present, y)
        if len(present) == 2:
            return skm.roc_auc_score(yi, sub[:, 1])
        return skm.roc_auc_score(yi, sub, multi_class="ovr", average="macro")
    return skm.roc_auc_score(y, p, multi_class="ovr", average="macro")


def _log_loss(y, p, _pred, k):
    p = np.clip(p, 1e-15, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return skm.log_loss(y, p, labels=list(range(k)))


def _f1(avg):
    return lambda y, _p, pred, k: skm.f1_score(y, pred, average=avg, labels=list(range(k)), zero_division=0)


_REGISTRY: dict[str, Metric] = {
    m.name: m
    for m in [
        Metric("accuracy", False, True, lambda y, _p, pred, k: skm.accuracy_score(y, pred)),
        Metric("balanced_accuracy", False, True, lambda y, _p, pred, k: skm.balanced_accuracy_score(y, pred)),
        Metric("f1", False, True, lambda y, _p, pred, k: skm.f1_score(y, pred, pos_label=1, zero_division=0)
               if k == 2 else skm.f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0)),
        Metric("f1_macro", False, True, _f1("macro")),
        Metric("f1_micro", False, True, _f1("micro")),
        Metric("f1_weighted", False, True, _f1("weighted")),
        Metric("roc_auc", True, True, _roc_auc),
        Metric("log_loss", True, False, _log_loss),
        Metric("mcc", False, True, lambda y, _p, pred, k: skm.matthews_corrcoef(y, pred)),
        Metric("cohen_kappa", False, True, lambda y, _p, pred, k: skm.cohen_kappa_score(y, pred)),
        Metric("quadratic_kappa", False, True,
               lambda y, _p, pred, k: skm.cohen_kappa_score(y, pred, weights="quadratic")),
    ]
}

# Phrases found in task descriptions -> registry name. Longest phrases are matched first.
_ALIASES: dict[str, str] = {
    "accuracy": "accuracy", "acc": "accuracy", "classification accuracy": "accuracy",
    "balanced accuracy": "balanced_accuracy", "balanced_accuracy": "balanced_accuracy",
    "f1": "f1", "f1 score": "f1", "f1-score": "f1",
    "macro f1": "f1_macro", "macro-f1": "f1_macro", "f1 macro": "f1_macro", "f1_macro": "f1_macro", "macro-averaged f1": "f1_macro",
    "micro f1": "f1_micro", "micro-f1": "f1_micro", "f1_micro": "f1_micro",
    "weighted f1": "f1_weighted", "weighted-f1": "f1_weighted", "f1_weighted": "f1_weighted",
    "roc auc": "roc_auc", "roc-auc": "roc_auc", "auc": "roc_auc", "auroc": "roc_auc", "roc_auc": "roc_auc", "area under the roc curve": "roc_auc",
    "log loss": "log_loss", "logloss": "log_loss", "log_loss": "log_loss", "cross-entropy": "log_loss", "cross entropy": "log_loss",
    "mcc": "mcc", "matthews correlation coefficient": "mcc", "matthews correlation": "mcc",
    "cohen's kappa": "cohen_kappa", "cohen kappa": "cohen_kappa", "kappa": "cohen_kappa", "cohen_kappa": "cohen_kappa",
    "quadratic weighted kappa": "quadratic_kappa", "qwk": "quadratic_kappa", "quadratic kappa": "quadratic_kappa",
}
# "macro F1 score": without these, "f1 score" (as long as "macro f1") could be matched first and win (fault case 5).
_ALIASES.update({f"{a}{s}": n for a, n in list(_ALIASES.items())
                 if n in ("f1_macro", "f1_micro", "f1_weighted") and a.endswith("f1") for s in (" score", "-score")})


def get_metric(name: str) -> Metric:
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _REGISTRY:
        raise UnknownMetricError(
            f"Unknown metric {name!r}. Known: {sorted(_REGISTRY)}. "
            "The run stops here (minute 0) rather than optimising the wrong objective."
        )
    return _REGISTRY[key]


def known_metrics() -> list[str]:
    return sorted(_REGISTRY)


def find_metric_in_text(text: str) -> list[str]:
    """Return registry names of metric phrases found in free text, most specific first.

    Longer phrases are matched first and their spans removed, so 'macro f1' is not also
    counted as 'f1', and 'balanced accuracy' is not also counted as 'accuracy'.
    """
    t = " " + re.sub(r"[*_`]", " ", text.lower()).replace("’", "'") + " "
    t = re.sub(r"\s+", " ", t)
    found: list[str] = []
    for phrase in sorted(_ALIASES, key=len, reverse=True):
        pat = r"(?<![a-z0-9])" + re.escape(phrase.replace("_", " ")) + r"(?![a-z0-9])"
        if re.search(pat, t):
            name = _ALIASES[phrase]
            if name not in found:
                found.append(name)
            t = re.sub(pat, " ", t)
    return found
