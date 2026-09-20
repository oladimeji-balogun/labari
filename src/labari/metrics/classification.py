"""Classification metrics: macro-F1 pooled over all seven labels, and accuracy."""

from __future__ import annotations

from collections.abc import Sequence

from labari.constants import LABELS


def _require_same_length(y_true: Sequence[str], y_pred: Sequence[str]) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} truths vs {len(y_pred)} predictions")


def _f1_for_label(y_true: Sequence[str], y_pred: Sequence[str], label: str) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p == label)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != label and p == label)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p != label)
    if tp == 0 and fp == 0 and fn == 0:
        return 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def pooled_macro_f1(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS
) -> float:
    """Macro-F1 over `labels` (all 7 by default). A label with no support and no predictions
    contributes an F1 of zero, so the average is always taken over every one of `labels`,
    matching the competition's "pooled ... over all 7 labels" rule.
    """
    _require_same_length(y_true, y_pred)
    if not labels:
        return 0.0
    scores = [_f1_for_label(y_true, y_pred, label) for label in labels]
    return sum(scores) / len(labels)


def language_macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Macro-F1 over only the labels present in `y_true` or `y_pred`. Informational only: it
    does not enter the merged score, unlike `pooled_macro_f1`.
    """
    _require_same_length(y_true, y_pred)
    labels_present = sorted(set(y_true) | set(y_pred))
    return pooled_macro_f1(y_true, y_pred, labels=labels_present)


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Share of exact matches between `y_true` and `y_pred`. Zero for empty input."""
    _require_same_length(y_true, y_pred)
    if not y_true:
        return 0.0
    matches = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p)
    return matches / len(y_true)
