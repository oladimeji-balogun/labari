"""Topic decision and class-bias tuning (SPEC.md section 8.2).

Topics are chosen by comparing label log-scores, never by free generation: the argmax of the
raw scores plus a learned per-class bias, with ties going to the label earlier in `LABELS`
order (which is what `numpy.argmax` already does).
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from labari.constants import LABELS
from labari.metrics.classification import pooled_macro_f1


def majority_label(labels: Sequence[str], candidates: Sequence[str] = LABELS) -> str:
    """The most frequent label in `labels`, ties broken by earlier position in `candidates`
    (`LABELS` order by default). The model-free topic baseline (SPEC.md 9.2).
    """
    if not labels:
        return candidates[0]
    counts = Counter(labels)
    return max(candidates, key=lambda label: counts.get(label, 0))


def decide_topics(
    scores: np.ndarray, bias: np.ndarray | None = None, labels: Sequence[str] = LABELS
) -> list[str]:
    """Pick one label per row of `scores` (shape (n, len(labels))): argmax of `scores` plus
    `bias` (all zero if not given, so this equals the plain argmax). Deterministic.
    """
    combined = scores if bias is None else scores + bias
    indices = np.argmax(combined, axis=1)
    return [labels[i] for i in indices]


def _bias_grid(grid_limit: float, grid_step: float) -> list[float]:
    """Grid values from 0 up to `grid_limit` in `grid_step` steps, ordered by increasing
    magnitude, positive before negative at each magnitude.
    """
    values = [0.0]
    step_count = int(round(grid_limit / grid_step))
    for i in range(1, step_count + 1):
        magnitude = i * grid_step
        if magnitude > grid_limit + 1e-9:
            break
        values.append(magnitude)
        values.append(-magnitude)
    return values


def fit_topic_bias(
    scores: np.ndarray,
    y_true: Sequence[str],
    labels: Sequence[str] = LABELS,
    grid_limit: float = 1.5,
    grid_step: float = 0.25,
    passes: int = 2,
    shrink: float = 1.0,
) -> np.ndarray:
    """Learn a per-class bias vector by coordinate ascent on pooled macro-F1. For each class in
    turn, scan grid values from `-grid_limit` to `grid_limit` in `grid_step` steps (ordered by
    increasing magnitude), accepting a value only on strict improvement over the current best
    pooled macro-F1. Repeat for `passes` passes or until a full pass makes no change. The
    result is scaled by `shrink`.
    """
    n_labels = len(labels)
    bias = np.zeros(n_labels, dtype=float)
    grid = _bias_grid(grid_limit, grid_step)

    for _ in range(passes):
        changed = False
        for class_index in range(n_labels):
            current_f1 = pooled_macro_f1(y_true, decide_topics(scores, bias, labels), labels=labels)
            for value in grid:
                candidate = bias.copy()
                candidate[class_index] = value
                f1 = pooled_macro_f1(
                    y_true, decide_topics(scores, candidate, labels), labels=labels
                )
                if f1 > current_f1:
                    bias[class_index] = value
                    current_f1 = f1
                    changed = True
        if not changed:
            break
    return bias * shrink


def _make_folds(n: int, cv_folds: int, seed: int) -> list[list[int]]:
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    folds: list[list[int]] = [[] for _ in range(cv_folds)]
    for i, idx in enumerate(indices):
        folds[i % cv_folds].append(idx)
    return folds


def cross_fit_topic_bias(
    scores: np.ndarray,
    y_true: Sequence[str],
    labels: Sequence[str] = LABELS,
    cv_folds: int = 5,
    min_fold_wins: int = 4,
    seed: int = 0,
    grid_limit: float = 1.5,
    grid_step: float = 0.25,
    passes: int = 2,
    shrink: float = 1.0,
) -> dict[str, Any]:
    """Estimate the honest gain from class-bias by cross-fitting: split into `cv_folds` folds,
    learn a bias on the other folds, and measure pooled macro-F1 with and without it on the
    held-out fold. Returns a JSON-serialisable report with the per-fold numbers either way and
    whether bias should be `"enabled"` (wins in at least `min_fold_wins` folds and the mean
    gain over folds is positive).
    """
    n = len(y_true)
    folds = _make_folds(n, cv_folds, seed)
    with_bias_f1: list[float] = []
    without_bias_f1: list[float] = []

    for held_out in folds:
        held_out_set = set(held_out)
        train_idx = [i for i in range(n) if i not in held_out_set]
        train_scores = scores[train_idx]
        train_labels = [y_true[i] for i in train_idx]
        held_scores = scores[held_out]
        held_labels = [y_true[i] for i in held_out]

        bias = fit_topic_bias(
            train_scores,
            train_labels,
            labels=labels,
            grid_limit=grid_limit,
            grid_step=grid_step,
            passes=passes,
            shrink=shrink,
        )
        without_bias_f1.append(
            pooled_macro_f1(held_labels, decide_topics(held_scores, None, labels), labels=labels)
        )
        with_bias_f1.append(
            pooled_macro_f1(held_labels, decide_topics(held_scores, bias, labels), labels=labels)
        )

    gains = [w - wo for w, wo in zip(with_bias_f1, without_bias_f1, strict=True)]
    wins = sum(1 for gain in gains if gain > 0)
    mean_gain = sum(gains) / len(gains) if gains else 0.0
    return {
        "enabled": wins >= min_fold_wins and mean_gain > 0,
        "wins": wins,
        "folds": cv_folds,
        "mean_gain": mean_gain,
        "with_bias_f1": with_bias_f1,
        "without_bias_f1": without_bias_f1,
    }
