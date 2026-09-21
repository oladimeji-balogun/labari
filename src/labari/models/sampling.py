"""Language-aware training sampler (SPEC.md 7.5).

Standard multilingual "exponential smoothing" sampling: the total probability mass given to
language l is proportional to `count(l) ** alpha`, spread evenly across l's own rows. That
means each row's weight is proportional to `count(l) ** (alpha - 1)`: at `alpha=1` every row
has equal weight (the natural, count-proportional mix); as `alpha` drops toward 0, each
language's *total* mass moves toward equal regardless of size, upsampling smaller languages.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def language_sample_weights(languages: Sequence[str], alpha: float = 1.0) -> np.ndarray:
    """Per-row sampling weight for `languages`, normalised to sum to 1."""
    series = pd.Series(languages)
    counts = series.value_counts()
    per_language_weight = counts.pow(alpha - 1.0)
    row_weights = series.map(per_language_weight).to_numpy(dtype=float)
    return row_weights / row_weights.sum()


def sample_training_order(
    languages: Sequence[str], alpha: float, size: int, seed: int
) -> np.ndarray:
    """`size` row indices into `languages`, drawn with replacement according to
    `language_sample_weights`. Deterministic for a given `seed`.
    """
    weights = language_sample_weights(languages, alpha)
    rng = np.random.default_rng(seed)
    return rng.choice(len(languages), size=size, replace=True, p=weights)
