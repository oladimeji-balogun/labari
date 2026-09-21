"""The adapter protocol (SPEC.md 7.5): the only model-specific seam in the pipeline.

An adapter emits raw signals only -- topic log-scores and ranked headline candidates -- never
a final decision. Everything after this seam (post-processing, evaluation, submission) is
model-agnostic and never imports torch (SPEC.md 4.2, 4.3). `models/` is the one place in the
codebase allowed to.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from labari.config import DecodeConfig


@runtime_checkable
class Adapter(Protocol):
    """Structural protocol every backbone adapter implements. How an adapter is constructed
    is not part of this protocol -- only its instance behaviour is.
    """

    name: str

    def num_parameters(self) -> int:
        """Total parameters of the scored model as loaded."""
        ...

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame | None = None) -> None:
        """Train on both tasks. `dev`, if given, is for monitoring only (loss logging) --
        never for gradient updates.
        """
        ...

    def score_topics(self, texts: Sequence[str], languages: Sequence[str]) -> np.ndarray:
        """Array of shape `(len(texts), 7)`: finite log-scores in `LABELS` column order."""
        ...

    def generate_headlines(
        self, texts: Sequence[str], languages: Sequence[str], decode: DecodeConfig
    ) -> list[list[str]]:
        """One ranked list (best first) of 1 to `decode.num_return_sequences` candidates per
        input.
        """
        ...

    def save(self, path: str | Path) -> None:
        """Persist the adapter (a LoRA adapter: the adapter weights only) to `path`."""
        ...

    def load(self, path: str | Path) -> None:
        """Restore the adapter from `path`, as written by `save`."""
        ...
