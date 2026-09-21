import numpy as np
import pandas as pd

from labari.config import DecodeConfig
from labari.models.base import Adapter


class _FakeAdapter:
    name = "fake"

    def num_parameters(self) -> int:
        return 0

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame | None = None) -> None:
        pass

    def score_topics(self, texts, languages) -> np.ndarray:
        return np.zeros((len(texts), 7))

    def generate_headlines(self, texts, languages, decode: DecodeConfig) -> list[list[str]]:
        return [["headline"] for _ in texts]

    def save(self, path) -> None:
        pass

    def load(self, path) -> None:
        pass


def test_conforming_class_satisfies_the_protocol() -> None:
    assert isinstance(_FakeAdapter(), Adapter)


def test_missing_methods_does_not_satisfy_the_protocol() -> None:
    class Incomplete:
        name = "incomplete"

    assert not isinstance(Incomplete(), Adapter)
