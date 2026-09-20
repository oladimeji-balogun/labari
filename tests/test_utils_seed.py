import random

import numpy as np

from labari.utils.seed import set_seed


def test_set_seed_makes_python_random_deterministic() -> None:
    set_seed(42)
    first = random.random()
    set_seed(42)
    second = random.random()
    assert first == second


def test_set_seed_makes_numpy_deterministic() -> None:
    set_seed(42)
    first = np.random.rand(3)
    set_seed(42)
    second = np.random.rand(3)
    assert np.array_equal(first, second)
