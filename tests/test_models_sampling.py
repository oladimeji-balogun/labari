import numpy as np
import pytest

from labari.models.sampling import language_sample_weights, sample_training_order


def test_weights_sum_to_one() -> None:
    languages = ["hau"] * 10 + ["yor"] * 2
    weights = language_sample_weights(languages, alpha=0.5)
    assert weights.sum() == pytest.approx(1.0)


def test_alpha_one_gives_uniform_per_row_weight_natural_mix() -> None:
    languages = ["hau"] * 10 + ["yor"] * 2
    weights = language_sample_weights(languages, alpha=1.0)
    assert np.allclose(weights, weights[0])


def test_alpha_below_one_upsamples_the_minority_language() -> None:
    languages = ["hau"] * 10 + ["yor"] * 2
    weights = language_sample_weights(languages, alpha=0.5)
    hau_weight = weights[0]
    yor_weight = weights[-1]
    assert yor_weight > hau_weight


def test_alpha_near_zero_moves_total_language_mass_toward_equal() -> None:
    languages = ["hau"] * 10 + ["yor"] * 2
    weights = language_sample_weights(languages, alpha=0.01)
    hau_mass = weights[:10].sum()
    yor_mass = weights[10:].sum()
    assert hau_mass == pytest.approx(yor_mass, abs=0.05)


def test_sample_training_order_returns_requested_size_and_valid_indices() -> None:
    languages = ["hau"] * 5 + ["yor"] * 5
    order = sample_training_order(languages, alpha=1.0, size=20, seed=0)
    assert len(order) == 20
    assert order.min() >= 0
    assert order.max() < len(languages)


def test_sample_training_order_is_deterministic_per_seed() -> None:
    languages = ["hau"] * 5 + ["yor"] * 5
    first = sample_training_order(languages, alpha=0.5, size=10, seed=3)
    second = sample_training_order(languages, alpha=0.5, size=10, seed=3)
    assert np.array_equal(first, second)


def test_sample_training_order_different_seeds_can_differ() -> None:
    languages = ["hau"] * 5 + ["yor"] * 5
    first = sample_training_order(languages, alpha=0.5, size=10, seed=1)
    second = sample_training_order(languages, alpha=0.5, size=10, seed=2)
    assert not np.array_equal(first, second)
