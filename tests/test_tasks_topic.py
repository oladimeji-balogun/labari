import numpy as np
import pytest

from labari.constants import LABELS
from labari.metrics.classification import pooled_macro_f1
from labari.tasks.topic import cross_fit_topic_bias, decide_topics, fit_topic_bias


def _biased_scores(n: int) -> np.ndarray:
    """Every row scores "business" at 1.0 and "sports" at 0.5, everything else at 0 - a
    systematic skew toward the wrong label when the truth is always "sports".
    """
    scores = np.zeros((n, len(LABELS)))
    scores[:, LABELS.index("business")] = 1.0
    scores[:, LABELS.index("sports")] = 0.5
    return scores


def test_decide_topics_is_argmax_with_tie_break_to_earlier_label() -> None:
    scores = np.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    assert decide_topics(scores) == ["business"]


def test_decide_topics_zero_bias_equals_plain_argmax() -> None:
    scores = _biased_scores(4)
    zero_bias = np.zeros(len(LABELS))
    assert decide_topics(scores, zero_bias) == decide_topics(scores, None)


def test_fit_topic_bias_fixes_synthetic_systematic_skew() -> None:
    n = 20
    scores = _biased_scores(n)
    y_true = ["sports"] * n

    baseline = pooled_macro_f1(y_true, decide_topics(scores, None))
    assert baseline == 0.0

    bias = fit_topic_bias(scores, y_true)
    corrected = pooled_macro_f1(y_true, decide_topics(scores, bias))
    assert corrected == pytest.approx(1 / 7)


def test_shrink_scales_the_learned_bias() -> None:
    n = 20
    scores = _biased_scores(n)
    y_true = ["sports"] * n
    full = fit_topic_bias(scores, y_true, shrink=1.0)
    halved = fit_topic_bias(scores, y_true, shrink=0.5)
    assert halved == pytest.approx(full * 0.5)


def test_cross_fitting_guard_refuses_bias_when_gain_is_noise() -> None:
    rng = np.random.default_rng(0)
    n = 40
    # No real skew: every label scored with independent noise, unrelated to the (evenly
    # cycling) truth, so a bias learned on a subset shouldn't reliably generalise.
    scores = rng.normal(size=(n, len(LABELS)))
    y_true = [LABELS[i % len(LABELS)] for i in range(n)]
    report = cross_fit_topic_bias(scores, y_true, cv_folds=5, min_fold_wins=4, seed=0)
    assert report["enabled"] is False


def test_cross_fitting_guard_enables_bias_for_a_real_skew() -> None:
    n = 40
    scores = _biased_scores(n)
    y_true = ["sports"] * n
    report = cross_fit_topic_bias(scores, y_true, cv_folds=5, min_fold_wins=4, seed=0)
    assert report["enabled"] is True
    assert report["mean_gain"] > 0
    assert report["wins"] == report["folds"]
