import pytest

from labari.metrics.classification import accuracy, language_macro_f1, pooled_macro_f1


def test_pooled_macro_f1_counts_absent_labels_as_zero() -> None:
    y_true = ["business", "business"]
    y_pred = ["business", "business"]
    # Only "business" has support or predictions; the other 6 labels contribute F1=0 each,
    # so pooled macro-F1 is 1/7, not 1.0.
    assert pooled_macro_f1(y_true, y_pred) == pytest.approx(1 / 7)


def test_pooled_macro_f1_perfect_predictions_all_labels_present() -> None:
    labels = ["business", "sports", "health", "politics", "religion", "entertainment", "technology"]
    assert pooled_macro_f1(labels, labels) == 1.0


def test_pooled_macro_f1_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        pooled_macro_f1(["business"], ["business", "sports"])


def test_language_macro_f1_only_over_present_labels() -> None:
    y_true = ["business", "business"]
    y_pred = ["business", "business"]
    assert language_macro_f1(y_true, y_pred) == 1.0


def test_language_macro_f1_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        language_macro_f1(["business"], [])


def test_accuracy_basic() -> None:
    assert accuracy(["a", "b", "c"], ["a", "b", "x"]) == pytest.approx(2 / 3)


def test_accuracy_empty_is_zero() -> None:
    assert accuracy([], []) == 0.0


def test_accuracy_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        accuracy(["a"], ["a", "b"])
