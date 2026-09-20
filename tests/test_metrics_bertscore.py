import pytest

from labari.metrics.bertscore import bertscore_f1


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        bertscore_f1(["a"], ["a", "b"], model_type="xlm-roberta-base")


def test_empty_input_returns_empty_list() -> None:
    assert bertscore_f1([], [], model_type="xlm-roberta-base") == []
