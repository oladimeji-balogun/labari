import json

import pandas as pd
import pytest

from labari.metrics.report import evaluate_predictions


def _truth_frame() -> pd.DataFrame:
    # Covers all 7 labels, since `pooled_macro_f1` counts an absent label as zero: a fixture
    # missing a label could never reach macro_f1 == 1.0 even with perfect predictions.
    return pd.DataFrame(
        {
            "language": ["hausa", "hausa", "hausa", "hausa", "yoruba", "yoruba", "yoruba"],
            "label": [
                "business",
                "sports",
                "health",
                "politics",
                "religion",
                "entertainment",
                "technology",
            ],
            "headline": [
                "market news today",
                "big match win",
                "hospital opens",
                "election result",
                "church service held",
                "new movie release",
                "computer chip launch",
            ],
        }
    )


def test_perfect_predictions_with_fake_bertscore_give_final_one() -> None:
    truth = _truth_frame()

    def fake_bertscore(preds: list[str], refs: list[str]) -> list[float]:
        return [1.0] * len(preds)

    report = evaluate_predictions(
        truth, list(truth["label"]), list(truth["headline"]), bertscore_fn=fake_bertscore
    )
    assert report.macro_f1 == 1.0
    assert report.gen_score == 1.0
    assert report.final_score == 1.0


def test_arithmetic_merge_with_bertscore_half_gives_final_0_875() -> None:
    truth = _truth_frame()

    def fake_bertscore(preds: list[str], refs: list[str]) -> list[float]:
        return [0.5] * len(preds)

    report = evaluate_predictions(
        truth,
        list(truth["label"]),
        list(truth["headline"]),
        rouge_tokenizers=("rouge_default",),
        bertscore_fn=fake_bertscore,
    )
    assert report.macro_f1 == 1.0
    assert report.rouge_l["rouge_default"] == 1.0
    assert report.gen_score == pytest.approx(0.75)
    assert report.final_score == pytest.approx(0.875)


def test_none_without_bertscore_function() -> None:
    truth = _truth_frame()
    report = evaluate_predictions(truth, list(truth["label"]), list(truth["headline"]))
    assert report.bertscore is None
    assert report.gen_score is None
    assert report.final_score is None
    for stats in report.per_language.values():
        assert stats["bertscore"] is None
        assert stats["gen_score"] is None
        assert stats["final_score"] is None
    assert "n/a" in report.to_markdown()


def test_length_mismatch_raises() -> None:
    truth = _truth_frame()
    with pytest.raises(ValueError):
        evaluate_predictions(truth, ["business"], list(truth["headline"]))


def test_empty_rouge_tokenizers_raises() -> None:
    truth = _truth_frame()
    with pytest.raises(ValueError):
        evaluate_predictions(
            truth, list(truth["label"]), list(truth["headline"]), rouge_tokenizers=()
        )


def test_report_is_json_serialisable() -> None:
    truth = _truth_frame()
    report = evaluate_predictions(truth, list(truth["label"]), list(truth["headline"]))
    json.dumps(report.to_dict())


def test_per_language_rouge_is_a_single_float_using_primary_tokenizer() -> None:
    truth = _truth_frame()
    report = evaluate_predictions(
        truth,
        list(truth["label"]),
        list(truth["headline"]),
        rouge_tokenizers=("rouge_default", "unicode_word"),
    )
    for stats in report.per_language.values():
        assert isinstance(stats["rouge_l"], float)


def test_pooled_macro_f1_counts_absent_labels_as_zero_via_report() -> None:
    truth = pd.DataFrame(
        {
            "language": ["hausa", "hausa"],
            "label": ["business", "business"],
            "headline": ["a b c", "a b c"],
        }
    )
    report = evaluate_predictions(truth, ["business", "business"], ["a b c", "a b c"])
    assert report.macro_f1 == pytest.approx(1 / 7)
