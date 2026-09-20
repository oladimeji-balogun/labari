import pytest

from labari.metrics.rouge import _tokenize_rouge_default, _tokenize_unicode_word, rouge_l_f1


def test_identical_strings_give_f1_one() -> None:
    assert rouge_l_f1("a b c", "a b c") == 1.0


def test_partial_overlap_hand_computed() -> None:
    # LCS("a b", "a c b") = ["a", "b"] -> precision 2/2=1.0, recall 2/3, F1=0.8.
    assert rouge_l_f1("a b", "a c b") == pytest.approx(0.8)


def test_empty_prediction_gives_zero() -> None:
    assert rouge_l_f1("", "a b c") == 0.0


def test_empty_reference_gives_zero() -> None:
    assert rouge_l_f1("a b c", "") == 0.0


def test_disjoint_tokens_give_zero() -> None:
    assert rouge_l_f1("a b", "c d") == 0.0


def test_cross_check_against_rouge_score_package() -> None:
    rouge_score = pytest.importorskip("rouge_score.rouge_scorer")
    scorer = rouge_score.RougeScorer(["rougeL"], use_stemmer=False)
    pairs = [
        ("the quick brown fox", "the quick brown fox jumps"),
        ("completely different", "no overlap at all"),
        ("a b c d e", "e d c b a"),
    ]
    for prediction, reference in pairs:
        expected = scorer.score(reference, prediction)["rougeL"].fmeasure
        assert rouge_l_f1(prediction, reference) == pytest.approx(expected)


def test_default_tokenizer_reduces_yoruba_word_to_a_single_letter() -> None:
    # "day", with a dot-below o (U+1ECD) and a combining acute accent (U+0301): only the
    # ascii "j" survives the default tokenizer's a-z0-9 filter.
    word = "ọjọ" + "́"
    assert _tokenize_rouge_default(word) == ["j"]


def test_unicode_word_tokenizer_keeps_the_word_intact() -> None:
    word = "ọjọ" + "́"
    tokens = _tokenize_unicode_word(word)
    assert tokens == [word]


def test_rouge_default_conflates_different_yoruba_words_unicode_word_does_not() -> None:
    word_one = "ọjọ" + "́"
    word_two = "àjọ"
    assert rouge_l_f1(word_one, word_two, tokenizer="rouge_default") == 1.0
    assert rouge_l_f1(word_one, word_two, tokenizer="unicode_word") == 0.0


def test_rouge_l_corpus_length_mismatch_raises() -> None:
    from labari.metrics.rouge import rouge_l_corpus

    with pytest.raises(ValueError):
        rouge_l_corpus(["a"], ["a", "b"])
