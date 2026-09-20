import unicodedata

import pytest

from labari.tasks.headline import (
    FALLBACK_HEADLINE,
    build_headline,
    clean_headline,
    compute_length_bounds,
    filter_degenerate,
    is_degenerate,
    lead_fallback,
    strip_task_prefix,
    truncate_to_words,
)

# --- clean_headline -----------------------------------------------------------------


def test_clean_headline_removes_control_characters() -> None:
    assert clean_headline("Market\x00grows\x1ffast") == "Market grows fast"


def test_clean_headline_collapses_newlines_and_whitespace() -> None:
    assert clean_headline("  Market   grows\nfast  ") == "Market grows fast"


def test_clean_headline_is_idempotent() -> None:
    text = "  Market   grows\nfast  "
    once = clean_headline(text)
    assert clean_headline(once) == once


def test_clean_headline_leaves_unicode_form_untouched_by_default() -> None:
    decomposed = "e" + "́"
    assert clean_headline(decomposed) == decomposed


def test_clean_headline_normalizes_unicode_when_form_given() -> None:
    decomposed = "e" + "́"
    assert clean_headline(decomposed, unicode_form="NFC") == unicodedata.normalize(
        "NFC", decomposed
    )


# --- strip_task_prefix ---------------------------------------------------------------


def test_strip_task_prefix_removes_echoed_prefix() -> None:
    assert strip_task_prefix("headline yoruba: Real headline here") == "Real headline here"


def test_strip_task_prefix_leaves_text_without_prefix_unchanged() -> None:
    assert strip_task_prefix("Real headline here") == "Real headline here"


# --- is_degenerate / filter_degenerate ------------------------------------------------


def test_is_degenerate_empty_text() -> None:
    assert is_degenerate("", 1, 10) is True


def test_is_degenerate_repeated_token_run() -> None:
    assert is_degenerate("the the the the market", 1, 10) is True


def test_is_degenerate_word_count_out_of_bounds() -> None:
    assert is_degenerate("a b c", 1, 2) is True
    assert is_degenerate("a b", 1, 2) is False


def test_filter_degenerate_drops_bad_candidates() -> None:
    candidates = ["", "normal headline here", "x"]
    assert filter_degenerate(candidates, min_words=2, max_words=5) == ["normal headline here"]


def test_filter_degenerate_keeps_first_when_all_dropped_and_nonempty() -> None:
    candidates = ["a", "the the the the"]
    assert filter_degenerate(candidates, min_words=3, max_words=5) == ["a"]


def test_filter_degenerate_returns_empty_when_all_dropped_and_first_is_blank() -> None:
    candidates = ["", "the the the the"]
    assert filter_degenerate(candidates, min_words=3, max_words=5) == []


# --- truncate_to_words -----------------------------------------------------------------


def test_truncate_to_words_limits_length() -> None:
    assert truncate_to_words("one two three four", 2) == "one two"


def test_truncate_to_words_none_leaves_unchanged() -> None:
    assert truncate_to_words("one two three", None) == "one two three"


# --- lead_fallback -----------------------------------------------------------------------


def test_lead_fallback_extends_past_a_short_first_sentence() -> None:
    result = lead_fallback("Ok. This is a longer second sentence.", min_words=4, max_words=12)
    words = result.split()
    assert len(words) >= 4
    assert result.startswith("Ok.")


def test_lead_fallback_handles_no_punctuation() -> None:
    result = lead_fallback("no punctuation at all just words continuing on", max_words=6)
    assert result == "no punctuation at all just words"


def test_lead_fallback_empty_article_uses_constant() -> None:
    assert lead_fallback("") == FALLBACK_HEADLINE
    assert lead_fallback("   \n\t  ") == FALLBACK_HEADLINE


def test_lead_fallback_never_empty() -> None:
    assert lead_fallback("") != ""


# --- compute_length_bounds -----------------------------------------------------------


def test_compute_length_bounds_uses_quantiles_of_headline_lengths() -> None:
    headlines = [" ".join(["w"] * n) for n in range(1, 101)]
    low, high = compute_length_bounds(headlines, quantiles=(0.01, 0.99))
    assert 1 <= low < high <= 100


def test_compute_length_bounds_empty_raises() -> None:
    with pytest.raises(ValueError):
        compute_length_bounds([])


# --- build_headline (end-to-end) ------------------------------------------------------


def test_build_headline_cleans_strips_prefix_and_picks_top_candidate() -> None:
    candidates = ["headline hausa:   Market  grows\nfast  ", "irrelevant"]
    result = build_headline(
        candidates, article_text="Market grows fast this year.", min_words=1, max_words=10
    )
    assert result == "Market grows fast"


def test_build_headline_uses_mbr_when_enabled() -> None:
    candidates = ["a completely unrelated phrase", "market grows fast", "market grows fast today"]
    result = build_headline(
        candidates,
        article_text="irrelevant article text here.",
        use_mbr=True,
        mbr_tokenizer="unicode_word",
        min_words=1,
        max_words=10,
    )
    assert result in {"market grows fast", "market grows fast today"}


def test_build_headline_falls_back_to_lead_when_all_candidates_degenerate() -> None:
    candidates = ["", "the the the the"]
    result = build_headline(
        candidates,
        article_text="Farmers report a bumper harvest this season across the region.",
        min_words=3,
        max_words=6,
    )
    assert result == "Farmers report a bumper harvest this season across the region."


def test_build_headline_truncates_when_configured() -> None:
    candidates = ["one two three four five six"]
    result = build_headline(
        candidates, article_text="irrelevant.", truncate_words=3, min_words=1, max_words=10
    )
    assert result == "one two three"


def test_build_headline_never_returns_empty_string() -> None:
    result = build_headline(["", ""], article_text="", min_words=1, max_words=10)
    assert result != ""
