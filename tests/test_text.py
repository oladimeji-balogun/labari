import unicodedata

from labari.text import collapse_whitespace, normalize_text


def test_collapse_whitespace_collapses_runs_including_newlines_and_tabs() -> None:
    assert collapse_whitespace("a\n\n b\t\tc") == "a b c"


def test_collapse_whitespace_trims_ends() -> None:
    assert collapse_whitespace("  a b  ") == "a b"


def test_collapse_whitespace_empty_string() -> None:
    assert collapse_whitespace("") == ""


def test_collapse_whitespace_idempotent() -> None:
    text = "a\n\nb   c"
    once = collapse_whitespace(text)
    assert collapse_whitespace(once) == once


def test_collapse_whitespace_preserves_combining_marks() -> None:
    # Yoruba "o" with dot-below, decomposed as base letter + combining mark.
    decomposed = "o" + "̣"
    assert collapse_whitespace(f"  {decomposed}  ") == decomposed


def test_normalize_text_none_form_only_collapses_whitespace() -> None:
    decomposed = "o" + "̣"
    assert normalize_text(f"  {decomposed}  ", form=None) == decomposed


def test_normalize_text_nfc_composes_then_collapses() -> None:
    decomposed = "o" + "̣"
    composed = unicodedata.normalize("NFC", decomposed)
    assert normalize_text(f"  {decomposed}\n", form="NFC") == composed


def test_normalize_text_idempotent() -> None:
    text = "  Café\n\nnews  "
    once = normalize_text(text, form="NFC")
    assert normalize_text(once, form="NFC") == once


def test_normalize_text_empty_string() -> None:
    assert normalize_text("", form="NFC") == ""
