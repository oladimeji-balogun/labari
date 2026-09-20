"""Headline cleanup, degenerate-candidate filtering, selection, and the lead-sentence
fallback: the headline post-processing pipeline described in SPEC.md section 8.3.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

import numpy as np

from labari.tasks.mbr import select_mbr
from labari.text import collapse_whitespace

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TASK_PREFIX = re.compile(r"^\s*(topic|headline)\s+\S+\s*:\s*", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
FALLBACK_HEADLINE = "News update"


def clean_headline(text: str, unicode_form: str | None = None) -> str:
    """Remove control characters and newlines, then collapse whitespace. Unicode form is left
    untouched unless `unicode_form` ("NFC" or "NFD") is given, since normalising away from a
    reference's original form can cost ROUGE/BERTScore. Idempotent.
    """
    without_control = _CONTROL_CHARS.sub(" ", text)
    if unicode_form is not None:
        without_control = unicodedata.normalize(unicode_form, without_control)
    return collapse_whitespace(without_control)


def strip_task_prefix(text: str) -> str:
    """Strip an echoed task prefix such as "headline yoruba:" from the start of `text`."""
    return _TASK_PREFIX.sub("", text, count=1).strip()


def _has_long_repeated_run(tokens: Sequence[str], run_length: int = 4) -> bool:
    if len(tokens) < run_length:
        return False
    run = 1
    for i in range(1, len(tokens)):
        run = run + 1 if tokens[i] == tokens[i - 1] else 1
        if run >= run_length:
            return True
    return False


def is_degenerate(text: str, min_words: int, max_words: int) -> bool:
    """A candidate is degenerate if it's empty, repeats the same token 4+ times in a row, or
    has a word count outside `[min_words, max_words]`.
    """
    if not text:
        return True
    words = text.split()
    if _has_long_repeated_run(words):
        return True
    return not (min_words <= len(words) <= max_words)


def filter_degenerate(candidates: Sequence[str], min_words: int, max_words: int) -> list[str]:
    """Drop degenerate candidates (see `is_degenerate`). If every candidate is dropped, keep
    the top-ranked (first) candidate as long as it's non-empty; otherwise returns an empty
    list.
    """
    kept = [c for c in candidates if not is_degenerate(c, min_words, max_words)]
    if kept:
        return kept
    if candidates and candidates[0]:
        return [candidates[0]]
    return []


def truncate_to_words(text: str, max_words: int | None) -> str:
    """Truncate `text` to at most `max_words` words. `max_words=None` leaves it unchanged."""
    if max_words is None:
        return text
    return " ".join(text.split()[:max_words])


def lead_fallback(article_text: str, min_words: int = 4, max_words: int = 12) -> str:
    """The lead sentence(s) of `article_text`, at least `min_words` and at most `max_words`
    words. Falls back to a constant placeholder when the article is empty or has no words at
    all. Never returns an empty string.
    """
    cleaned = collapse_whitespace(article_text)
    if not cleaned:
        return FALLBACK_HEADLINE
    words: list[str] = []
    for sentence in _SENTENCE_END.split(cleaned):
        words.extend(sentence.split())
        if len(words) >= min_words:
            break
    if not words:
        return FALLBACK_HEADLINE
    return " ".join(words[:max_words])


def compute_length_bounds(
    headlines: Sequence[str], quantiles: tuple[float, float] = (0.01, 0.99)
) -> tuple[int, int]:
    """Word-count bounds from `headlines`' `quantiles` (e.g. the 1st and 99th percentile of
    train headline lengths), for use as `min_words`/`max_words` in `is_degenerate`.
    """
    if not headlines:
        raise ValueError("headlines must not be empty")
    lengths = np.array([len(h.split()) for h in headlines], dtype=float)
    low_q, high_q = quantiles
    low = max(1, int(np.floor(np.percentile(lengths, low_q * 100))))
    high = max(low, int(np.ceil(np.percentile(lengths, high_q * 100))))
    return (low, high)


def build_headline(
    candidates: Sequence[str],
    article_text: str,
    *,
    strip_prefix: bool = True,
    drop_degenerate: bool = True,
    min_words: int = 1,
    max_words: int = 1000,
    use_mbr: bool = False,
    mbr_tokenizer: str = "unicode_word",
    truncate_words: int | None = None,
    fallback_min_words: int = 4,
    fallback_max_words: int = 12,
    unicode_form: str | None = None,
) -> str:
    """Run the headline pipeline for one row's ranked `candidates` (best first): clean,
    optionally strip an echoed task prefix, optionally drop degenerate candidates, select (MBR
    or top-1), optionally truncate, and fall back to the article's lead sentence(s) if the
    result is still empty. Never returns an empty string. Deterministic for the same inputs.
    """
    cleaned = [clean_headline(c, unicode_form=unicode_form) for c in candidates]
    if strip_prefix:
        cleaned = [strip_task_prefix(c) for c in cleaned]

    pool = filter_degenerate(cleaned, min_words, max_words) if drop_degenerate else cleaned
    if not pool:
        return lead_fallback(article_text, fallback_min_words, fallback_max_words)

    selected = select_mbr(pool, tokenizer=mbr_tokenizer) if use_mbr and len(pool) >= 2 else pool[0]
    selected = truncate_to_words(selected, truncate_words)

    if not selected.strip():
        return lead_fallback(article_text, fallback_min_words, fallback_max_words)
    return selected
