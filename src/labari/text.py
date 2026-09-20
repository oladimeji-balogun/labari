"""Whitespace and Unicode helpers shared across the pipeline."""

import re
import unicodedata

_WHITESPACE_RUN = re.compile(r"\s+")


def collapse_whitespace(text: str) -> str:
    """Collapse every run of whitespace, including newlines and tabs, to one space and trim
    the ends. Idempotent, and never raises on empty input.
    """
    return _WHITESPACE_RUN.sub(" ", text).strip()


def normalize_text(text: str, form: str | None = None) -> str:
    """Unicode-normalise `text` to `form` ("NFC" or "NFD"), then collapse whitespace.

    `form=None` skips normalisation entirely and only collapses whitespace, which matters
    because normalising away from a reference's original Unicode form can hurt string-overlap
    metrics (see `post.headline.unicode_form` in the config).
    """
    if form is not None:
        text = unicodedata.normalize(form, text)
    return collapse_whitespace(text)
