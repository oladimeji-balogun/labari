"""ROUGE-L F1, computed by hand so the tokenizer is pluggable.

We don't know which tokenizer the competition's scorer uses (open question Q2 in SPEC.md), so
`TOKENIZER_NAMES` lists every tokenizer we support and callers should trust an improvement only
when it holds under both `rouge_default` and `unicode_word`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_UNICODE_WORD_RUN = re.compile(r"[\ẁ-ͯ]+", re.UNICODE)


def _tokenize_rouge_default(text: str) -> list[str]:
    """Replica of the `rouge-score` package's default tokenizer: lowercase, replace every run
    of characters outside a-z and 0-9 with a space, split. Diacritics and hooked letters act
    as word breaks, which is exactly what makes this tokenizer risky for these languages.
    """
    return _NON_ALNUM.sub(" ", text.lower()).split()


def _strip_punctuation_and_symbols(token: str) -> str:
    start, end = 0, len(token)
    while start < end and unicodedata.category(token[start])[0] in ("P", "S"):
        start += 1
    while end > start and unicodedata.category(token[end - 1])[0] in ("P", "S"):
        end -= 1
    return token[start:end]


def _tokenize_whitespace(text: str) -> list[str]:
    """Normalise to NFC, lowercase, split on whitespace, trim leading/trailing punctuation and
    symbols (by Unicode category) from each token.
    """
    normalized = unicodedata.normalize("NFC", text).lower()
    tokens = (_strip_punctuation_and_symbols(t) for t in normalized.split())
    return [t for t in tokens if t]


def _tokenize_unicode_word(text: str) -> list[str]:
    """Normalise to NFC, lowercase, then find runs of Unicode word characters plus combining
    marks (U+0300-U+036F), so a tone mark stays attached to its base letter instead of
    splitting the word (Python's `\\w` alone does not match combining marks).
    """
    normalized = unicodedata.normalize("NFC", text).lower()
    return _UNICODE_WORD_RUN.findall(normalized)


TOKENIZER_NAMES: tuple[str, ...] = ("rouge_default", "whitespace", "unicode_word")

_TOKENIZERS: dict[str, Callable[[str], list[str]]] = {
    "rouge_default": _tokenize_rouge_default,
    "whitespace": _tokenize_whitespace,
    "unicode_word": _tokenize_unicode_word,
}


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0] * (len(b) + 1)
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current[j] = previous[j - 1] + 1
            else:
                current[j] = max(previous[j], current[j - 1])
        previous = current
    return previous[-1]


def rouge_l_f1(prediction: str, reference: str, tokenizer: str = "rouge_default") -> float:
    """ROUGE-L F1 between `prediction` and `reference`, tokenized with `tokenizer` (one of
    `TOKENIZER_NAMES`). Precision is the longest-common-subsequence length over the
    prediction's token count, recall is it over the reference's, and F1 is their harmonic
    mean. An empty prediction or reference (after tokenizing) gives 0.
    """
    tokenize = _TOKENIZERS[tokenizer]
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l_corpus(
    predictions: Sequence[str], references: Sequence[str], tokenizer: str = "rouge_default"
) -> list[float]:
    """Per-example ROUGE-L F1 for aligned `predictions` and `references`."""
    if len(predictions) != len(references):
        raise ValueError(
            f"length mismatch: {len(predictions)} predictions vs {len(references)} references"
        )
    return [rouge_l_f1(p, r, tokenizer) for p, r in zip(predictions, references, strict=True)]
