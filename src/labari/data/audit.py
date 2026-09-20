"""The data audit: every number here feeds a concrete modelling decision (see SPEC.md 7.1)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from labari.constants import HEADLINE_COLUMN, LABEL_COLUMN, LANGUAGE_COLUMN, TEXT_COLUMN
from labari.data.loading import Splits

_LEAD_WORDS = 60


def _simple_tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _word_length_stats(series: pd.Series) -> dict[str, float]:
    lengths = series.map(lambda s: len(s.split())).to_numpy(dtype=float)
    if lengths.size == 0:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "p50": float(np.percentile(lengths, 50)),
        "p90": float(np.percentile(lengths, 90)),
        "p99": float(np.percentile(lengths, 99)),
        "max": float(lengths.max()),
    }


def _lead_overlap_share(
    texts: pd.Series, headlines: pd.Series, lead_words: int = _LEAD_WORDS
) -> float:
    matched = 0
    total = 0
    for text, headline in zip(texts, headlines, strict=True):
        lead_tokens = set(_simple_tokenize(text)[:lead_words])
        headline_tokens = _simple_tokenize(headline)
        total += len(headline_tokens)
        matched += sum(1 for token in headline_tokens if token in lead_tokens)
    return (matched / total) if total else 0.0


def _nfc_share(series: pd.Series) -> float:
    if len(series) == 0:
        return 0.0
    return float(series.map(lambda s: unicodedata.is_normalized("NFC", s)).mean())


def audit_splits(splits: Splits) -> dict[str, Any]:
    """Compute the data audit: row and label counts per language and split, text/headline
    length in words (p50/p90/p99/max), the share of headline tokens found in the first 60
    words of the article, duplicate texts within and across splits, and the share of strings
    already in Unicode NFC. JSON-serialisable.
    """
    named_splits = {"train": splits.train, "dev": splits.dev, "test": splits.test}

    split_reports: dict[str, Any] = {}
    for split_name, frame in named_splits.items():
        language_reports: dict[str, Any] = {}
        for language, group in frame.groupby(LANGUAGE_COLUMN, sort=True):
            stats: dict[str, Any] = {
                "n_rows": int(len(group)),
                "text_length_words": _word_length_stats(group[TEXT_COLUMN]),
            }
            if LABEL_COLUMN in group.columns:
                stats["label_counts"] = group[LABEL_COLUMN].value_counts().to_dict()
            if HEADLINE_COLUMN in group.columns:
                stats["headline_length_words"] = _word_length_stats(group[HEADLINE_COLUMN])
                stats["headline_lead_overlap_share"] = _lead_overlap_share(
                    group[TEXT_COLUMN], group[HEADLINE_COLUMN]
                )
            language_reports[str(language)] = stats
        split_reports[split_name] = {"n_rows": int(len(frame)), "languages": language_reports}

    duplicates_within = {
        name: int(frame[TEXT_COLUMN].duplicated(keep=False).sum())
        for name, frame in named_splits.items()
    }
    text_sets = {name: set(frame[TEXT_COLUMN]) for name, frame in named_splits.items()}
    duplicates_across = {
        "train_dev": len(text_sets["train"] & text_sets["dev"]),
        "train_test": len(text_sets["train"] & text_sets["test"]),
        "dev_test": len(text_sets["dev"] & text_sets["test"]),
    }

    nfc_text = {name: _nfc_share(frame[TEXT_COLUMN]) for name, frame in named_splits.items()}
    nfc_headline = {
        name: _nfc_share(frame[HEADLINE_COLUMN])
        for name, frame in named_splits.items()
        if HEADLINE_COLUMN in frame.columns
    }

    return {
        "splits": split_reports,
        "duplicates": {"within": duplicates_within, "across": duplicates_across},
        "unicode_nfc_share": {"text": nfc_text, "headline": nfc_headline},
    }


def _fmt_stats(stats: dict[str, float]) -> str:
    return f"{stats['p50']:.1f}/{stats['p90']:.1f}/{stats['p99']:.1f}/{stats['max']:.1f}"


def format_audit(report: dict[str, Any]) -> str:
    """Render `audit_splits`'s report as human-readable text for the CLI."""
    lines: list[str] = []
    for split_name, split_report in report["splits"].items():
        lines.append(f"== {split_name} ({split_report['n_rows']} rows) ==")
        for language, stats in split_report["languages"].items():
            lines.append(f"-- {language}: {stats['n_rows']} rows --")
            lines.append(
                f"   text length (words) p50/p90/p99/max: {_fmt_stats(stats['text_length_words'])}"
            )
            if "headline_length_words" in stats:
                lines.append(
                    "   headline length (words) p50/p90/p99/max: "
                    f"{_fmt_stats(stats['headline_length_words'])}"
                )
            if "label_counts" in stats:
                lines.append(f"   label counts: {stats['label_counts']}")
            if "headline_lead_overlap_share" in stats:
                lines.append(
                    f"   headline/lead overlap share: {stats['headline_lead_overlap_share']:.3f}"
                )
    lines.append("")
    lines.append("== duplicates ==")
    lines.append(f"within: {report['duplicates']['within']}")
    lines.append(f"across: {report['duplicates']['across']}")
    lines.append("")
    lines.append("== unicode NFC share ==")
    lines.append(f"text: {report['unicode_nfc_share']['text']}")
    lines.append(f"headline: {report['unicode_nfc_share']['headline']}")
    return "\n".join(lines)


def tokenizer_roundtrip_report(
    texts: Sequence[str],
    encode: Callable[[str], Any],
    decode: Callable[[Any], str],
    max_examples: int = 5,
) -> dict[str, Any]:
    """Encode then decode every text and report the share that changed, the ten most
    frequently lost characters, and a few examples. Works with any tokenizer's `encode` and
    `decode` callables, which is what makes this usable before a backbone is chosen.
    """
    changed = 0
    lost_counter: Counter[str] = Counter()
    examples: list[dict[str, str]] = []
    for text in texts:
        roundtripped = decode(encode(text))
        if roundtripped != text:
            changed += 1
            lost_counter.update(ch for ch in text if ch not in roundtripped)
            if len(examples) < max_examples:
                examples.append({"original": text, "roundtripped": roundtripped})
    n = len(texts)
    return {
        "n": n,
        "changed_share": (changed / n) if n else 0.0,
        "most_lost_characters": lost_counter.most_common(10),
        "examples": examples,
    }
