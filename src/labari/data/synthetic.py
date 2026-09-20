"""Generate a small, fully synthetic stand-in dataset covering all four languages.

Used for local development and tests, where a GPU or the real competition data isn't
available. Not a substitute for the real MasakhaNEWS-derived data and never a source of
signal about it.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from labari.constants import LABELS, TEST_COLUMNS, TRAIN_DEV_COLUMNS

# (id prefix, language) pairs. "pcm" is the id prefix the brief uses for Nigerian Pidgin.
_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("hau", "hausa"),
    ("ibo", "igbo"),
    ("pcm", "pidgin"),
    ("yor", "yoruba"),
)

# Placeholder sentences per language, each with hooked letters or diacritics from that
# language's script, and a `{keyword}` slot for a label-specific token.
_TEMPLATES: dict[str, str] = {
    "hausa": "Ƙungiyar gwamnati ta tattauna batun {keyword} domin ɗaukaka ci gaban Najeriya.",
    "igbo": "Ndị isi ala Naịjiria kwuru banyere {keyword} n'ime ụbọchị a.",
    "pidgin": "Naija people dey talk about {keyword} as authorities promise better tomorrow.",
    "yoruba": "Àwọn aṣáájú ìlú Nàìjíríà sọ̀rọ̀ nípa {keyword} ní ọjọ́ òní.",
}

_LABEL_KEYWORDS: dict[str, str] = {
    "business": "market",
    "entertainment": "movie",
    "health": "hospital",
    "politics": "election",
    "religion": "church",
    "sports": "football",
    "technology": "computer",
}

_DEFAULT_SIZES: dict[str, int] = {"train": 40, "dev": 20, "test": 20}
_SPLIT_ID_OFFSETS: dict[str, int] = {"train": 0, "dev": 100_000, "test": 200_000}


def _split_evenly(total: int, n: int) -> list[int]:
    base, remainder = divmod(total, n)
    return [base + (1 if i < remainder else 0) for i in range(n)]


def _generate_rows(
    prefix: str, language: str, count: int, start_index: int, rng: random.Random
) -> pd.DataFrame:
    template = _TEMPLATES[language]
    offset = rng.randrange(len(LABELS))
    rows = []
    for i in range(count):
        label = LABELS[(offset + i) % len(LABELS)]
        keyword = _LABEL_KEYWORDS[label]
        text = f"{template.format(keyword=keyword)} (Report {start_index + i + 1})"
        headline = " ".join(text.split()[:6])
        rows.append(
            {
                "id": f"{prefix}_{start_index + i:04d}",
                "language": language,
                "text": text,
                "headline": headline,
                "label": label,
            }
        )
    # Explicit columns so a `count=0` split still has the right shape to concatenate and
    # column-select, instead of coming back with no columns at all.
    return pd.DataFrame(rows, columns=["id", "language", "text", "headline", "label"])


def write_synthetic_dataset(
    dir: str | Path,
    seed: int = 0,
    sizes: Mapping[str, int] | None = None,
) -> None:
    """Write `train.csv`, `dev.csv`, and `test.csv` to `dir`, covering all four languages with
    realistic id prefixes (`hau`, `ibo`, `pcm`, `yor`), text containing diacritics and hooked
    letters, a label-specific keyword in each text, and a headline derived from the article
    opening. `sizes` maps split name to approximate total row count (split evenly across the
    four languages); defaults to a small dataset. Deterministic for a given `seed`.
    """
    resolved_sizes = dict(_DEFAULT_SIZES) if sizes is None else dict(sizes)
    out_dir = Path(dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, total in resolved_sizes.items():
        per_language = _split_evenly(total, len(_LANGUAGES))
        start = _SPLIT_ID_OFFSETS[split_name]
        frames = []
        for (prefix, language), count in zip(_LANGUAGES, per_language, strict=True):
            rng = random.Random(f"{seed}:{split_name}:{language}")
            frames.append(_generate_rows(prefix, language, count, start, rng))
            start += count
        frame = pd.concat(frames, ignore_index=True)
        columns = TEST_COLUMNS if split_name == "test" else TRAIN_DEV_COLUMNS
        frame[list(columns)].to_csv(out_dir / f"{split_name}.csv", index=False)
