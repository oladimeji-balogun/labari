"""Build and write the submission CSV (SPEC.md 7.8)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from labari.constants import (
    HEADLINE_ID_SUFFIX,
    ID_COLUMN,
    LABELS,
    SUBMISSION_COLUMNS,
    SUBMISSION_ID_COLUMN,
    SUBMISSION_PREDICTION_COLUMN,
    TEXT_COLUMN,
    TOPIC_ID_SUFFIX,
)
from labari.submission.validator import SubmissionError, validate_submission
from labari.tasks.headline import lead_fallback
from labari.text import collapse_whitespace


def build_submission(
    test: pd.DataFrame, topics: Sequence[str], headlines: Sequence[str]
) -> pd.DataFrame:
    """Build the long-format submission: for each row of `test` (aligned by position), emit a
    `<id>_topic` row then a `<id>_headline` row, in that order. Headlines are cleaned
    (newlines and repeated whitespace collapsed to single spaces) and, if still blank,
    replaced with the lead sentence(s) of that row's article text — a headline is never left
    blank. Raises `SubmissionError` for a length mismatch, an invalid topic prediction (topics
    come from a closed 7-label decision that should never produce anything else, so an invalid
    one here signals an upstream bug rather than something to silently paper over), or a
    result that fails `validate_submission`.
    """
    n = len(test)
    if len(topics) != n or len(headlines) != n:
        raise SubmissionError(
            f"length mismatch: {n} test rows, {len(topics)} topics, {len(headlines)} headlines"
        )

    invalid_topics = sorted({t for t in topics if t not in LABELS})
    if invalid_topics:
        raise SubmissionError(f"invalid topic prediction(s): {invalid_topics}")

    ids: list[str] = []
    predictions: list[str] = []
    for test_id, text, topic, headline in zip(
        test[ID_COLUMN], test[TEXT_COLUMN], topics, headlines, strict=True
    ):
        cleaned_headline = collapse_whitespace(headline)
        if not cleaned_headline:
            cleaned_headline = lead_fallback(text)
        ids.append(f"{test_id}{TOPIC_ID_SUFFIX}")
        predictions.append(topic)
        ids.append(f"{test_id}{HEADLINE_ID_SUFFIX}")
        predictions.append(cleaned_headline)

    submission = pd.DataFrame(
        {SUBMISSION_ID_COLUMN: ids, SUBMISSION_PREDICTION_COLUMN: predictions}
    )[list(SUBMISSION_COLUMNS)]

    problems = validate_submission(submission, test)
    if problems:
        raise SubmissionError("built submission failed validation: " + "; ".join(problems))
    return submission


def write_submission(sub: pd.DataFrame, path: str | Path, test: pd.DataFrame) -> None:
    """Validate `sub`, write it to `path` as UTF-8 CSV with LF line endings and no index, then
    re-read the written file from disk as strings, check it round-trips back to the same
    frame, and validate the re-read file again. Raises `SubmissionError` if any step fails.
    """
    problems = validate_submission(sub, test)
    if problems:
        raise SubmissionError("refusing to write an invalid submission: " + "; ".join(problems))

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", newline="", encoding="utf-8") as handle:
        sub.to_csv(handle, index=False, lineterminator="\n")

    reread = pd.read_csv(resolved, dtype=str, keep_default_na=False, na_filter=False)
    if not reread.equals(sub.astype(str)):
        raise SubmissionError(f"{resolved}: written file does not round-trip back to `sub`")

    problems_after = validate_submission(reread, test)
    if problems_after:
        raise SubmissionError(
            f"{resolved}: written file failed validation: " + "; ".join(problems_after)
        )
