"""The submission contract (SPEC.md 7.8): columns, row count, ids, and valid values."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from labari.constants import (
    HEADLINE_ID_SUFFIX,
    ID_COLUMN,
    LABELS,
    SUBMISSION_COLUMNS,
    SUBMISSION_ID_COLUMN,
    SUBMISSION_PREDICTION_COLUMN,
    TEST_COLUMNS,
    TOPIC_ID_SUFFIX,
)
from labari.data.loading import KAGGLE_COLUMN_RENAME, read_split


class SubmissionError(Exception):
    """Raised when a submission, or an attempt to build or write one, fails the contract."""


def _expected_ids(test: pd.DataFrame) -> set[str]:
    expected: set[str] = set()
    for test_id in test[ID_COLUMN]:
        expected.add(f"{test_id}{TOPIC_ID_SUFFIX}")
        expected.add(f"{test_id}{HEADLINE_ID_SUFFIX}")
    return expected


def validate_submission(sub: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    """Return a list of human-readable problems with `sub` against `test` (empty means
    valid). Checks columns, row count, missing values, duplicate ids, missing/unexpected ids,
    invalid topic predictions, and blank headline predictions.
    """
    problems: list[str] = []

    if list(sub.columns) != list(SUBMISSION_COLUMNS):
        problems.append(
            f"columns must be exactly {list(SUBMISSION_COLUMNS)}, got {list(sub.columns)}"
        )
        return problems  # nothing else below can be checked meaningfully

    expected_rows = 2 * len(test)
    if len(sub) != expected_rows:
        problems.append(f"expected {expected_rows} rows (2 per test row), got {len(sub)}")

    id_series = sub[SUBMISSION_ID_COLUMN]
    prediction_series = sub[SUBMISSION_PREDICTION_COLUMN]

    if id_series.isna().any() or (id_series.fillna("") == "").any():
        problems.append("id column has missing value(s)")
    if prediction_series.isna().any():
        problems.append("prediction column has missing value(s)")

    safe_ids = id_series.fillna("").astype(str)

    duplicated_ids = safe_ids[safe_ids.duplicated() & (safe_ids != "")]
    if not duplicated_ids.empty:
        problems.append(f"duplicate id(s), e.g. {sorted(set(duplicated_ids))[:5]}")

    expected_ids = _expected_ids(test)
    actual_ids = set(safe_ids)
    missing_ids = expected_ids - actual_ids
    if missing_ids:
        problems.append(f"missing id(s), e.g. {sorted(missing_ids)[:5]}")
    unexpected_ids = actual_ids - expected_ids
    if unexpected_ids:
        problems.append(f"unexpected id(s), e.g. {sorted(unexpected_ids)[:5]}")

    topic_mask = safe_ids.str.endswith(TOPIC_ID_SUFFIX)
    invalid_topic_mask = topic_mask & ~prediction_series.isin(LABELS)
    if invalid_topic_mask.any():
        bad = sorted(set(prediction_series[invalid_topic_mask].fillna("<missing>")))[:5]
        problems.append(f"invalid topic prediction(s): {bad}")

    headline_mask = safe_ids.str.endswith(HEADLINE_ID_SUFFIX)
    blank_prediction_mask = prediction_series.fillna("").astype(str).str.strip() == ""
    blank_headline_mask = headline_mask & blank_prediction_mask
    if blank_headline_mask.any():
        bad_ids = list(safe_ids[blank_headline_mask])[:5]
        problems.append(f"blank headline prediction(s), e.g. ids {bad_ids}")

    return problems


def validate_file(submission_path: str | Path, test_path: str | Path) -> list[str]:
    """Validate a submission CSV exactly as a grader would read it: every column as a string,
    NA parsing disabled (so a literal "NA" headline stays text, not missing). `test_path` is
    read with the same real-competition-CSV column rename `load_splits` uses, so this also
    works directly against the actual `test.csv` (columns `id, lang, text`), not just our own
    canonical-schema fixtures.
    """
    sub = pd.read_csv(submission_path, dtype=str, keep_default_na=False, na_filter=False)
    test = read_split(test_path, TEST_COLUMNS, rename=KAGGLE_COLUMN_RENAME)
    return validate_submission(sub, test)
