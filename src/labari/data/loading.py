"""Read and validate the competition CSVs, and provide a fast smoke-mode subsample."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from labari.config import Config, DataConfig
from labari.constants import (
    ID_COLUMN,
    LABEL_COLUMN,
    LABELS,
    LANGUAGE_COLUMN,
    TEST_COLUMNS,
    TRAIN_DEV_COLUMNS,
)
from labari.data.synthetic import write_synthetic_dataset


class DataError(Exception):
    """Raised when a data file, or its contents, don't match the expected contract."""


@dataclass(frozen=True, eq=False)
class Splits:
    """A validated train/dev/test triple."""

    train: pd.DataFrame
    dev: pd.DataFrame
    test: pd.DataFrame


def read_split(path: str | Path, columns: Sequence[str]) -> pd.DataFrame:
    """Read a competition CSV and validate it against `columns` (e.g. `TRAIN_DEV_COLUMNS` or
    `TEST_COLUMNS`). Every column is read as a string with NA parsing disabled, so a literal
    "NA" or "None" headline survives as text. `id` and `language` are stripped; `label` is
    stripped and lowercased; `text` and `headline` are left untouched. Returns a dataframe
    with exactly `columns`, in that order, with a fresh index.

    Raises `DataError` for a missing file, a missing column, an empty required value, a
    duplicate id, or (when `label` is requested) a label outside the seven known labels.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise DataError(f"data file not found: {resolved}")

    frame = pd.read_csv(resolved, dtype=str, keep_default_na=False, na_filter=False)

    missing_columns = [c for c in columns if c not in frame.columns]
    if missing_columns:
        raise DataError(f"{resolved}: missing column(s) {missing_columns}")

    frame = frame[list(columns)].copy()

    if ID_COLUMN in frame.columns:
        frame[ID_COLUMN] = frame[ID_COLUMN].str.strip()
    if LANGUAGE_COLUMN in frame.columns:
        frame[LANGUAGE_COLUMN] = frame[LANGUAGE_COLUMN].str.strip()
    if LABEL_COLUMN in frame.columns:
        frame[LABEL_COLUMN] = frame[LABEL_COLUMN].str.strip().str.lower()

    for column in columns:
        empty_mask = frame[column] == ""
        if empty_mask.any():
            offending = frame.loc[empty_mask, ID_COLUMN].head(5).tolist()
            raise DataError(
                f"{resolved}: column {column!r} has {int(empty_mask.sum())} empty value(s), "
                f"e.g. ids {offending}"
            )

    duplicated = frame[ID_COLUMN][frame[ID_COLUMN].duplicated()]
    if not duplicated.empty:
        raise DataError(f"{resolved}: duplicate id(s), e.g. {duplicated.head(5).tolist()}")

    if LABEL_COLUMN in frame.columns:
        bad_labels = sorted(set(frame[LABEL_COLUMN]) - set(LABELS))
        if bad_labels:
            raise DataError(f"{resolved}: label(s) outside the known 7: {bad_labels}")

    return frame.reset_index(drop=True)


def load_splits(data_config: DataConfig, seed: int = 0) -> Splits:
    """Load train/dev/test according to `data_config`. When `data_config.synthetic` is set,
    generates and validates a synthetic dataset instead of reading from disk (deterministic
    for a given `seed`); otherwise reads the three CSVs from `data_config.data_dir`.
    """
    if data_config.synthetic:
        with tempfile.TemporaryDirectory() as tmp_dir:
            write_synthetic_dataset(tmp_dir, seed=seed)
            tmp = Path(tmp_dir)
            return Splits(
                train=read_split(tmp / "train.csv", TRAIN_DEV_COLUMNS),
                dev=read_split(tmp / "dev.csv", TRAIN_DEV_COLUMNS),
                test=read_split(tmp / "test.csv", TEST_COLUMNS),
            )

    root = Path(data_config.data_dir)
    return Splits(
        train=read_split(root / data_config.train_file, TRAIN_DEV_COLUMNS),
        dev=read_split(root / data_config.dev_file, TRAIN_DEV_COLUMNS),
        test=read_split(root / data_config.test_file, TEST_COLUMNS),
    )


def subsample_stratified(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Return about `n` rows of `df`, sampled proportionally per language (every language
    present keeps at least one row), preserving the original row order. Deterministic for a
    given `seed`. Returns `df` unchanged if `n` is at least as large as `len(df)`.
    """
    if n <= 0:
        return df.iloc[0:0].reset_index(drop=True)
    if n >= len(df):
        return df.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    total = len(df)
    selected: list[int] = []
    for _language, group in df.groupby(LANGUAGE_COLUMN, sort=True):
        take = min(max(1, round(n * len(group) / total)), len(group))
        positions = group.index.to_numpy()
        chosen = rng.choice(positions, size=take, replace=False)
        selected.extend(chosen.tolist())
    selected.sort()
    return df.loc[selected].reset_index(drop=True)


def apply_smoke(splits: Splits, config: Config) -> Splits:
    """Shrink `splits` to smoke size when `config.smoke` is set; return `splits` unchanged
    otherwise. Dev and test shrink to about half of `config.smoke_rows` (minimum 8 rows).
    """
    if not config.smoke:
        return splits
    dev_test_rows = max(8, config.smoke_rows // 2)
    return Splits(
        train=subsample_stratified(splits.train, config.smoke_rows, config.seed),
        dev=subsample_stratified(splits.dev, dev_test_rows, config.seed),
        test=subsample_stratified(splits.test, dev_test_rows, config.seed),
    )
