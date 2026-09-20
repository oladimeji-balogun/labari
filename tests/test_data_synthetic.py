from pathlib import Path

import pandas as pd

from labari.constants import LABELS, TEST_COLUMNS, TRAIN_DEV_COLUMNS
from labari.data.loading import read_split
from labari.data.synthetic import write_synthetic_dataset


def test_writes_three_csvs_with_expected_columns(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, seed=0)
    train = pd.read_csv(tmp_path / "train.csv", dtype=str)
    dev = pd.read_csv(tmp_path / "dev.csv", dtype=str)
    test = pd.read_csv(tmp_path / "test.csv", dtype=str)
    assert list(train.columns) == list(TRAIN_DEV_COLUMNS)
    assert list(dev.columns) == list(TRAIN_DEV_COLUMNS)
    assert list(test.columns) == list(TEST_COLUMNS)


def test_all_four_languages_present(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, seed=0)
    train = pd.read_csv(tmp_path / "train.csv", dtype=str)
    assert set(train["language"]) == {"hausa", "igbo", "pidgin", "yoruba"}


def test_generated_data_passes_read_split_validation(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, seed=0)
    train = read_split(tmp_path / "train.csv", TRAIN_DEV_COLUMNS)
    assert set(train["label"]) <= set(LABELS)


def test_deterministic_per_seed(tmp_path: Path) -> None:
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    write_synthetic_dataset(dir_a, seed=7)
    write_synthetic_dataset(dir_b, seed=7)
    train_a = pd.read_csv(dir_a / "train.csv")
    train_b = pd.read_csv(dir_b / "train.csv")
    pd.testing.assert_frame_equal(train_a, train_b)


def test_different_seeds_can_differ(tmp_path: Path) -> None:
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    write_synthetic_dataset(dir_a, seed=1)
    write_synthetic_dataset(dir_b, seed=2)
    train_a = pd.read_csv(dir_a / "train.csv")
    train_b = pd.read_csv(dir_b / "train.csv")
    assert not train_a["label"].equals(train_b["label"])


def test_hausa_igbo_yoruba_texts_contain_non_ascii_characters(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, seed=0)
    train = pd.read_csv(tmp_path / "train.csv", dtype=str)
    for language in ("hausa", "igbo", "yoruba"):
        texts = train.loc[train["language"] == language, "text"]
        assert all(any(ord(ch) > 127 for ch in text) for text in texts)


def test_sizes_are_split_evenly_across_languages(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, seed=0, sizes={"train": 8, "dev": 4, "test": 4})
    train = pd.read_csv(tmp_path / "train.csv", dtype=str)
    assert len(train) == 8
    assert train["language"].value_counts().to_dict() == {
        "hausa": 2,
        "igbo": 2,
        "pidgin": 2,
        "yoruba": 2,
    }


def test_a_zero_size_split_still_produces_a_well_formed_empty_csv(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, seed=0, sizes={"train": 8, "dev": 0, "test": 4})
    dev = pd.read_csv(tmp_path / "dev.csv", dtype=str)
    assert list(dev.columns) == list(TRAIN_DEV_COLUMNS)
    assert len(dev) == 0
