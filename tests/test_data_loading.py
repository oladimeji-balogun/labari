from pathlib import Path

import pandas as pd
import pytest

from labari.config import Config, DataConfig, ModelConfig
from labari.constants import TEST_COLUMNS, TRAIN_DEV_COLUMNS
from labari.data.loading import (
    DataError,
    apply_smoke,
    load_splits,
    read_split,
    stratified_train_dev_split,
    subsample_stratified,
)
from labari.data.synthetic import write_synthetic_dataset

TRAIN_DEV_HEADER = "id,language,text,headline,label\n"


def _write_csv(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content)
    return path


def test_na_like_strings_survive_as_text(tmp_path: Path) -> None:
    csv = _write_csv(
        tmp_path,
        "train.csv",
        TRAIN_DEV_HEADER
        + "hau_0001,hausa,Some article text,NA,business\n"
        + "hau_0002,hausa,Another article,None,sports\n",
    )
    frame = read_split(csv, TRAIN_DEV_COLUMNS)
    assert frame.loc[0, "headline"] == "NA"
    assert frame.loc[1, "headline"] == "None"


def test_missing_file_raises_data_error(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        read_split(tmp_path / "does_not_exist.csv", TRAIN_DEV_COLUMNS)


def test_missing_column_raises_data_error(tmp_path: Path) -> None:
    csv = _write_csv(
        tmp_path,
        "train.csv",
        "id,language,text,headline\nhau_0001,hausa,text,headline\n",
    )
    with pytest.raises(DataError, match="label"):
        read_split(csv, TRAIN_DEV_COLUMNS)


def test_empty_required_value_raises_data_error(tmp_path: Path) -> None:
    csv = _write_csv(
        tmp_path,
        "train.csv",
        TRAIN_DEV_HEADER + "hau_0001,hausa,,some headline,business\n",
    )
    with pytest.raises(DataError, match="hau_0001"):
        read_split(csv, TRAIN_DEV_COLUMNS)


def test_duplicate_id_raises_data_error(tmp_path: Path) -> None:
    csv = _write_csv(
        tmp_path,
        "train.csv",
        TRAIN_DEV_HEADER
        + "hau_0001,hausa,text one,headline one,business\n"
        + "hau_0001,hausa,text two,headline two,sports\n",
    )
    with pytest.raises(DataError, match="duplicate"):
        read_split(csv, TRAIN_DEV_COLUMNS)


def test_label_outside_known_seven_raises_data_error(tmp_path: Path) -> None:
    csv = _write_csv(
        tmp_path,
        "train.csv",
        TRAIN_DEV_HEADER + "hau_0001,hausa,text,headline,weather\n",
    )
    with pytest.raises(DataError, match="weather"):
        read_split(csv, TRAIN_DEV_COLUMNS)


def test_id_and_language_stripped_label_stripped_and_lowercased(tmp_path: Path) -> None:
    csv = _write_csv(
        tmp_path,
        "train.csv",
        TRAIN_DEV_HEADER + "  hau_0001  ,  hausa  ,text,headline,  BUSINESS  \n",
    )
    frame = read_split(csv, TRAIN_DEV_COLUMNS)
    assert frame.loc[0, "id"] == "hau_0001"
    assert frame.loc[0, "language"] == "hausa"
    assert frame.loc[0, "label"] == "business"


def test_text_and_headline_are_not_modified(tmp_path: Path) -> None:
    csv = _write_csv(
        tmp_path,
        "train.csv",
        TRAIN_DEV_HEADER + 'hau_0001,hausa,"  padded text  ","  padded headline  ",business\n',
    )
    frame = read_split(csv, TRAIN_DEV_COLUMNS)
    assert frame.loc[0, "text"] == "  padded text  "
    assert frame.loc[0, "headline"] == "  padded headline  "


def test_returns_only_expected_columns_in_order_dropping_extras(tmp_path: Path) -> None:
    csv = _write_csv(
        tmp_path,
        "train.csv",
        "label,text,id,language,headline,extra_col\n"
        "business,text,hau_0001,hausa,headline,ignored\n",
    )
    frame = read_split(csv, TRAIN_DEV_COLUMNS)
    assert list(frame.columns) == list(TRAIN_DEV_COLUMNS)


def test_test_csv_only_needs_three_columns(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path, "test.csv", "id,language,text\nhau_0001,hausa,some text\n")
    frame = read_split(csv, TEST_COLUMNS)
    assert list(frame.columns) == list(TEST_COLUMNS)


def _synthetic_train(tmp_path: Path):
    write_synthetic_dataset(tmp_path, seed=0, sizes={"train": 40, "dev": 8, "test": 8})
    return read_split(tmp_path / "train.csv", TRAIN_DEV_COLUMNS)


def test_subsample_stratified_keeps_original_order(tmp_path: Path) -> None:
    train = _synthetic_train(tmp_path)
    sample = subsample_stratified(train, n=8, seed=0)
    original_positions = train.reset_index().set_index("id")["index"]
    positions = [original_positions[i] for i in sample["id"]]
    assert positions == sorted(positions)


def test_subsample_stratified_is_deterministic(tmp_path: Path) -> None:
    train = _synthetic_train(tmp_path)
    sample_a = subsample_stratified(train, n=8, seed=3)
    sample_b = subsample_stratified(train, n=8, seed=3)
    assert list(sample_a["id"]) == list(sample_b["id"])


def test_subsample_stratified_keeps_every_language_represented(tmp_path: Path) -> None:
    train = _synthetic_train(tmp_path)
    sample = subsample_stratified(train, n=8, seed=0)
    assert set(sample["language"]) == set(train["language"])


def test_subsample_stratified_returns_all_rows_when_n_is_large(tmp_path: Path) -> None:
    train = _synthetic_train(tmp_path)
    sample = subsample_stratified(train, n=10_000, seed=0)
    assert len(sample) == len(train)


def test_apply_smoke_off_returns_splits_unchanged(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, seed=0)
    config = Config(
        model=ModelConfig(adapter="seq2seq", hf_id="x"), data=DataConfig(synthetic=True)
    )
    splits = load_splits(config.data, seed=config.seed)
    result = apply_smoke(splits, config)
    assert len(result.train) == len(splits.train)


def test_apply_smoke_on_shrinks_splits(tmp_path: Path) -> None:
    config = Config(
        model=ModelConfig(adapter="seq2seq", hf_id="x"),
        data=DataConfig(synthetic=True),
        smoke=True,
        smoke_rows=16,
    )
    splits = load_splits(config.data, seed=config.seed)
    result = apply_smoke(splits, config)
    assert len(result.train) <= 16
    assert len(result.dev) >= 8
    assert len(result.test) >= 8


def test_load_splits_synthetic_is_deterministic_per_seed() -> None:
    data_config = DataConfig(synthetic=True)
    first = load_splits(data_config, seed=5)
    second = load_splits(data_config, seed=5)
    assert list(first.train["id"]) == list(second.train["id"])


def test_load_splits_reads_from_disk_when_not_synthetic(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, seed=0)
    data_config = DataConfig(data_dir=str(tmp_path))
    splits = load_splits(data_config)
    assert len(splits.train) > 0
    assert len(splits.test) > 0


def test_read_split_renames_real_kaggle_columns(tmp_path: Path) -> None:
    csv = _write_csv(
        tmp_path,
        "train.csv",
        "category,headline,text,url,id,split,lang\n"
        "business,some headline,some text,http://example.com,hau_0001,train,hau\n",
    )
    frame = read_split(csv, TRAIN_DEV_COLUMNS, rename={"category": "label", "lang": "language"})
    assert list(frame.columns) == list(TRAIN_DEV_COLUMNS)
    assert frame.loc[0, "language"] == "hau"
    assert frame.loc[0, "label"] == "business"


def test_load_splits_derives_dev_from_train_when_no_dev_file(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, seed=0, sizes={"train": 80, "dev": 8, "test": 8})
    (tmp_path / "dev.csv").unlink()  # simulate the real download: no dev.csv at all
    data_config = DataConfig(data_dir=str(tmp_path), derive_dev_from_train=True, dev_fraction=0.2)
    splits = load_splits(data_config, seed=0)
    assert len(splits.dev) > 0
    assert len(splits.train) > 0
    assert set(splits.train["id"]).isdisjoint(set(splits.dev["id"]))


def test_stratified_train_dev_split_partitions_every_row() -> None:
    df = pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(40)],
            "language": (["hausa"] * 20) + (["yoruba"] * 20),
            "label": (["business"] * 10 + ["sports"] * 10) * 2,
        }
    )
    train, dev = stratified_train_dev_split(df, dev_fraction=0.25, seed=0)
    assert len(train) + len(dev) == len(df)
    assert set(train["id"]).isdisjoint(set(dev["id"]))
    assert set(train["id"]) | set(dev["id"]) == set(df["id"])


def test_stratified_train_dev_split_keeps_every_combination_in_train_and_dev() -> None:
    df = pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(80)],
            "language": (["hausa"] * 40) + (["yoruba"] * 40),
            "label": (["business"] * 20 + ["sports"] * 20) * 2,
        }
    )
    train, dev = stratified_train_dev_split(df, dev_fraction=0.25, seed=0)
    for language in ("hausa", "yoruba"):
        for label in ("business", "sports"):
            assert ((train["language"] == language) & (train["label"] == label)).any()
            assert ((dev["language"] == language) & (dev["label"] == label)).any()


def test_stratified_train_dev_split_is_deterministic_per_seed() -> None:
    df = pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(40)],
            "language": ["hausa"] * 40,
            "label": ["business"] * 40,
        }
    )
    train_a, dev_a = stratified_train_dev_split(df, dev_fraction=0.25, seed=3)
    train_b, dev_b = stratified_train_dev_split(df, dev_fraction=0.25, seed=3)
    assert list(dev_a["id"]) == list(dev_b["id"])
    assert list(train_a["id"]) == list(train_b["id"])


def test_stratified_train_dev_split_invalid_fraction_raises() -> None:
    df = pd.DataFrame({"id": ["r0"], "language": ["hausa"], "label": ["business"]})
    with pytest.raises(ValueError):
        stratified_train_dev_split(df, dev_fraction=0.0, seed=0)
    with pytest.raises(ValueError):
        stratified_train_dev_split(df, dev_fraction=1.0, seed=0)


def test_stratified_train_dev_split_tiny_combination_stays_in_train() -> None:
    df = pd.DataFrame({"id": ["r0"], "language": ["hausa"], "label": ["business"]})
    train, dev = stratified_train_dev_split(df, dev_fraction=0.15, seed=0)
    assert len(train) == 1
    assert len(dev) == 0


def test_load_splits_falls_back_to_locate_when_data_dir_is_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulates Kaggle: data.data_dir points nowhere useful, but the real files sit under a
    # locate_data_dir default candidate (here "." after chdir, standing in for
    # /kaggle/input/<slug>). load_splits should find them without any override.
    write_synthetic_dataset(tmp_path, seed=0)
    monkeypatch.chdir(tmp_path)
    data_config = DataConfig(data_dir="not/a/real/directory")
    splits = load_splits(data_config)
    assert len(splits.train) > 0
    assert len(splits.test) > 0


def test_load_splits_raises_data_error_when_nothing_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # chdir into an empty tmp_path so relative fallback candidates ("data/raw", ".") can't
    # accidentally find this project's own real data/raw/ (from M2) and pass by coincidence.
    monkeypatch.chdir(tmp_path)
    data_config = DataConfig(data_dir=str(tmp_path / "nope"))
    with pytest.raises(DataError):
        load_splits(data_config)
