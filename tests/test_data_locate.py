from pathlib import Path

import pytest

from labari.data.loading import DataError
from labari.data.locate import DEFAULT_CANDIDATES, locate_data_dir
from labari.data.synthetic import write_synthetic_dataset


def test_finds_directory_containing_all_three_files(tmp_path: Path) -> None:
    data_dir = tmp_path / "data" / "raw"
    write_synthetic_dataset(data_dir, seed=0)
    found = locate_data_dir([str(data_dir)])
    assert found == data_dir


def test_tries_candidates_in_order_and_returns_first_match(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    found = locate_data_dir([str(empty_dir), str(data_dir)])
    assert found == data_dir


def test_expands_glob_candidates(tmp_path: Path) -> None:
    (tmp_path / "input" / "some-competition").mkdir(parents=True)
    data_dir = tmp_path / "input" / "some-competition"
    write_synthetic_dataset(data_dir, seed=0)
    found = locate_data_dir([str(tmp_path / "input" / "*")])
    assert found == data_dir


def test_default_candidates_find_a_competition_mounted_two_levels_deep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Kaggle's kagglehub-backed "Add Input" flow mounts a competition at
    # /kaggle/input/competitions/<slug>/, one level deeper than a plain dataset.
    data_dir = tmp_path / "input" / "competitions" / "dsn-bootcamp-hackathon-2026-llm-agent-track"
    write_synthetic_dataset(data_dir, seed=0)
    monkeypatch.chdir(tmp_path)
    candidates = [c.replace("/kaggle/input", str(tmp_path / "input")) for c in DEFAULT_CANDIDATES]
    found = locate_data_dir(candidates)
    assert found == data_dir


def test_raises_data_error_listing_every_path_searched(tmp_path: Path) -> None:
    missing_a = tmp_path / "a"
    missing_b = tmp_path / "b"
    with pytest.raises(DataError) as exc_info:
        locate_data_dir([str(missing_a), str(missing_b)])
    message = str(exc_info.value)
    assert str(missing_a) in message
    assert str(missing_b) in message
