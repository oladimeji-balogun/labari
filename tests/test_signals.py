from pathlib import Path

import numpy as np
import pytest

from labari.config import Config, DecodeConfig, ModelConfig
from labari.signals import (
    SignalCacheError,
    check_config_hash,
    config_hash,
    read_meta,
    read_signals,
    write_meta,
    write_signals,
)


def _config(**overrides) -> Config:
    return Config(model=ModelConfig(adapter="seq2seq", hf_id="tiny/backbone"), **overrides)


def test_write_then_read_signals_round_trips(tmp_path: Path) -> None:
    ids = ["hau_0001", "hau_0002"]
    scores = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]])
    candidates = [["first headline", "second headline"], ["only headline"]]

    write_signals(tmp_path, "dev", ids, scores, candidates)
    read_ids, read_scores, read_candidates = read_signals(tmp_path, "dev")

    assert read_ids == ids
    assert np.allclose(read_scores, scores, atol=1e-6)
    assert read_candidates == candidates


def test_write_signals_length_mismatch_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_signals(tmp_path, "dev", ["a", "b"], np.zeros((1, 7)), [["x"], ["y"]])


def test_read_signals_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(SignalCacheError):
        read_signals(tmp_path, "dev")


def test_topic_scores_are_saved_as_float32(tmp_path: Path) -> None:
    ids = ["a"]
    scores = np.zeros((1, 7), dtype=np.float64)
    write_signals(tmp_path, "test", ids, scores, [["h"]])
    loaded = np.load(tmp_path / "test_topic_scores.npy")
    assert loaded.dtype == np.float32


def test_write_meta_and_read_meta(tmp_path: Path) -> None:
    config = _config()
    write_meta(
        tmp_path,
        backbone_id="tiny/backbone",
        num_parameters=123,
        config=config,
        decode=DecodeConfig(),
        seed=42,
        timings={"predict_dev": 1.5},
    )
    meta = read_meta(tmp_path)
    assert meta["backbone_id"] == "tiny/backbone"
    assert meta["num_parameters"] == 123
    assert meta["seed"] == 42
    assert meta["timings"] == {"predict_dev": 1.5}
    assert meta["config_hash"] == config_hash(config)
    assert "decode" in meta


def test_read_meta_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(SignalCacheError):
        read_meta(tmp_path)


def test_config_hash_is_stable_for_the_same_config() -> None:
    config_a = _config()
    config_b = _config()
    assert config_hash(config_a) == config_hash(config_b)


def test_config_hash_differs_for_a_different_config() -> None:
    assert config_hash(_config()) != config_hash(_config(seed=99))


def test_check_config_hash_passes_for_matching_config(tmp_path: Path) -> None:
    config = _config()
    write_meta(
        tmp_path,
        backbone_id="tiny/backbone",
        num_parameters=1,
        config=config,
        decode=DecodeConfig(),
        seed=config.seed,
        timings={},
    )
    check_config_hash(tmp_path, config)  # does not raise


def test_check_config_hash_raises_for_a_stale_cache(tmp_path: Path) -> None:
    original = _config()
    write_meta(
        tmp_path,
        backbone_id="tiny/backbone",
        num_parameters=1,
        config=original,
        decode=DecodeConfig(),
        seed=original.seed,
        timings={},
    )
    changed = _config(seed=99)
    with pytest.raises(SignalCacheError):
        check_config_hash(tmp_path, changed)


def test_read_signals_raises_if_headline_ids_do_not_match(tmp_path: Path) -> None:
    write_signals(tmp_path, "dev", ["a", "b"], np.zeros((2, 7)), [["x"], ["y"]])
    # Corrupt the headlines file to reference an id that isn't in dev_ids.json.
    (tmp_path / "dev_headlines.jsonl").write_text(
        '{"id": "a", "candidates": ["x"]}\n{"id": "c", "candidates": ["y"]}\n'
    )
    with pytest.raises(SignalCacheError):
        read_signals(tmp_path, "dev")
