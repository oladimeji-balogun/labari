import json
import textwrap
from pathlib import Path

import pytest

from labari.config import ConfigError, load_config

BASE_YAML = textwrap.dedent(
    """
    run_name: experiment
    seed: 42
    train:
      learning_rate: 3e-4
    """
)

MODEL_YAML = textwrap.dedent(
    """
    model:
      adapter: seq2seq
      hf_id: some/backbone
    """
)


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content)
    return path


def test_layering_later_file_wins(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", "run_name: from_base\nseed: 1\n")
    model = _write(
        tmp_path,
        "model.yaml",
        "run_name: from_model\nmodel:\n  adapter: seq2seq\n  hf_id: x\n",
    )
    config = load_config([base, model])
    assert config.run_name == "from_model"
    assert config.seed == 1


def test_cli_override_wins_over_files(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    config = load_config([base, model], overrides=["run_name=from_cli"])
    assert config.run_name == "from_cli"


def test_pyyaml_scientific_notation_string_is_coerced_to_float(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    config = load_config([base, model])
    assert config.train.learning_rate == pytest.approx(3e-4)


def test_cli_override_numeric_string_is_coerced(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    config = load_config([base, model], overrides=["train.learning_rate=1e-4"])
    assert config.train.learning_rate == pytest.approx(1e-4)


def test_cli_override_boolean_true(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    config = load_config([base, model], overrides=["smoke=true"])
    assert config.smoke is True


def test_cli_override_rejects_yes_as_boolean(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    with pytest.raises(ConfigError):
        load_config([base, model], overrides=["smoke=yes"])


def test_unknown_top_level_key_raises_with_path(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", "bogus: 1\n")
    with pytest.raises(ConfigError, match="bogus"):
        load_config([base])


def test_unknown_nested_key_raises_with_path(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", "data:\n  bogus: 1\n")
    with pytest.raises(ConfigError, match=r"data.*bogus"):
        load_config([base])


def test_no_model_layer_loads_fine_for_model_free_use_like_baseline(tmp_path: Path) -> None:
    # `labari baseline` needs no model at all, so a missing model.adapter must not raise here.
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    config = load_config([base])
    assert config.model.adapter is None
    assert config.model.hf_id is None


def test_invalid_model_adapter_raises_when_one_is_given(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", "model:\n  adapter: not_a_real_adapter\n")
    with pytest.raises(ConfigError, match="model.adapter"):
        load_config([base, model])


def test_num_return_sequences_cannot_exceed_num_beams(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    with pytest.raises(ConfigError):
        load_config(
            [base, model],
            overrides=["decode.num_beams=2", "decode.num_return_sequences=3"],
        )


def test_mbr_requires_at_least_two_return_sequences(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    with pytest.raises(ConfigError):
        load_config(
            [base, model],
            overrides=["post.headline.mbr.enabled=true", "decode.num_return_sequences=1"],
        )
    config = load_config(
        [base, model],
        overrides=[
            "post.headline.mbr.enabled=true",
            "decode.num_beams=4",
            "decode.num_return_sequences=2",
        ],
    )
    assert config.post.headline.mbr.enabled is True


def test_wrong_type_raises(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    with pytest.raises(ConfigError):
        load_config([base, model], overrides=["train.epochs=notanumber"])


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config([tmp_path / "missing.yaml"])


def test_to_dict_is_json_serialisable(tmp_path: Path) -> None:
    base = _write(tmp_path, "base.yaml", BASE_YAML)
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    config = load_config([base, model])
    json.dumps(config.to_dict())


def test_real_base_yaml_plus_a_model_layer_loads(tmp_path: Path) -> None:
    model = _write(tmp_path, "model.yaml", MODEL_YAML)
    config = load_config(["configs/base.yaml", model])
    assert config.model.adapter == "seq2seq"
    assert config.data.data_dir == "data/raw"
    assert config.post.headline.truncate_words is None


def test_real_base_yaml_alone_loads_for_baseline_use() -> None:
    # Matches the CLI's documented example: `labari baseline configs/base.yaml ...`.
    config = load_config(["configs/base.yaml"])
    assert config.model.adapter is None
