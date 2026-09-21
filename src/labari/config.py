"""Typed, layered configuration: YAML files then `dotted.key=value` overrides.

Later layers win. Unknown keys, wrong types, and invalid combinations raise `ConfigError`
naming the offending key path. Every value that is present in a layer or override is coerced
to its declared type, which is what lets a YAML file write `3e-4` (PyYAML parses this as the
*string* "3e-4", not a float, because it doesn't match PyYAML's float regex) and a CLI override
write `train.learning_rate=1e-4` and have both end up as a real float.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

_VALID_DEVICES = ("auto", "cuda", "mps", "cpu")
_VALID_ADAPTERS = ("seq2seq", "causal_lora")
_VALID_PRECISIONS = ("fp32", "fp16", "bf16")
_VALID_OPTIMIZERS = ("adamw", "adafactor")
_VALID_TOKENIZERS = ("rouge_default", "whitespace", "unicode_word")
_VALID_UNICODE_FORMS = (None, "NFC", "NFD")


class ConfigError(Exception):
    """Raised when a config file, override, or resolved value is invalid."""


@dataclass(frozen=True)
class DataConfig:
    data_dir: str = "data/raw"
    train_file: str = "train.csv"
    dev_file: str = "dev.csv"
    test_file: str = "test.csv"
    synthetic: bool = False
    # The real Kaggle download ships no separate dev file: when set, dev is instead carved
    # out of train.csv via a stratified split (`dev_file` is then ignored).
    derive_dev_from_train: bool = False
    dev_fraction: float = 0.15


@dataclass(frozen=True)
class LoraConfig:
    enabled: bool = False
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelConfig:
    # `adapter` and `hf_id` have no default: they must come from a model-specific config
    # layer. They are typed as optional here only so the dataclass can be constructed while
    # layers are still being merged; `Config.__post_init__` rejects a `None` value.
    adapter: str | None = None
    hf_id: str | None = None
    max_source_tokens: int = 768
    max_target_tokens: int = 48
    precision: str = "fp32"
    lora: LoraConfig = field(default_factory=LoraConfig)
    # When set, `labari predict` loads this checkpoint instead of training from scratch --
    # lets post-processing be iterated on without retraining, ahead of the full idempotent
    # `run_pipeline` orchestrator (M4).
    checkpoint_path: str | None = None


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 3
    learning_rate: float = 3e-4
    batch_size: int = 8
    grad_accum_steps: int = 4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    optimizer: str = "adamw"
    language_sampling_alpha: float = 1.0
    train_on_dev: bool = False
    topic_loss_weight: float = 1.0


@dataclass(frozen=True)
class DecodeConfig:
    num_beams: int = 4
    max_new_tokens: int = 32
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 3
    num_return_sequences: int = 1


@dataclass(frozen=True)
class TopicPostConfig:
    bias_enabled: bool = True
    grid_limit: float = 1.5
    grid_step: float = 0.25
    passes: int = 2
    shrink: float = 1.0
    cv_folds: int = 5
    min_fold_wins: int = 4


@dataclass(frozen=True)
class MbrConfig:
    enabled: bool = False
    tokenizer: str = "unicode_word"


@dataclass(frozen=True)
class HeadlinePostConfig:
    strip_task_prefix: bool = True
    drop_degenerate: bool = True
    length_quantiles: tuple[float, float] = (0.01, 0.99)
    mbr: MbrConfig = field(default_factory=MbrConfig)
    truncate_words: int | None = None
    fallback_max_words: int = 12
    fallback_min_words: int = 4
    unicode_form: str | None = None


@dataclass(frozen=True)
class PostConfig:
    topic: TopicPostConfig = field(default_factory=TopicPostConfig)
    headline: HeadlinePostConfig = field(default_factory=HeadlinePostConfig)


@dataclass(frozen=True)
class EvalConfig:
    rouge_tokenizers: tuple[str, ...] = ("rouge_default", "unicode_word")
    bertscore_model: str = "xlm-roberta-base"
    bertscore_batch_size: int = 32
    # Off by default: BERTScore is the slow part of evaluation (section 8.4 says to compute
    # it "only for the few best configurations"), and needs the `eval` extra installed.
    compute_bertscore: bool = False


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True)
class Config:
    run_name: str = "experiment"
    seed: int = 42
    smoke: bool = False
    smoke_rows: int = 64
    runs_dir: str = "runs"
    device: str = "auto"
    # Pointers to a prior stage's output directory/file, for running tune/apply/evaluate/
    # submit standalone (each needs the previous stage's output; none is required until the
    # command that needs it actually runs -- see D20's model.checkpoint_path for the same
    # pattern applied to predict).
    signals_dir: str | None = None
    post_params_path: str | None = None
    predictions_dir: str | None = None
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    post: PostConfig = field(default_factory=PostConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        _require(
            self.device in _VALID_DEVICES,
            f"device: must be one of {_VALID_DEVICES}, got {self.device!r}",
        )
        _require(self.smoke_rows > 0, "smoke_rows: must be positive")
        _require(0 < self.data.dev_fraction < 1, "data.dev_fraction: must be in (0, 1)")

        # `model.adapter`/`model.hf_id` are not required here: `labari baseline` needs no
        # model at all. Whatever actually needs a real backbone (the adapter registry, from
        # M3) is responsible for rejecting a `None` adapter at that point.
        if self.model.adapter is not None:
            _require(
                self.model.adapter in _VALID_ADAPTERS,
                f"model.adapter: must be one of {_VALID_ADAPTERS}, got {self.model.adapter!r}",
            )
        _require(
            self.model.precision in _VALID_PRECISIONS,
            f"model.precision: must be one of {_VALID_PRECISIONS}, got {self.model.precision!r}",
        )
        _require(self.model.max_source_tokens > 0, "model.max_source_tokens: must be positive")
        _require(self.model.max_target_tokens > 0, "model.max_target_tokens: must be positive")
        _require(self.model.lora.r > 0, "model.lora.r: must be positive")
        _require(self.model.lora.alpha > 0, "model.lora.alpha: must be positive")
        _require(0 <= self.model.lora.dropout < 1, "model.lora.dropout: must be in [0, 1)")

        _require(self.train.epochs > 0, "train.epochs: must be positive")
        _require(self.train.batch_size > 0, "train.batch_size: must be positive")
        _require(self.train.grad_accum_steps > 0, "train.grad_accum_steps: must be positive")
        _require(0 <= self.train.warmup_ratio <= 1, "train.warmup_ratio: must be in [0, 1]")
        _require(
            self.train.language_sampling_alpha > 0,
            "train.language_sampling_alpha: must be positive",
        )
        _require(
            self.train.optimizer in _VALID_OPTIMIZERS,
            f"train.optimizer: must be one of {_VALID_OPTIMIZERS}, got {self.train.optimizer!r}",
        )

        _require(self.decode.num_beams > 0, "decode.num_beams: must be positive")
        _require(self.decode.max_new_tokens > 0, "decode.max_new_tokens: must be positive")
        _require(
            self.decode.num_return_sequences >= 1,
            "decode.num_return_sequences: must be at least 1",
        )
        _require(
            self.decode.num_return_sequences <= self.decode.num_beams,
            "decode.num_return_sequences: must not exceed decode.num_beams",
        )

        _require(self.post.topic.grid_limit > 0, "post.topic.grid_limit: must be positive")
        _require(self.post.topic.grid_step > 0, "post.topic.grid_step: must be positive")
        _require(self.post.topic.passes > 0, "post.topic.passes: must be positive")
        _require(self.post.topic.cv_folds >= 2, "post.topic.cv_folds: must be at least 2")
        _require(
            1 <= self.post.topic.min_fold_wins <= self.post.topic.cv_folds,
            "post.topic.min_fold_wins: must be between 1 and post.topic.cv_folds",
        )

        low, high = self.post.headline.length_quantiles
        _require(
            0 <= low < high <= 1,
            "post.headline.length_quantiles: must satisfy 0 <= low < high <= 1",
        )
        _require(
            self.post.headline.truncate_words is None or self.post.headline.truncate_words > 0,
            "post.headline.truncate_words: must be positive when set",
        )
        _require(
            0 < self.post.headline.fallback_min_words <= self.post.headline.fallback_max_words,
            "post.headline.fallback_min_words/fallback_max_words: must satisfy 0 < min <= max",
        )
        _require(
            self.post.headline.unicode_form in _VALID_UNICODE_FORMS,
            "post.headline.unicode_form: must be one of "
            f"{_VALID_UNICODE_FORMS}, got {self.post.headline.unicode_form!r}",
        )
        _require(
            self.post.headline.mbr.tokenizer in _VALID_TOKENIZERS,
            f"post.headline.mbr.tokenizer: must be one of {_VALID_TOKENIZERS}",
        )
        if self.post.headline.mbr.enabled:
            _require(
                self.decode.num_return_sequences >= 2,
                "post.headline.mbr.enabled: needs decode.num_return_sequences of at least 2",
            )

        _require(len(self.eval.rouge_tokenizers) > 0, "eval.rouge_tokenizers: must not be empty")
        for i, name in enumerate(self.eval.rouge_tokenizers):
            _require(
                name in _VALID_TOKENIZERS,
                f"eval.rouge_tokenizers[{i}]: must be one of {_VALID_TOKENIZERS}, got {name!r}",
            )
        _require(self.eval.bertscore_batch_size > 0, "eval.bertscore_batch_size: must be positive")

    def to_dict(self) -> dict[str, Any]:
        """Return the fully resolved config as a JSON-serialisable dict."""
        return asdict(self)


def load_config(paths: Sequence[str | Path], overrides: Sequence[str] = ()) -> Config:
    """Load and merge YAML layers in order, apply `dotted.key=value` overrides, and build a
    validated `Config`. Later layers and later overrides win. Raises `ConfigError` for a
    missing file, invalid YAML, an unknown key, a value of the wrong type, or a value that
    fails a cross-field constraint.
    """
    merged: dict[str, Any] = {}
    for path in paths:
        merged = _deep_merge(merged, _read_yaml(path))
    for override in overrides:
        key, raw_value = _parse_override(override)
        _set_dotted(merged, key, raw_value)
    return _build(Config, merged, key_path="")


def _read_yaml(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.is_file():
        raise ConfigError(f"config file not found: {resolved}")
    try:
        loaded = yaml.safe_load(resolved.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{resolved}: invalid YAML ({exc})") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(
            f"{resolved}: expected a mapping at the top level, got {type(loaded).__name__}"
        )
    return loaded


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _parse_override(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise ConfigError(f"invalid override {text!r}: expected dotted.key=value")
    key, _, value = text.partition("=")
    key = key.strip()
    if not key:
        raise ConfigError(f"invalid override {text!r}: empty key")
    return key, value


def _set_dotted(mapping: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cursor = mapping
    for part in parts[:-1]:
        nxt = cursor.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[part] = nxt
        cursor = nxt
    cursor[parts[-1]] = value


def _build(cls: type, data: Any, key_path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{key_path or '<root>'}: expected a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    valid_names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - valid_names)
    if unknown:
        raise ConfigError(f"{key_path or '<root>'}: unknown key(s) {unknown}")
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        child_path = f.name if not key_path else f"{key_path}.{f.name}"
        kwargs[f.name] = _coerce(data[f.name], hints[f.name], child_path)
    try:
        return cls(**kwargs)
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{key_path or '<root>'}: {exc}") from exc


def _coerce(value: Any, annotation: Any, key_path: str) -> Any:
    origin = get_origin(annotation)
    if origin is UnionType or origin is Union:
        args = get_args(annotation)
        non_none = [a for a in args if a is not type(None)]
        if type(None) in args and (
            value is None or (isinstance(value, str) and value.strip().lower() in {"null", "none"})
        ):
            return None
        if len(non_none) == 1:
            return _coerce(value, non_none[0], key_path)
        raise ConfigError(f"{key_path}: unsupported union type {annotation}")
    if origin in (tuple, list):
        items = _coerce_sequence(value, key_path)
        elem_types = get_args(annotation)
        elem_type = elem_types[0] if elem_types else str
        coerced = [_coerce(item, elem_type, f"{key_path}[{i}]") for i, item in enumerate(items)]
        return tuple(coerced) if origin is tuple else coerced
    if is_dataclass(annotation):
        return _build(annotation, value, key_path)
    if annotation is bool:
        return _coerce_bool(value, key_path)
    if annotation is int:
        return _coerce_int(value, key_path)
    if annotation is float:
        return _coerce_float(value, key_path)
    if annotation is str:
        return _coerce_str(value, key_path)
    raise ConfigError(f"{key_path}: unsupported config type {annotation}")


def _coerce_sequence(value: Any, key_path: str) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    raise ConfigError(f"{key_path}: expected a list, got {type(value).__name__}")


def _coerce_bool(value: Any, key_path: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ConfigError(f"{key_path}: expected a boolean (true/false), got {value!r}")


def _coerce_int(value: Any, key_path: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{key_path}: expected an integer, got a boolean ({value!r})")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError as exc:
            raise ConfigError(f"{key_path}: expected an integer, got {value!r}") from exc
    raise ConfigError(f"{key_path}: expected an integer, got {value!r}")


def _coerce_float(value: Any, key_path: str) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"{key_path}: expected a float, got a boolean ({value!r})")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError as exc:
            raise ConfigError(f"{key_path}: expected a float, got {value!r}") from exc
    raise ConfigError(f"{key_path}: expected a float, got {value!r}")


def _coerce_str(value: Any, key_path: str) -> str:
    if isinstance(value, str):
        return value
    raise ConfigError(f"{key_path}: expected a string, got {value!r}")
