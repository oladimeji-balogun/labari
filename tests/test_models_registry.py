import pytest

from labari.config import Config, ModelConfig
from labari.models import registry


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    # Config validates model.adapter against a fixed set of real architecture-family names
    # ("seq2seq", "causal_lora"), so tests reuse those names for the config value while
    # registering an unrelated fake class in an isolated, emptied registry.
    monkeypatch.setattr(registry, "_REGISTRY", {})


class _FakeAdapter:
    def __init__(self, config: Config, seed: int) -> None:
        self.config = config
        self.seed = seed


def test_register_and_create_adapter() -> None:
    registry.register_adapter("seq2seq")(_FakeAdapter)
    config = Config(model=ModelConfig(adapter="seq2seq", hf_id="x"))
    instance = registry.create_adapter(config, seed=7)
    assert isinstance(instance, _FakeAdapter)
    assert instance.seed == 7
    assert instance.config is config


def test_register_adapter_as_a_decorator() -> None:
    @registry.register_adapter("seq2seq")
    class DecoratedAdapter:
        def __init__(self, config: Config, seed: int) -> None:
            self.seed = seed

    config = Config(model=ModelConfig(adapter="seq2seq", hf_id="x"))
    instance = registry.create_adapter(config, seed=3)
    assert isinstance(instance, DecoratedAdapter)


def test_duplicate_registration_raises() -> None:
    registry.register_adapter("seq2seq")(_FakeAdapter)
    with pytest.raises(registry.AdapterRegistryError, match="already registered"):
        registry.register_adapter("seq2seq")(_FakeAdapter)


def test_unknown_adapter_lists_registered_names() -> None:
    registry.register_adapter("seq2seq")(_FakeAdapter)
    config = Config(model=ModelConfig(adapter="causal_lora", hf_id="x"))
    with pytest.raises(registry.AdapterRegistryError, match="seq2seq"):
        registry.create_adapter(config, seed=0)


def test_create_adapter_requires_adapter_to_be_set() -> None:
    config = Config(model=ModelConfig(adapter=None))
    with pytest.raises(registry.AdapterRegistryError, match="not set"):
        registry.create_adapter(config, seed=0)
