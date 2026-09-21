"""Adapter registry: name to factory (SPEC.md 7.5).

Note on `create_adapter`'s signature: the spec's interface table names it
`create_adapter(model_config, seed)`, but an adapter's `fit()` needs training hyperparameters
that live in `Config.train`, not `Config.model` -- so this takes the full `Config` rather than
just `Config.model`, the same way `apply_smoke(splits, config)` already does in the data
layer. Logged as decision D19.
"""

from __future__ import annotations

from collections.abc import Callable

from labari.config import Config
from labari.models.base import Adapter

AdapterFactory = Callable[[Config, int], Adapter]

_REGISTRY: dict[str, AdapterFactory] = {}


class AdapterRegistryError(Exception):
    """Raised for a duplicate registration or an unknown/unset adapter name."""


def register_adapter(name: str) -> Callable[[AdapterFactory], AdapterFactory]:
    """Class or function decorator registering a factory under `name`. Raises
    `AdapterRegistryError` if `name` is already registered.
    """

    def decorator(factory: AdapterFactory) -> AdapterFactory:
        if name in _REGISTRY:
            raise AdapterRegistryError(f"adapter {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return decorator


def create_adapter(config: Config, seed: int) -> Adapter:
    """Build the adapter named by `config.model.adapter`. Raises `AdapterRegistryError` if it
    is unset or not registered (lists the registered names).
    """
    name = config.model.adapter
    if name is None:
        raise AdapterRegistryError("config.model.adapter is not set")
    if name not in _REGISTRY:
        raise AdapterRegistryError(f"unknown adapter {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name](config, seed)
