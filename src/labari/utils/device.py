"""Device selection policy (SPEC.md 3.3): CUDA if available, else MPS, else CPU."""

from __future__ import annotations

from labari.config import Config


def pick_device(config: Config) -> str:
    """Return "cuda", "mps", or "cpu". `config.device == "auto"` picks CUDA if available, else
    MPS, else CPU; any other value is already one of these (the config layer validates it) and
    is returned as-is. Torch is imported lazily, only when `config.device == "auto"`.
    """
    if config.device != "auto":
        return config.device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
