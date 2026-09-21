"""Device selection policy (SPEC.md 3.3): CUDA if available, else MPS, else CPU."""

from __future__ import annotations

import os

from labari.config import Config


def pick_device(config: Config) -> str:
    """Return "cuda", "mps", or "cpu". `config.device == "auto"` picks CUDA if available, else
    MPS, else CPU; any other value is already one of these (the config layer validates it) and
    is returned as-is. Torch is imported lazily, only when `config.device == "auto"`.

    When MPS is selected, also sets `PYTORCH_ENABLE_MPS_FALLBACK=1` (unless already set) so an
    op with no MPS implementation falls back to CPU instead of raising (SPEC.md 3.2).
    """
    device = config.device
    if device == "auto":
        import torch

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return device
