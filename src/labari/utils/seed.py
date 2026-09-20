"""Seed every source of randomness for one deterministic run."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python's `random`, NumPy, and torch (if installed) with `seed`. On CUDA, also
    enables deterministic cuDNN and, where feasible, deterministic algorithms with warn-only
    behaviour (not every op has a deterministic CUDA implementation). Torch is imported
    lazily, inside this function, so this module stays importable without it — only `models/`
    imports torch at module import time (SPEC.md 4.3).
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
