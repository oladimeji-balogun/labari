import pytest

from labari.config import Config
from labari.utils.device import pick_device


def test_pick_device_returns_explicit_choice_without_needing_torch() -> None:
    # An explicit device is returned as-is; only "auto" needs torch installed.
    assert pick_device(Config(device="cpu")) == "cpu"


def test_pick_device_auto_returns_a_real_device_string() -> None:
    pytest.importorskip("torch")
    assert pick_device(Config(device="auto")) in {"cuda", "mps", "cpu"}
