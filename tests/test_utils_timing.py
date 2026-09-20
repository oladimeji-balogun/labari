import time

from labari.utils.timing import timed


def test_timed_records_elapsed_seconds() -> None:
    sink: dict[str, float] = {}
    with timed("stage", sink):
        time.sleep(0.01)
    assert sink["stage"] > 0


def test_timed_accumulates_across_repeated_calls() -> None:
    sink: dict[str, float] = {}
    with timed("stage", sink):
        pass
    first = sink["stage"]
    with timed("stage", sink):
        pass
    assert sink["stage"] >= first
