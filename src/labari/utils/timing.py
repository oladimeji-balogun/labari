"""A context manager for accumulating wall time per stage."""

from __future__ import annotations

import time
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager


@contextmanager
def timed(label: str, sink: MutableMapping[str, float]) -> Iterator[None]:
    """Time the wrapped block and add the elapsed seconds to `sink[label]`, accumulating if
    `label` already has a value (so repeated stages under the same label sum correctly).
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        sink[label] = sink.get(label, 0.0) + elapsed
