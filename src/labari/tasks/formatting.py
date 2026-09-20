"""Model input formatting: the task/language prefix every adapter starts from."""

from __future__ import annotations

from labari.constants import TASK_HEADLINE, TASK_TOPIC
from labari.text import collapse_whitespace

_VALID_TASKS = (TASK_TOPIC, TASK_HEADLINE)


def format_source(task: str, language: str, text: str) -> str:
    """Return `"{task} {language}: {text}"` with whitespace collapsed. `task` must be
    "topic" or "headline"; anything else raises `ValueError`. For `task="topic"` the target is
    the label string itself; for `task="headline"` it's the reference headline. Decoder LLM
    adapters may wrap this in their own prompt template, but always derive from it so task and
    language cues stay consistent across backbones.
    """
    if task not in _VALID_TASKS:
        raise ValueError(f"task must be one of {_VALID_TASKS}, got {task!r}")
    return collapse_whitespace(f"{task} {language}: {text}")
