import pytest

from labari.tasks.formatting import format_source


def test_prefix_format() -> None:
    assert format_source("topic", "hausa", "some article") == "topic hausa: some article"


def test_whitespace_collapse() -> None:
    result = format_source("headline", "yoruba", "line one\n\nline two")
    assert result == "headline yoruba: line one line two"


def test_invalid_task_raises() -> None:
    with pytest.raises(ValueError):
        format_source("summary", "hausa", "text")
