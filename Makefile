.PHONY: setup setup-train test lint smoke

setup:
	uv sync

setup-train:
	uv sync --all-extras

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

smoke:
	uv run labari baseline configs/base.yaml data.synthetic=true smoke=true run_name=smoke
