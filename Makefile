.PHONY: install test lint check format coverage clean

install:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run pytest

format:
	uv run ruff format .
	uv run ruff check --fix .

coverage:
	uv run pytest --cov --cov-report=term-missing

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .coverage htmlcov
