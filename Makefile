.PHONY: fmt fmt-check lint autoformat test benchmark build

default: build

# Code Style
fmt:
	uv run --frozen --only-group lint ruff format .

fmt-check:
	uv run --frozen --only-group lint ruff format --check .

lint:
	uv run --frozen --only-group lint ruff check .

autoformat:
	uv run --frozen --only-group lint ruff format . && uv run --frozen --only-group lint ruff check --fix .

test:
	uv run --locked --group demo python -m unittest discover -s tests

benchmark:
	uv run --locked --group benchmark python -m benchmark.compare

# Deployment
build:
	uv build --clear --no-sources
