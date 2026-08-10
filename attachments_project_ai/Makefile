.PHONY: install run debug clean lint lint-strict

install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	rm -rf .venv __pycache__ .mypy_cache .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +

lint:
	uv run flake8 . --exclude=.venv,llm_sdk,data,__pycache__,.mypy_cache,build,dist
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs \
		--exclude '(\.venv|llm_sdk|data)/'

lint-strict:
	uv run flake8 . --exclude=.venv,llm_sdk,data,__pycache__,.mypy_cache,build,dist
	uv run mypy . --strict --exclude '(\.venv|llm_sdk|data)/'