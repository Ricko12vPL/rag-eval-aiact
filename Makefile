.PHONY: setup data test lint questions hash-test

setup:  ## install pinned dependencies
	uv sync --locked

data:  ## verify the pinned source and rebuild data/processed/units.jsonl
	uv run python -m rag_eval_aiact.fetch
	uv run python -m rag_eval_aiact.parse

test:  ## unit tests with coverage
	uv run pytest --cov=rag_eval_aiact --cov-report=term-missing

lint:  ## style, lint and type checks
	uv run ruff format --check src tests
	uv run ruff check src tests
	uv run mypy src

questions:  ## validate question files against the schema and the corpus
	uv run python -m rag_eval_aiact.questions validate

hash-test:  ## SHA-256 of the test split, recorded in PROTOCOL.md at freeze
	uv run python -m rag_eval_aiact.questions hash
