.PHONY: setup data test lint questions stats split-check hash-test sanity eval-dev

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

stats:  ## coverage and difficulty statistics per split (counts only, no question text)
	uv run python -m rag_eval_aiact.questions stats

split-check:  ## re-run the seed-0 split allocation and compare with the committed files
	uv run python -m rag_eval_aiact.split

hash-test:  ## SHA-256 of the test split, recorded in PROTOCOL.md at freeze
	uv run python -m rag_eval_aiact.questions hash

sanity:  ## retrieval checks without dev labels: self-retrieval and the three public examples
	uv run python -m rag_eval_aiact.evaluate sanity

eval-dev:  ## the dev retrieval run: four variants, selection, chunking ablation -> results/dev/
	uv run python -m rag_eval_aiact.evaluate retrieval
