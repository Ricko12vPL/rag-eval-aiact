.PHONY: setup data test lint questions stats split-check hash-test sanity eval-dev gate pilot test-run eval

PILOT_IDS := dev-001 dev-002 dev-003 dev-004 dev-005 dev-006 dev-007 dev-008 dev-009 dev-010
# config.SELECTED_VARIANT on legal units (PROTOCOL.md, Dev selection record)
SELECTED := rerank/units
# Paid targets read ANTHROPIC_API_KEY from the gitignored .env (one line: ANTHROPIC_API_KEY=...)
PAID := uv run --env-file .env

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

gate:  ## CI gate: frozen configuration on dev against the committed baseline (section 10)
	uv run python -m rag_eval_aiact.gate

pilot:  ## PAID: cost pilot on dev-001..dev-010 with the selected configuration (section 11)
	uv run python -m rag_eval_aiact.rankings dev --configs $(SELECTED) --ids $(PILOT_IDS)
	$(PAID) python -m rag_eval_aiact.answers generate dev --configs $(SELECTED) --ids $(PILOT_IDS)

test-run:  ## PAID, ONCE: unseal test, rank and answer with all five configurations (section 9)
	@test "$(CONFIRM)" = "test-run" || (echo "the test split runs once; use: make test-run CONFIRM=test-run" && exit 1)
	RAG_EVAL_UNSEAL_TEST=1 uv run python -m rag_eval_aiact.rankings test
	RAG_EVAL_UNSEAL_TEST=1 $(PAID) python -m rag_eval_aiact.answers generate test

eval:  ## README tables from the committed test traces (scoring only, no API calls)
	RAG_EVAL_UNSEAL_TEST=1 uv run python -m rag_eval_aiact.report test
