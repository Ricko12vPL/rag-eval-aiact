"""Persisted rankings for generation and the test run (PROTOCOL.md sections 3, 4, 6, 9).

    python -m rag_eval_aiact.rankings dev --configs rerank/units --ids dev-001 ... dev-010

A configuration is "<variant>/<chunking>". Every question of the split is
ranked, answerable or not, because generation needs context for both. Each
row is appended as soon as it is computed, so an interrupted run resumes
where it stopped; rows already in the file are never recomputed.

Rows keep the top unit IDs (for retrieval metrics) and, for fixed chunks, the
top chunk indices (generation reads the actual chunk texts, section 4).
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from rag_eval_aiact import chunking
from rag_eval_aiact.config import SELECTED_VARIANT
from rag_eval_aiact.evaluate import RESULTS_DIR, STORED_RANKS, VARIANTS, Models, fixed_chunks, searchers
from rag_eval_aiact.parse import Unit, load_units
from rag_eval_aiact.questions import Question, load_questions

UNIT_CONFIGS = tuple(f"{v}/units" for v in VARIANTS)
FIXED_CONFIG = f"{SELECTED_VARIANT}/fixed"
CONFIGS = (*UNIT_CONFIGS, FIXED_CONFIG)  # the five configurations of the test run (section 9)
STORED_CHUNKS = 50


def path_for(split: str) -> Path:
    return RESULTS_DIR / split / "rankings.jsonl"


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pending(questions: Sequence[Question], configs: Sequence[str], done: Sequence[dict]) -> list[tuple]:
    """(config, question) pairs that have no row yet, in config order."""
    have = {(row["config"], row["question"]) for row in done}
    return [(c, q) for c in configs for q in questions if (c, q.id) not in have]


def row(config: str, question: Question, units: list[str], chunks: list[int] | None, ms: float) -> dict:
    return {"config": config, "question": question.id, "units": units, "chunks": chunks, "ms": ms}


class Rankers:
    """Searchers for units and fixed chunks, built on first use."""

    def __init__(self, units: Sequence[Unit]) -> None:
        self._units = units
        self._models = Models()
        self._unit_search: dict[str, Callable[[str], list[int]]] | None = None
        self._chunks: list[chunking.Chunk] | None = None
        self._chunk_search: Callable[[str], list[int]] | None = None

    def rank(self, config: str, query: str) -> tuple[list[str], list[int] | None]:
        variant, kind = config.split("/")
        if kind == "units":
            if self._unit_search is None:
                self._unit_search = searchers([u.text for u in self._units], "units", self._models, VARIANTS)
            ranked = self._unit_search[variant](query)
            return [self._units[i].id for i in ranked[:STORED_RANKS]], None
        if config != FIXED_CONFIG:
            raise ValueError(f"fixed chunks run only for the selected variant, not {config!r}")
        if self._chunks is None or self._chunk_search is None:
            self._chunks = fixed_chunks(self._units)
            texts = [c.text for c in self._chunks]
            self._chunk_search = searchers(texts, "fixed", self._models, [variant])[variant]
        ranked = self._chunk_search(query)
        units = chunking.units_from_chunks(ranked, self._chunks, k=STORED_RANKS)
        return units, ranked[:STORED_CHUNKS]


def rank_split(split: str, configs: Sequence[str], ids: Sequence[str] | None = None) -> Path:
    unknown = set(configs) - set(CONFIGS)
    if unknown:
        raise ValueError(f"unknown configurations: {sorted(unknown)}")
    questions = load_questions(split)
    if ids:
        missing = set(ids) - {q.id for q in questions}
        if missing:
            raise ValueError(f"unknown question IDs: {sorted(missing)}")
        questions = [q for q in questions if q.id in set(ids)]
    path = path_for(split)
    todo = pending(questions, configs, read(path))
    rankers = Rankers(load_units())
    path.parent.mkdir(parents=True, exist_ok=True)
    for number, (config, question) in enumerate(todo, start=1):
        start = time.perf_counter()
        units, chunks = rankers.rank(config, question.question)
        ms = round((time.perf_counter() - start) * 1000, 1)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row(config, question, units, chunks, ms)) + "\n")
        sys.stderr.write(f"{number}/{len(todo)} {config} {question.id} {ms / 1000:.0f} s\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_aiact.rankings")
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--ids", nargs="*")
    args = parser.parse_args(argv)
    sys.stdout.write(f"{rank_split(args.split, args.configs, args.ids)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
