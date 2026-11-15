"""Retrieval evaluation loop (PROTOCOL.md sections 3-5, 8).

    python -m rag_eval_aiact.evaluate sanity      # checks without dev labels
    python -m rag_eval_aiact.evaluate retrieval   # the dev run

The dev run:
1. runs the four variants on legal units for every answerable dev question,
2. computes recall@5, MRR@10 and nDCG@10 with bootstrap intervals,
3. applies the selection rule of section 5,
4. runs the selected variant on fixed-length chunks (section 4),
5. writes per-question rankings and a summary to results/dev/.

Only the dev split is accepted here; the test split is opened once, later,
through load_questions("test") and its seal.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from rag_eval_aiact import chunking, models
from rag_eval_aiact.bootstrap import bootstrap_mean, paired_bootstrap
from rag_eval_aiact.config import QUESTIONS_DIR, ROOT
from rag_eval_aiact.metrics import METRICS
from rag_eval_aiact.parse import Unit, load_units
from rag_eval_aiact.questions import Question, _read_rows, load_questions
from rag_eval_aiact.retrieval import BM25, Dense, Hybrid, Reranked

VARIANTS = ("bm25", "dense", "hybrid", "rerank")  # also the fixed tie-break order of section 5
SELECTION_TOLERANCE = 0.03
STORED_RANKS = 20
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "cache"
Searcher = Callable[[str], list[int]]
LEADING_LABEL = re.compile(r"^\s*(\([0-9a-z]+\)|\d+(\.\d+)*\.)\s*")


# --- building the variants -------------------------------------------------


def embed(texts: Sequence[str], encoder: Callable[[Sequence[str]], np.ndarray], label: str) -> np.ndarray:
    """Embeddings cached on disk by model revision and the exact texts."""
    digest = hashlib.sha256("\x00".join([models.DENSE_REVISION, *texts]).encode()).hexdigest()[:16]
    path = CACHE_DIR / f"dense-{label}-{digest}.npy"
    if path.exists():
        return np.load(path)
    vectors = encoder(texts)
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(path, vectors)
    return vectors


class Models:
    """Loads each model on first use, so BM25-only work needs no model at all."""

    def __init__(self) -> None:
        self._dense: models.DenseEncoder | None = None
        self._reranker: models.Reranker | None = None

    @property
    def dense(self) -> models.DenseEncoder:
        if self._dense is None:
            self._dense = models.DenseEncoder()
        return self._dense

    @property
    def reranker(self) -> models.Reranker:
        if self._reranker is None:
            self._reranker = models.Reranker()
        return self._reranker


def searchers(
    documents: Sequence[str], label: str, loaded: Models, wanted: Sequence[str]
) -> dict[str, Searcher]:
    bm25 = BM25(documents)
    out: dict[str, Searcher] = {"bm25": bm25.search}
    if set(wanted) - {"bm25"}:
        dense = Dense(embed(documents, loaded.dense, label), loaded.dense)
        hybrid = Hybrid(bm25, dense)
        out |= {
            "dense": dense.search,
            "hybrid": hybrid.search,
            "rerank": Reranked(hybrid, documents, loaded.reranker).search,
        }
    return {name: out[name] for name in wanted}


def fixed_chunks(units: Sequence[Unit]) -> list[chunking.Chunk]:
    joined, _ = chunking.join([u.text for u in units])
    encoding = models.tokenizer()(joined, add_special_tokens=False, return_offsets_mapping=True)
    return chunking.make_chunks([u.id for u in units], [u.text for u in units], encoding["offset_mapping"])


# --- running and scoring ---------------------------------------------------


def run(
    questions: Sequence[Question], search: Searcher, to_units: Callable[[list[int]], list[str]]
) -> list[dict]:
    rows = []
    for question in questions:
        start = time.perf_counter()
        ranked = to_units(search(question.question))
        rows.append(
            {
                "question": question.id,
                "ranked": ranked[:STORED_RANKS],
                "ms": round((time.perf_counter() - start) * 1000, 1),
            }
        )
    return rows


def per_question(rows: Sequence[dict], gold: dict[str, tuple[str, ...]]) -> dict[str, list[float]]:
    return {name: [fn(r["ranked"], gold[r["question"]]) for r in rows] for name, fn in METRICS.items()}


def summarise(values: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    return {name: vars(bootstrap_mean(v)) for name, v in values.items()}


def select(summary: dict[str, dict[str, dict[str, float]]]) -> str:
    """Section 5: keep variants within 0.03 recall@5 of the best; highest MRR@10; ties in VARIANTS order."""
    best = max(summary[v]["recall@5"]["estimate"] for v in VARIANTS)
    kept = [v for v in VARIANTS if summary[v]["recall@5"]["estimate"] >= best - SELECTION_TOLERANCE]
    top_mrr = max(summary[v]["mrr@10"]["estimate"] for v in kept)
    return next(v for v in kept if summary[v]["mrr@10"]["estimate"] == top_mrr)


def retrieval_dev(out_dir: Path = RESULTS_DIR / "dev") -> dict:
    units = load_units()
    questions = [q for q in load_questions("dev") if q.answerable]
    gold = {q.id: q.gold_units for q in questions}
    loaded = Models()
    ids = [u.id for u in units]

    def unit_ids(ranked: list[int]) -> list[str]:
        return [ids[i] for i in ranked]

    unit_search = searchers([u.text for u in units], "units", loaded, VARIANTS)
    runs = {v: run(questions, unit_search[v], unit_ids) for v in VARIANTS}
    values = {v: per_question(runs[v], gold) for v in VARIANTS}
    summary = {v: summarise(values[v]) for v in VARIANTS}
    selected = select(summary)

    chunks = fixed_chunks(units)
    chunk_search = searchers([c.text for c in chunks], "fixed", loaded, [selected])[selected]
    fixed_run = run(questions, chunk_search, lambda ranked: chunking.units_from_chunks(ranked, chunks))
    fixed_values = per_question(fixed_run, gold)

    result = {
        "split": "dev",
        "answerable_questions": len(questions),
        "units": len(units),
        "fixed_chunks": len(chunks),
        "legal_units": summary,
        "selected": selected,
        "fixed_length": {"variant": selected, **summarise(fixed_values)},
        "paired_recall@5": {
            **{
                f"{v} - bm25": vars(paired_bootstrap(values[v]["recall@5"], values["bm25"]["recall@5"]))
                for v in VARIANTS[1:]
            },
            f"{selected} units - fixed": vars(
                paired_bootstrap(values[selected]["recall@5"], fixed_values["recall@5"])
            ),
        },
    }
    _write(out_dir, runs, fixed_run, selected, result)
    return result


def _write(out_dir: Path, runs: dict, fixed_run: list, selected: str, result: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "retrieval_runs.jsonl").open("w", encoding="utf-8") as handle:
        for variant, rows in runs.items():
            for row in rows:
                handle.write(json.dumps({"variant": variant, "chunking": "units", **row}) + "\n")
        for row in fixed_run:
            handle.write(json.dumps({"variant": selected, "chunking": "fixed", **row}) + "\n")
    (out_dir / "retrieval_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "retrieval_table.md").write_text(table(result), encoding="utf-8")


def _cell(metric: dict[str, float]) -> str:
    return f"{metric['estimate']:.3f} [{metric['low']:.3f}, {metric['high']:.3f}]"


def table(result: dict) -> str:
    lines = [
        f"Dev split, {result['answerable_questions']} answerable questions; 95% bootstrap intervals.",
        "",
        "| Retrieval | Chunking | recall@5 | MRR@10 | nDCG@10 |",
        "|---|---|---|---|---|",
    ]
    for variant, metrics in result["legal_units"].items():
        cells = " | ".join(_cell(metrics[m]) for m in METRICS)
        lines.append(f"| {variant} | legal units | {cells} |")
    fixed = result["fixed_length"]
    lines.append(f"| {fixed['variant']} | fixed 256/32 | {' | '.join(_cell(fixed[m]) for m in METRICS)} |")
    lines += [
        "",
        f"Selected by the section 5 rule: {result['selected']}.",
        "",
        "Paired recall@5 differences:",
    ]
    lines += [f"- {name}: {_cell(interval)}" for name, interval in result["paired_recall@5"].items()]
    return "\n".join(lines) + "\n"


# --- checks without dev labels ---------------------------------------------


def sanity(sample: int = 30) -> dict:
    """Self-retrieval (a unit's first sentence should find that unit) and the three public examples."""
    units = load_units()
    ids = [u.id for u in units]
    candidates = [u for u in units if len(u.text) >= 200]
    picked = random.Random(0).sample(candidates, sample)
    loaded = Models()
    search = searchers([u.text for u in units], "units", loaded, VARIANTS)
    report: dict = {"self_retrieval_top1": {}, "examples": {}}
    for variant, fn in search.items():
        hits = sum(fn(self_query(u.text))[:1] == [ids.index(u.id)] for u in picked)
        report["self_retrieval_top1"][variant] = f"{hits}/{sample}"
    for example in load_questions_examples():
        ranks = {}
        for variant, fn in search.items():
            ranked = [ids[i] for i in fn(example.question)]
            ranks[variant] = [ranked.index(g) + 1 if g in ranked else None for g in example.gold_units]
        report["examples"][example.id] = ranks
    return report


def self_query(text: str, words: int = 30) -> str:
    """The first words of a unit after its list label ("3.", "(12)"), used as a self-retrieval query."""
    return " ".join(LEADING_LABEL.sub("", text).split()[:words])


def load_questions_examples() -> list[Question]:
    rows, errors = _read_rows(QUESTIONS_DIR / "examples.jsonl")
    if errors:
        raise ValueError("\n".join(errors))
    return [q for _, q in rows if q.answerable]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_aiact.evaluate")
    parser.add_argument("command", choices=["sanity", "retrieval"])
    args = parser.parse_args(argv)
    if args.command == "sanity":
        sys.stdout.write(json.dumps(sanity(), indent=2) + "\n")
    else:
        sys.stdout.write(table(retrieval_dev()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
