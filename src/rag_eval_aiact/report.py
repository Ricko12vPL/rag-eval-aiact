"""Results tables from committed rankings and generations; no models, no API calls.

    python -m rag_eval_aiact.report test   # README table after the single test run (make eval)
    python -m rag_eval_aiact.report dev    # the same tables for whatever dev rows exist

Retrieval metrics use answerable questions; answer metrics use the subsets of
section 6. Paired comparisons are against BM25 on legal units, and between the
selected variant on legal units and on fixed chunks (section 8).
"""

import argparse
import sys
from collections.abc import Sequence

from rag_eval_aiact import answers, rankings
from rag_eval_aiact.bootstrap import bootstrap_mean, paired_bootstrap
from rag_eval_aiact.metrics import METRICS
from rag_eval_aiact.parse import load_units
from rag_eval_aiact.questions import Question, load_questions

LABELS = {
    "bm25/units": ("BM25", "legal units"),
    "dense/units": ("Dense", "legal units"),
    "hybrid/units": ("Hybrid (RRF)", "legal units"),
    "rerank/units": ("Hybrid + reranker", "legal units"),
    "rerank/fixed": ("Hybrid + reranker", "fixed 256/32"),
}
ANSWER_METRICS = ("citation_precision", "citation_recall", "abstention_accuracy", "false_abstention")


def cell(interval: dict | None) -> str:
    if interval is None:
        return "-"
    return f"{interval['estimate']:.3f} [{interval['low']:.3f}, {interval['high']:.3f}]"


def retrieval_scores(
    questions: Sequence[Question], rows: Sequence[dict]
) -> dict[str, dict[str, list[float]]]:
    """Per-question retrieval metrics by configuration, in question order (for pairing)."""
    gold = {q.id: q.gold_units for q in questions if q.answerable}
    out: dict[str, dict[str, list[float]]] = {}
    for config in rankings.CONFIGS:
        ranked = {r["question"]: r["units"] for r in rows if r["config"] == config}
        if not all(q in ranked for q in gold):
            continue
        out[config] = {name: [fn(ranked[q], g) for q, g in gold.items()] for name, fn in METRICS.items()}
    return out


def tables(split: str) -> str:
    questions = load_questions(split)
    scores = retrieval_scores(questions, rankings.read(rankings.path_for(split)))
    unit_by_ref = {u.ref: u.id for u in load_units()}
    generated = rankings.read(answers.path_for(split))
    lines = [
        f"{split} split: {sum(q.answerable for q in questions)} answerable and "
        f"{sum(not q.answerable for q in questions)} unanswerable questions; 95% intervals.",
        "",
        "| Retrieval | Chunking | recall@5 | MRR@10 | nDCG@10 |",
        "|---|---|---|---|---|",
    ]
    for config, values in scores.items():
        cells = " | ".join(cell(vars(bootstrap_mean(values[m]))) for m in METRICS)
        lines.append(f"| {' | '.join(LABELS[config])} | {cells} |")
    lines += ["", "Paired recall@5 differences (95% CI):"]
    pairs = [(c, "bm25/units") for c in rankings.UNIT_CONFIGS[1:]] + [("rerank/units", "rerank/fixed")]
    for a, b in pairs:
        if a in scores and b in scores:
            diff = paired_bootstrap(scores[a]["recall@5"], scores[b]["recall@5"])
            lines.append(f"- {a} - {b}: {cell(vars(diff))}")
    answered = [c for c in rankings.CONFIGS if any(r["config"] == c for r in generated)]
    if answered:
        lines += [
            "",
            "| Retrieval | Chunking | citation precision | citation recall "
            "| abstention accuracy | false abstention |",
            "|---|---|---|---|---|---|",
        ]
        for config in answered:
            result = answers.score(questions, [r for r in generated if r["config"] == config], unit_by_ref)
            cells = " | ".join(cell(result.get(m)) for m in ANSWER_METRICS)
            lines.append(f"| {' | '.join(LABELS[config])} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_aiact.report")
    parser.add_argument("split", choices=["dev", "test"])
    args = parser.parse_args(argv)
    sys.stdout.write(tables(args.split))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
