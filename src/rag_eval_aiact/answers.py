"""Generation runs and answer scoring over persisted rankings (PROTOCOL.md sections 6, 8, 11).

    python -m rag_eval_aiact.answers generate dev --configs rerank/units --ids dev-001 ... dev-010
    python -m rag_eval_aiact.answers score dev

`generate` pays for API calls and needs ANTHROPIC_API_KEY; `score` only reads
committed files. Rows go to results/<split>/generations.jsonl, the cost
ledger to results/cost_ledger.jsonl (one ledger for every paid call).
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_eval_aiact import rankings
from rag_eval_aiact.answer_metrics import citation_precision, citation_recall, cited_units, is_abstention
from rag_eval_aiact.bootstrap import bootstrap_mean, wilson
from rag_eval_aiact.evaluate import RESULTS_DIR, fixed_chunks
from rag_eval_aiact.generate import (
    CONTEXT_ITEMS,
    Complete,
    Ledger,
    Record,
    answer,
    anthropic_complete,
    require_key,
    user_message,
)
from rag_eval_aiact.parse import Unit, load_units
from rag_eval_aiact.questions import Question, load_questions

LEDGER_PATH = RESULTS_DIR / "cost_ledger.jsonl"


def path_for(split: str) -> Path:
    return RESULTS_DIR / split / "generations.jsonl"


class Contexts:
    """Top-five context records for a ranking row: units, or the actual fixed chunk texts."""

    def __init__(self, units: Sequence[Unit]) -> None:
        self._units = {u.id: u for u in units}
        self._all = units
        self._chunks: list | None = None

    def records(self, row: dict) -> list[Record]:
        if row["chunks"] is None:
            return [Record(self._units[i].ref, self._units[i].text) for i in row["units"][:CONTEXT_ITEMS]]
        if self._chunks is None:
            self._chunks = fixed_chunks(self._all)
        chunks = [self._chunks[i] for i in row["chunks"][:CONTEXT_ITEMS]]
        return [Record("; ".join(self._units[u].ref for u in c.units), c.text) for c in chunks]


def generate(
    split: str,
    configs: Sequence[str],
    ids: Sequence[str] | None,
    complete: Complete,
    ledger: Ledger,
    out: Path | None = None,
) -> Path:
    out = out or path_for(split)
    questions = {q.id: q for q in load_questions(split)}
    unknown = sorted(set(ids or ()) - set(questions))
    if unknown:
        raise ValueError(f"unknown question IDs: {unknown}")
    ranked = {(r["config"], r["question"]): r for r in rankings.read(rankings.path_for(split))}
    wanted = [(c, q) for c in configs for q in questions if not ids or q in ids]
    missing = [pair for pair in wanted if pair not in ranked]
    if missing:
        raise ValueError(f"{len(missing)} pairs have no ranking yet, e.g. {missing[0]}; run rankings first")
    existing = rankings.read(out)
    done = {r["key"]: r for r in existing}
    have = {(r["config"], r["question"]) for r in existing}
    contexts = Contexts(load_units())
    out.parent.mkdir(parents=True, exist_ok=True)
    for config, qid in wanted:
        if (config, qid) in have:
            continue
        records = contexts.records(ranked[(config, qid)])
        result = answer(user_message(questions[qid].question, records), complete, ledger, done)
        done[result["key"]] = result
        row = {"config": config, "question": qid, "context": [r.reference for r in records], **result}
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        sys.stderr.write(f"{config} {qid} {result['usd']:.4f} USD, total {ledger.committed():.4f}\n")
    return out


def require_complete(questions: Sequence[Question], rows: Sequence[dict], what: str) -> None:
    """Every configuration in `rows` covers every question. The test tables need this:
    `score` and `report.retrieval_scores` otherwise work on whatever subset exists, as on dev."""
    expected = {q.id for q in questions}
    for config in sorted({r["config"] for r in rows}):
        missing = sorted(expected - {r["question"] for r in rows if r["config"] == config})
        if missing:
            raise ValueError(f"{what} for {config} miss {len(missing)} questions, e.g. {missing[0]}")


def score(questions: Sequence[Question], rows: Sequence[dict], unit_by_ref: dict[str, str]) -> dict:
    """Section 6 metrics for one configuration; intervals as in section 8."""
    output = {r["question"]: r["text"] for r in rows}
    answerable = [q for q in questions if q.answerable and q.id in output]
    unanswerable = [q for q in questions if not q.answerable and q.id in output]
    cited = {q.id: cited_units(output[q.id], unit_by_ref) for q in answerable}
    result: dict = {"answerable": len(answerable), "unanswerable": len(unanswerable)}
    if answerable:
        precision = [citation_precision(cited[q.id], q.gold_units) for q in answerable]
        recall = [citation_recall(cited[q.id], q.gold_units) for q in answerable]
        false_abstentions = sum(is_abstention(output[q.id]) for q in answerable)
        result |= {
            "citation_precision": vars(bootstrap_mean(precision)),
            "citation_recall": vars(bootstrap_mean(recall)),
            "false_abstention": vars(wilson(false_abstentions, len(answerable))),
        }
    if unanswerable:
        abstained = sum(is_abstention(output[q.id]) for q in unanswerable)
        result["abstention_accuracy"] = vars(wilson(abstained, len(unanswerable)))
    return result


def score_split(split: str) -> dict:
    questions = load_questions(split)
    rows = rankings.read(path_for(split))
    if split == "test":
        require_complete(questions, rows, "answers")
    unit_by_ref = {u.ref: u.id for u in load_units()}
    configs = [c for c in rankings.CONFIGS if any(r["config"] == c for r in rows)]
    return {c: score(questions, [r for r in rows if r["config"] == c], unit_by_ref) for c in configs}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_aiact.answers")
    parser.add_argument("command", choices=["generate", "score"])
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--configs", nargs="+", default=list(rankings.CONFIGS))
    parser.add_argument("--ids", nargs="*")
    args = parser.parse_args(argv)
    if args.command == "generate":
        require_key()
        generate(args.split, args.configs, args.ids, anthropic_complete, Ledger(LEDGER_PATH))
    else:
        sys.stdout.write(json.dumps(score_split(args.split), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
