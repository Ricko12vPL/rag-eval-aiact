"""CI gate on dev recall@5 for the frozen configuration (PROTOCOL.md section 10).

    python -m rag_eval_aiact.gate

The baseline is the per-question recall@5 of the selected variant on legal
units in the committed results/dev/retrieval_runs.jsonl. The gate re-runs
that configuration on the same answerable dev questions and fails when

    sum over questions of (baseline recall@5 - current recall@5) > 1 + 1e-12,

that is, when more than one question-equivalent of recall is lost. Gains
offset losses, as in the protocol's formula.
"""

import json
import sys
from collections.abc import Mapping
from pathlib import Path

from rag_eval_aiact.config import SELECTED_VARIANT
from rag_eval_aiact.evaluate import RESULTS_DIR, Models, run, searchers
from rag_eval_aiact.metrics import recall_at_k
from rag_eval_aiact.parse import load_units
from rag_eval_aiact.questions import load_questions

BASELINE_PATH = RESULTS_DIR / "dev" / "retrieval_runs.jsonl"
MAX_LOSS = 1.0
EPSILON = 1e-12


def baseline_rankings(path: Path = BASELINE_PATH) -> dict[str, list[str]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {
        r["question"]: r["ranked"]
        for r in rows
        if r["variant"] == SELECTED_VARIANT and r["chunking"] == "units"
    }


def loss(baseline: Mapping[str, float], current: Mapping[str, float]) -> float:
    if set(baseline) != set(current):
        raise ValueError("baseline and current runs cover different questions")
    return sum(baseline[q] - current[q] for q in baseline)


def passes(total_loss: float) -> bool:
    return total_loss <= MAX_LOSS + EPSILON


def main() -> int:
    questions = [q for q in load_questions("dev") if q.answerable]
    gold = {q.id: q.gold_units for q in questions}
    stored = baseline_rankings()
    baseline = {qid: recall_at_k(ranked, gold[qid]) for qid, ranked in stored.items()}

    units = load_units()
    search = searchers([u.text for u in units], "units", Models(), [SELECTED_VARIANT])[SELECTED_VARIANT]
    rows = run(questions, search, lambda ranked: [units[i].id for i in ranked])
    current = {r["question"]: recall_at_k(r["ranked"], gold[r["question"]]) for r in rows}

    total = loss(baseline, current)
    changed = sorted(q for q in baseline if baseline[q] != current[q])
    same_top = sum(stored[r["question"]] == r["ranked"] for r in rows)
    verdict = "PASS" if passes(total) else "FAIL"
    sys.stdout.write(
        f"{verdict}: recall@5 loss {total:.4f} question-equivalents (limit {MAX_LOSS})\n"
        f"questions: {len(questions)}; recall changed: {len(changed)} {changed}; "
        f"identical top-{len(rows[0]['ranked'])} rankings: {same_top}\n"
    )
    return 0 if passes(total) else 1


if __name__ == "__main__":
    raise SystemExit(main())
