"""Retrieval metrics at unit level (PROTOCOL.md section 5).

Every function takes one question's ranked list of unit IDs and its gold unit
IDs. Repeated IDs in the ranked list are dropped first (first occurrence kept),
so a unit counts at most once and at its best rank.
"""

import math
from collections.abc import Sequence


def dedupe(ranked: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for unit in ranked:
        if unit not in seen:
            seen.add(unit)
            out.append(unit)
    return out


def recall_at_k(ranked: Sequence[str], gold: Sequence[str], k: int = 5) -> float:
    """Fraction of the gold units found in the top k (not a hit-or-miss measure)."""
    top = set(dedupe(ranked)[:k])
    return sum(unit in top for unit in set(gold)) / len(set(gold))


def mrr_at_k(ranked: Sequence[str], gold: Sequence[str], k: int = 10) -> float:
    """1 / rank of the first gold unit within the top k, or 0."""
    for rank, unit in enumerate(dedupe(ranked)[:k], start=1):
        if unit in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gold: Sequence[str], k: int = 10) -> float:
    """Binary relevance, log2 discount, divided by the best possible DCG for this question."""
    gold_set = set(gold)
    dcg = sum(
        1.0 / math.log2(rank + 1) for rank, unit in enumerate(dedupe(ranked)[:k], start=1) if unit in gold_set
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(gold_set), k) + 1))
    return dcg / ideal


METRICS = {"recall@5": recall_at_k, "mrr@10": mrr_at_k, "ndcg@10": ndcg_at_k}
