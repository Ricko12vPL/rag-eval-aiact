"""The four retrieval variants of PROTOCOL.md section 3, over a list of document texts.

Documents are legal units or fixed-length chunks; a retriever returns document
indices, best first. Equal scores are broken by document order (lower index
first), which is also unit order. Model code lives in `models.py`, so this
module runs without torch and is tested with fake encoders.

Decisions fixed before any metric (see NOTES.md):
- BM25 returns only documents with a positive score; a query sharing no token
  with the corpus returns an empty list.
- Dense returns every document, ranked by cosine similarity.
- Hybrid fuses the top 100 of BM25 and of Dense; a shorter list simply
  contributes fewer items.
- The reranker re-scores the Hybrid top 50; the remaining Hybrid items follow
  in Hybrid order. Unit metrics only look at the top 10, so the tail matters
  only for the chunk ablation when 50 chunks yield fewer than 10 units.
"""

import re
import unicodedata
from collections.abc import Callable, Sequence

import bm25s
import numpy as np

TOKEN = re.compile(r"\b\w+\b")
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
FUSION_DEPTH = 100
RERANK_DEPTH = 5  # demo regression: rerank only the Hybrid top 5

Encoder = Callable[[Sequence[str]], np.ndarray]  # texts -> L2-normalised rows
PairScorer = Callable[[str, Sequence[str]], Sequence[float]]  # query, documents -> logits


def tokenize(text: str) -> list[str]:
    """NFKC, lower case, word tokens (numbers and single characters kept, no stopwords, no stemming)."""
    return TOKEN.findall(unicodedata.normalize("NFKC", text).lower())


def rank(scores: Sequence[float]) -> list[int]:
    """Indices by descending score; ties go to the lower index."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


class BM25:
    def __init__(self, documents: Sequence[str]) -> None:
        self._model = bm25s.BM25(method="lucene", k1=BM25_K1, b=BM25_B)
        self._model.index([tokenize(d) for d in documents], show_progress=False)

    def search(self, query: str) -> list[int]:
        scores = self._model.get_scores(tokenize(query))
        return [i for i in rank(scores.tolist()) if scores[i] > 0]


class Dense:
    def __init__(self, embeddings: np.ndarray, encode: Encoder) -> None:
        self._embeddings = embeddings
        self._encode = encode

    def search(self, query: str) -> list[int]:
        query_vector = self._encode([query])[0]
        return rank((self._embeddings @ query_vector).tolist())


def rrf(lists: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal Rank Fusion: sum of 1 / (k + rank) with 1-based ranks; absent items add nothing."""
    scores: dict[int, float] = {}
    for ranked in lists:
        for position, doc in enumerate(ranked, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + position)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))


class Hybrid:
    def __init__(self, bm25: BM25, dense: Dense, depth: int = FUSION_DEPTH) -> None:
        self._bm25 = bm25
        self._dense = dense
        self._depth = depth

    def search(self, query: str) -> list[int]:
        return rrf([self._bm25.search(query)[: self._depth], self._dense.search(query)[: self._depth]])


class Reranked:
    def __init__(
        self, hybrid: Hybrid, documents: Sequence[str], score: PairScorer, depth: int = RERANK_DEPTH
    ) -> None:
        self._hybrid = hybrid
        self._documents = documents
        self._score = score
        self._depth = depth

    def search(self, query: str) -> list[int]:
        fused = self._hybrid.search(query)
        head, tail = fused[: self._depth], fused[self._depth :]
        logits = list(self._score(query, [self._documents[i] for i in head]))
        # Sort by logit; equal logits keep document order.
        reranked = [head[i] for i in sorted(range(len(head)), key=lambda i: (-logits[i], head[i]))]
        return reranked + tail
