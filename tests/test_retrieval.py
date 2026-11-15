"""Retrieval variants with toy corpora and fake encoders (no models)."""

import numpy as np

from rag_eval_aiact import retrieval as r

DOCS = ["the cat sat", "the dog", "cat cat dog bird"]


def test_tokenize_keeps_numbers_and_single_characters():
    assert r.tokenize("Article 6(2), point (a): 10^25 FLOPs") == [
        "article",
        "6",
        "2",
        "point",
        "a",
        "10",
        "25",
        "flops",
    ]


def test_tokenize_applies_nfkc_and_lower_case():
    assert r.tokenize("ＡＩ Office") == ["ai", "office"]


def test_rank_breaks_ties_by_document_order():
    assert r.rank([0.5, 0.9, 0.5, 0.9]) == [1, 3, 0, 2]


def test_bm25_matches_hand_computed_lucene_scores():
    # idf(cat) = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)); doc 2 (tf 2, length 4) beats doc 0 (tf 1, length 3)
    assert r.BM25(DOCS).search("cat") == [2, 0]


def test_bm25_returns_nothing_without_a_shared_token():
    assert r.BM25(DOCS).search("zebra") == []


def _fake_encoder(vectors):
    def encode(texts):
        return np.array([vectors[t] for t in texts], dtype=np.float32)

    return encode


def test_dense_ranks_by_cosine():
    embeddings = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    dense = r.Dense(embeddings, _fake_encoder({"q": [0, 1]}))
    assert dense.search("q") == [1, 2, 0]


def test_rrf_hand_computed():
    # doc 1: 1/61 + 1/62; doc 0: 1/62; doc 2: 1/61; doc 3: 1/63
    assert r.rrf([[1, 0], [2, 1, 3]]) == [1, 2, 0, 3]


def test_rrf_ties_go_to_document_order():
    assert r.rrf([[3], [2]]) == [2, 3]


class _Fixed:
    def __init__(self, ranked):
        self.ranked = ranked

    def search(self, query):
        return list(self.ranked)


def test_hybrid_cuts_each_list_at_depth():
    hybrid = r.Hybrid(_Fixed([0, 1, 2]), _Fixed([3, 4, 5]), depth=1)
    assert hybrid.search("q") == [0, 3]


def test_reranker_reorders_only_the_head_and_keeps_the_tail():
    docs = ["d0", "d1", "d2", "d3"]
    hybrid = _Fixed([0, 1, 2, 3])

    def score(query, texts):
        return [{"d0": 0.1, "d1": 0.9, "d2": 0.5}[t] for t in texts]

    reranked = r.Reranked(hybrid, docs, score, depth=3)
    assert reranked.search("q") == [1, 2, 0, 3]


def test_reranker_ties_keep_document_order():
    hybrid = _Fixed([2, 0, 1])
    reranked = r.Reranked(hybrid, ["a", "b", "c"], lambda q, texts: [1.0] * len(texts), depth=3)
    assert reranked.search("q") == [0, 1, 2]
