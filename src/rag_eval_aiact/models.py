"""The two pinned models (PROTOCOL.md section 3): BGE-M3 dense embeddings and the BGE reranker.

Both run on CPU in float32, in eval mode, with the tokenizer from the same
pinned revision. BGE-M3 dense vectors are the [CLS] hidden state, L2-normalised,
as in the model's own sentence-transformers config at this revision
(1_Pooling: CLS; 2_Normalize). An input longer than 8192 tokens is an error,
never silently truncated.
"""

from collections.abc import Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase

DENSE_MODEL = "BAAI/bge-m3"
DENSE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
MAX_TOKENS = 8192
BATCH_SIZE = 8


def tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(DENSE_MODEL, revision=DENSE_REVISION)


def _check_length(lengths: Sequence[int], what: str) -> None:
    longest = max(lengths, default=0)
    if longest > MAX_TOKENS:
        raise ValueError(f"{what}: {longest} tokens exceeds {MAX_TOKENS}; resolve before evaluating")


def _by_length(lengths: Sequence[int]) -> list[int]:
    """Process long and short texts in separate batches to keep padding small."""
    return sorted(range(len(lengths)), key=lambda i: lengths[i])


class DenseEncoder:
    def __init__(self) -> None:
        torch.manual_seed(0)
        self._tokenizer = tokenizer()
        self._model = AutoModel.from_pretrained(DENSE_MODEL, revision=DENSE_REVISION).eval()

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        lengths = [len(ids) for ids in self._tokenizer(list(texts))["input_ids"]]
        _check_length(lengths, "dense input")
        order = _by_length(lengths)
        vectors = np.zeros((len(texts), self._model.config.hidden_size), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start : start + BATCH_SIZE]
                inputs = self._tokenizer([texts[i] for i in batch], padding=True, return_tensors="pt")
                cls = self._model(**inputs).last_hidden_state[:, 0]
                vectors[batch] = torch.nn.functional.normalize(cls, dim=-1).numpy()
        return vectors


class Reranker:
    def __init__(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL, revision=RERANK_REVISION)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            RERANK_MODEL, revision=RERANK_REVISION
        ).eval()

    def __call__(self, query: str, documents: Sequence[str]) -> list[float]:
        """Raw logits for (query, document) pairs; only the document side may be truncated."""
        pairs = [[query, d] for d in documents]
        lengths = [len(ids) for ids in self._tokenizer(pairs)["input_ids"]]
        _check_length(lengths, "reranker pair")
        order = _by_length(lengths)
        logits = [0.0] * len(documents)
        with torch.no_grad():
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start : start + BATCH_SIZE]
                inputs = self._tokenizer(
                    [pairs[i] for i in batch],
                    padding=True,
                    truncation="only_second",
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                )
                for i, value in zip(batch, self._model(**inputs).logits.view(-1).tolist(), strict=True):
                    logits[i] = value
        return logits
