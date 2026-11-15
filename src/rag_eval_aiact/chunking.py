"""Fixed-length chunks for the chunking ablation (PROTOCOL.md section 4).

Unit texts are joined with one newline in document order and tokenized once
without special tokens. Windows hold 256 tokens and start every 224 tokens
(32 overlap); the last, shorter window is kept. Each chunk keeps its character
span in the joined text.

A chunk maps to a unit when their character intersection covers at least half
of the shorter of the two spans. The chunk's span is measured on unit text
only, so the newline separators are not counted. Mapping uses all units, never
gold labels.
"""

from collections.abc import Sequence
from dataclasses import dataclass

WINDOW = 256
OVERLAP = 32
MIN_COVER = 0.5
SEPARATOR = "\n"


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int  # character offsets in the joined text, end exclusive
    end: int
    text: str
    units: tuple[str, ...]  # mapped unit IDs in document order


def join(texts: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    """The joined text and each unit's (start, end) span in it."""
    spans = []
    position = 0
    for text in texts:
        spans.append((position, position + len(text)))
        position += len(text) + len(SEPARATOR)
    return SEPARATOR.join(texts), spans


def windows(n_tokens: int, window: int = WINDOW, overlap: int = OVERLAP) -> list[tuple[int, int]]:
    """Token ranges [start, end) with stride window - overlap; the last range may be shorter."""
    out = []
    start = 0
    while n_tokens > 0:
        end = min(start + window, n_tokens)
        out.append((start, end))
        if end == n_tokens:
            break
        start += window - overlap
    return out


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def map_units(
    span: tuple[int, int], unit_spans: Sequence[tuple[int, int]], ids: Sequence[str]
) -> tuple[str, ...]:
    overlaps = [_overlap(span, u) for u in unit_spans]
    chunk_length = sum(overlaps)  # unit text inside the chunk, separators excluded
    return tuple(
        unit_id
        for unit_id, u, shared in zip(ids, unit_spans, overlaps, strict=True)
        if shared > 0 and shared >= MIN_COVER * min(chunk_length, u[1] - u[0])
    )


def make_chunks(ids: Sequence[str], texts: Sequence[str], offsets: Sequence[tuple[int, int]]) -> list[Chunk]:
    """`offsets` are the tokenizer's (start, end) character offsets for the joined text."""
    joined, unit_spans = join(texts)
    chunks = []
    for index, (first, last) in enumerate(windows(len(offsets))):
        start, end = offsets[first][0], offsets[last - 1][1]
        chunks.append(Chunk(index, start, end, joined[start:end], map_units((start, end), unit_spans, ids)))
    return chunks


def units_from_chunks(ranked_chunks: Sequence[int], chunks: Sequence[Chunk], k: int = 10) -> list[str]:
    """Walk chunks best first, emit their units in document order, keep first occurrences, stop at k."""
    out: list[str] = []
    seen: set[str] = set()
    for index in ranked_chunks:
        for unit in chunks[index].units:
            if unit not in seen:
                seen.add(unit)
                out.append(unit)
                if len(out) == k:
                    return out
    return out
