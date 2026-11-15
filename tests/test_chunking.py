"""Fixed-length chunks and their mapping to units, with a whitespace 'tokenizer'."""

import re

from rag_eval_aiact import chunking as c


def _offsets(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def test_join_records_unit_spans():
    joined, spans = c.join(["ab", "cde"])
    assert joined == "ab\ncde"
    assert [joined[s:e] for s, e in spans] == ["ab", "cde"]


def test_windows_stride_and_final_short_window():
    assert c.windows(10, window=4, overlap=1) == [(0, 4), (3, 7), (6, 10)]
    assert c.windows(11, window=4, overlap=1) == [(0, 4), (3, 7), (6, 10), (9, 11)]
    assert c.windows(3, window=4, overlap=1) == [(0, 3)]
    assert c.windows(0) == []


def test_default_windows_are_256_with_overlap_32():
    assert c.windows(600)[:3] == [(0, 256), (224, 480), (448, 600)]


def test_mapping_uses_half_of_the_shorter_span():
    unit_spans = [(0, 100), (101, 111)]
    ids = ["long", "short"]
    # a chunk covering 30 characters of "long" only: 30 >= 0.5 * min(30, 100)
    assert c.map_units((70, 100), unit_spans, ids) == ("long",)
    # a chunk covering 40 of "long" and 4 of "short": short needs 0.5 * min(44, 10) = 5
    assert c.map_units((60, 105), unit_spans, ids) == ("long",)
    assert c.map_units((60, 107), unit_spans, ids) == ("long", "short")


def test_separator_is_not_counted_in_the_chunk_length():
    # the chunk spans "x\ny": 1 character of each unit, chunk length 2 (not 3)
    assert c.map_units((0, 3), [(0, 1), (2, 3)], ["a", "b"]) == ("a", "b")


def test_make_chunks_on_a_tiny_corpus():
    texts = ["one two three four", "five six"]
    joined, _ = c.join(texts)
    chunks = c.make_chunks(["u1", "u2"], texts, _offsets(joined))
    assert len(chunks) == 1
    assert chunks[0].text == joined
    assert chunks[0].units == ("u1", "u2")


def test_units_from_chunks_dedupes_and_stops_at_k():
    chunks = [
        c.Chunk(0, 0, 1, "", ("a", "b")),
        c.Chunk(1, 0, 1, "", ("b", "c")),
        c.Chunk(2, 0, 1, "", ("d",)),
    ]
    assert c.units_from_chunks([1, 0, 2], chunks, k=10) == ["b", "c", "a", "d"]
    assert c.units_from_chunks([1, 0, 2], chunks, k=2) == ["b", "c"]
