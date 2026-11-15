"""Tests for the split re-allocation check. Nothing here prints question text."""

import pytest

from rag_eval_aiact import split
from rag_eval_aiact.questions import Question


def _q(gold):
    return Question(
        id="dev-001", question="A question long enough?", answerable=True, gold_units=gold, answer="a"
    )


def test_mulberry32_is_deterministic_and_in_unit_interval():
    first, second = split.mulberry32(0), split.mulberry32(0)
    values = [first() for _ in range(1000)]
    assert values == [second() for _ in range(1000)]
    assert all(0.0 <= v < 1.0 for v in values)
    assert len(set(values)) == 1000


def test_different_seeds_give_different_streams():
    assert split.mulberry32(0)() != split.mulberry32(1)()


def test_shuffle_is_a_permutation_and_does_not_mutate():
    items = [str(i) for i in range(20)]
    out = split.shuffle(items, split.mulberry32(0))
    assert sorted(out) == sorted(items)
    assert out != items
    assert items == [str(i) for i in range(20)]


def test_shuffle_of_zero_or_one_item_draws_no_numbers():
    calls = []

    def random():
        calls.append(1)
        return 0.5

    assert split.shuffle([], random) == []
    assert split.shuffle(["a"], random) == ["a"]
    assert calls == []


@pytest.mark.parametrize(
    ("gold", "expected"),
    [
        (["art-6-2"], 0),
        (["art-6-2", "art-6-3"], 1),
        (["art-6-2", "anx-III-5"], 2),
        (["art-18-1", "art-19-1"], 2),
    ],
)
def test_evidence_type(gold, expected):
    assert split.evidence(_q(gold)) == expected


def test_memberships_read_both_tables():
    notes = (
        "| Topic | Dev IDs | Test IDs |\n|---|---|---|\n"
        "| Article 5 | dev-023, dev-027 | test-010 |\n"
        "| Later events | dev-001 | test-026, test-029 |\n"
        "| Something else | dev-099 | test-099 |\n"
    )
    assert split.memberships(notes) == {
        "Article 5": ["dev-023", "dev-027", "test-010"],
        "Later events": ["dev-001", "test-026", "test-029"],
    }


def test_committed_splits_reproduce_from_the_protocol():
    assert all(split.check().values())
