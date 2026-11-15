"""Tests for the question schema, the validator and the test-split seal."""

import json

import pytest
from pydantic import ValidationError

from rag_eval_aiact import questions as q

KNOWN_UNITS = {"art-6-1", "art-6-2", "anx-III-1", "rct-27"}


def _row(**overrides):
    row = {
        "id": "dev-001",
        "question": "Which AI systems listed in an annex count as high-risk?",
        "answerable": True,
        "gold_units": ["art-6-2"],
        "answer": "Systems listed in Annex III, subject to the Art. 6(3) derogation.",
    }
    return {**row, **overrides}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# --- schema ----------------------------------------------------------------


def test_valid_answerable_question():
    question = q.Question(**_row())
    assert question.split == "dev"


def test_valid_unanswerable_question():
    question = q.Question(**_row(answerable=False, gold_units=[], answer=None))
    assert question.gold_units == ()


@pytest.mark.parametrize(
    "overrides",
    [
        {"id": "dev-1"},  # id must be <split>-NNN
        {"id": "train-001"},
        {"question": "Short?"},
        {"gold_units": []},  # answerable needs gold units
        {"answer": None},  # answerable needs a reference answer
        {"answer": "  "},
        {"answerable": False},  # unanswerable must have no gold units...
        {"answerable": False, "gold_units": [], "answer": "something"},  # ...and no answer
        {"gold_units": ["art-6-2", "art-6-2"]},
        {"extra_field": 1},
        {"question": " " * 20},  # whitespace only
        {"answerable": "false"},  # no coercion from strings
        {"answerable": 1},
        {"gold_units": [""]},
        {"gold_units": ["Art. 6(2)"]},  # refs are not unit IDs
    ],
)
def test_invalid_rows_are_rejected(overrides):
    with pytest.raises(ValidationError):
        q.Question(**_row(**overrides))


def test_questions_are_immutable():
    question = q.Question(**_row())
    with pytest.raises(ValidationError):
        question.question = "changed"


# --- file-level validation -------------------------------------------------


def test_unknown_gold_unit_is_reported(tmp_path):
    path = _write(tmp_path / "dev.jsonl", [_row(gold_units=["art-999-1"])])
    report = q.validate_file(path, "dev", KNOWN_UNITS)
    assert any("art-999-1" in e for e in report.errors)


def test_duplicate_ids_and_wrong_split_prefix_are_reported(tmp_path):
    rows = [_row(), _row(question="Another question about Article six?"), _row(id="test-002")]
    report = q.validate_file(_write(tmp_path / "dev.jsonl", rows), "dev", KNOWN_UNITS)
    assert any("duplicate id dev-001" in e for e in report.errors)
    assert any("test-002" in e and "split" in e for e in report.errors)


def test_malformed_lines_are_reported_with_line_numbers(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(_row()) + "\n{not json\n", encoding="utf-8")
    report = q.validate_file(path, "dev", KNOWN_UNITS)
    assert any(e.startswith("dev.jsonl:2") for e in report.errors)


def test_report_counts(tmp_path):
    rows = [
        _row(),
        _row(
            id="dev-002",
            question="Is a chatbot for pizza orders prohibited?",
            gold_units=["art-6-1", "rct-27"],
        ),
        _row(
            id="dev-003",
            question="What fine applies to cats under the Act?",
            answerable=False,
            gold_units=[],
            answer=None,
        ),
    ]
    report = q.validate_file(_write(tmp_path / "dev.jsonl", rows), "dev", KNOWN_UNITS)
    assert report.errors == []
    assert (report.total, report.unanswerable, report.multi_unit) == (3, 1, 1)


def _leaks(tmp_path, dev_rows, test_rows, example_rows=()):
    paths = {
        "dev": _write(tmp_path / "dev.jsonl", dev_rows),
        "test": _write(tmp_path / "test.jsonl", test_rows),
        "example": _write(tmp_path / "examples.jsonl", list(example_rows)),
    }
    return q.duplicate_question_errors(paths)


def test_same_question_in_dev_and_test_is_a_leak(tmp_path):
    test_row = _row(id="test-001", question="  which AI systems listed in an ANNEX count as high-risk? ")
    errors = _leaks(tmp_path, [_row()], [test_row])
    assert len(errors) == 1 and "test-001" in errors[0]


@pytest.mark.parametrize(
    "variant",
    [
        "Which AI systems listed in an annex count as high-risk",  # punctuation dropped
        "Which AI systems listed in an annex count as high\u2011risk?",  # non-breaking hyphen
        "Which AI systems that are listed in an annex count as high-risk?",  # near duplicate
    ],
)
def test_near_duplicates_across_splits_are_leaks(tmp_path, variant):
    errors = _leaks(tmp_path, [_row()], [_row(id="test-001", question=variant)])
    assert len(errors) == 1 and "test-001" in errors[0]


def test_test_question_copied_into_examples_is_a_leak(tmp_path):
    example = _row(id="example-001", question="Is emotion recognition at work prohibited by the Act?")
    test_row = _row(id="test-001", question="Is emotion recognition at work prohibited by the Act?")
    errors = _leaks(tmp_path, [_row()], [test_row], [example])
    assert len(errors) == 1


def test_repeat_within_one_split_is_reported(tmp_path):
    rows = [_row(), _row(id="dev-002")]
    errors = _leaks(tmp_path, rows, [])
    assert len(errors) == 1 and "dev-002" in errors[0]


def test_different_questions_are_not_flagged(tmp_path):
    other = _row(id="test-001", question="Who supervises general-purpose AI models with systemic risk?")
    assert _leaks(tmp_path, [_row()], [other]) == []


# --- loading and seal ------------------------------------------------------


def test_load_rejects_file_level_errors(tmp_path, monkeypatch):
    monkeypatch.delenv(q.UNSEAL_ENV, raising=False)
    rows = [
        _row(id="test-007"),
        _row(id="dev-002", question="Another valid question text?", gold_units=["art-999-9"]),
    ]
    _write(tmp_path / "dev.jsonl", rows)
    with pytest.raises(ValueError, match="test-007|art-999-9"):
        q.load_questions("dev", directory=tmp_path, known_units=KNOWN_UNITS)


def test_test_split_is_sealed_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv(q.UNSEAL_ENV, raising=False)
    path = _write(tmp_path / "test.jsonl", [_row(id="test-001")])
    with pytest.raises(PermissionError, match="sealed"):
        q.load_questions("test", directory=tmp_path, known_units=KNOWN_UNITS, test_sha256=q.file_sha256(path))


def test_test_split_cannot_be_unsealed_before_its_hash_is_pinned(tmp_path, monkeypatch):
    monkeypatch.setenv(q.UNSEAL_ENV, "1")
    _write(tmp_path / "test.jsonl", [_row(id="test-001")])
    with pytest.raises(PermissionError, match="not pinned"):
        q.load_questions("test", directory=tmp_path, known_units=KNOWN_UNITS, test_sha256=None)


def test_edited_test_split_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(q.UNSEAL_ENV, "1")
    path = _write(tmp_path / "test.jsonl", [_row(id="test-001")])
    pinned = q.file_sha256(path)
    _write(path, [_row(id="test-001", question="Edited after the freeze, which is not allowed?")])
    with pytest.raises(PermissionError, match="hash"):
        q.load_questions("test", directory=tmp_path, known_units=KNOWN_UNITS, test_sha256=pinned)


def test_test_split_opens_with_unseal_and_matching_hash(tmp_path, monkeypatch):
    monkeypatch.setenv(q.UNSEAL_ENV, "1")
    path = _write(tmp_path / "test.jsonl", [_row(id="test-001")])
    loaded = q.load_questions(
        "test", directory=tmp_path, known_units=KNOWN_UNITS, test_sha256=q.file_sha256(path)
    )
    assert [x.id for x in loaded] == ["test-001"]


def test_dev_split_loads_without_unseal(tmp_path, monkeypatch):
    monkeypatch.delenv(q.UNSEAL_ENV, raising=False)
    _write(tmp_path / "dev.jsonl", [_row()])
    assert [x.id for x in q.load_questions("dev", directory=tmp_path, known_units=KNOWN_UNITS)] == ["dev-001"]


def test_file_hash_is_stable(tmp_path):
    path = _write(tmp_path / "test.jsonl", [_row(id="test-001")])
    assert q.file_sha256(path) == q.file_sha256(path)
    assert len(q.file_sha256(path)) == 64


# --- shipped examples ------------------------------------------------------


def test_shipped_examples_are_valid_against_the_real_corpus():
    from rag_eval_aiact.parse import load_units

    known = {u.id for u in load_units()}
    report = q.validate_file(q.QUESTIONS_DIR / "examples.jsonl", "example", known)
    assert report.errors == []
