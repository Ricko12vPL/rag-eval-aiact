import json

import pytest

from rag_eval_aiact import gate


def test_losing_exactly_one_question_passes():
    baseline = {"a": 1.0, "b": 1.0, "c": 0.5}
    assert gate.passes(gate.loss(baseline, {"a": 0.0, "b": 1.0, "c": 0.5}))


def test_losing_more_than_one_question_fails():
    baseline = {"a": 1.0, "b": 1.0, "c": 0.5}
    assert not gate.passes(gate.loss(baseline, {"a": 0.0, "b": 0.5, "c": 0.5}))


def test_gains_offset_losses():
    baseline = {"a": 1.0, "b": 1.0, "c": 0.0}
    assert gate.loss(baseline, {"a": 0.0, "b": 0.0, "c": 1.0}) == pytest.approx(1.0)


def test_question_sets_must_match():
    with pytest.raises(ValueError):
        gate.loss({"a": 1.0}, {"b": 1.0})


def test_baseline_reads_only_the_selected_variant_on_units(tmp_path):
    rows = [
        {"variant": gate.SELECTED_VARIANT, "chunking": "units", "question": "dev-001", "ranked": ["x"]},
        {"variant": gate.SELECTED_VARIANT, "chunking": "fixed", "question": "dev-001", "ranked": ["y"]},
        {"variant": "bm25", "chunking": "units", "question": "dev-001", "ranked": ["z"]},
    ]
    path = tmp_path / "runs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert gate.baseline_rankings(path) == {"dev-001": ["x"]}


def test_committed_baseline_covers_the_answerable_dev_questions():
    assert len(gate.baseline_rankings()) == 38
