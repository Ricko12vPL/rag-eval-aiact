"""The evaluation loop's scoring, selection and table, with fake searchers (no models)."""

import pytest

from rag_eval_aiact import evaluate as e
from rag_eval_aiact.questions import Question


def _summary(**variants):
    return {v: {"recall@5": {"estimate": r}, "mrr@10": {"estimate": m}} for v, (r, m) in variants.items()}


def test_select_prefers_higher_mrr_within_the_recall_tolerance():
    summary = _summary(bm25=(0.80, 0.50), dense=(0.78, 0.60), hybrid=(0.70, 0.90), rerank=(0.76, 0.55))
    assert e.select(summary) == "dense"  # hybrid is 0.10 below the best recall, so it is dropped


def test_select_breaks_exact_mrr_ties_in_fixed_order():
    summary = _summary(bm25=(0.70, 0.50), dense=(0.80, 0.60), hybrid=(0.80, 0.60), rerank=(0.79, 0.60))
    assert e.select(summary) == "dense"


def test_select_tolerance_boundary_is_inclusive():
    summary = _summary(bm25=(0.75, 0.90), dense=(0.78, 0.50), hybrid=(0.0, 0.0), rerank=(0.0, 0.0))
    assert e.select(summary) == "bm25"  # 0.78 - 0.03 = 0.75


def _question(qid, gold):
    return Question(
        id=qid, question="A question that is long enough?", answerable=True, gold_units=gold, answer="a"
    )


def test_run_and_per_question_scores():
    questions = [_question("dev-001", ("art-1-1",)), _question("dev-002", ("art-2-1", "art-9-9"))]
    ids = ["art-1-1", "art-2-1", "art-3-1"]
    rows = e.run(questions, lambda q: [1, 0, 2], lambda ranked: [ids[i] for i in ranked])
    assert [r["ranked"] for r in rows] == [["art-2-1", "art-1-1", "art-3-1"]] * 2
    scores = e.per_question(rows, {q.id: q.gold_units for q in questions})
    assert scores["recall@5"] == [1.0, 0.5]
    assert scores["mrr@10"] == [0.5, 1.0]


def test_table_lists_every_variant_and_the_selection():
    interval = {"estimate": 0.5, "low": 0.4, "high": 0.6}
    metrics = {m: interval for m in ("recall@5", "mrr@10", "ndcg@10")}
    result = {
        "answerable_questions": 38,
        "legal_units": {v: metrics for v in e.VARIANTS},
        "fixed_length": {"variant": "hybrid", **metrics},
        "selected": "hybrid",
        "paired_recall@5": {"dense - bm25": interval},
    }
    text = e.table(result)
    assert all(f"| {v} | legal units |" in text for v in e.VARIANTS)
    assert "| hybrid | fixed 256/32 |" in text
    assert "Selected by the section 5 rule: hybrid." in text
    assert "0.500 [0.400, 0.600]" in text


def test_only_the_dev_split_is_accepted_on_the_command_line():
    with pytest.raises(SystemExit):
        e.main(["retrieval", "--split", "test"])


def test_self_query_drops_the_list_label():
    assert e.self_query("3. Member States shall ensure that", words=3) == "Member States shall"
    assert e.self_query("(12) 'intended purpose' means", words=2) == "'intended purpose'"
    assert e.self_query("This Regulation applies", words=2) == "This Regulation"
