import pytest

from rag_eval_aiact import report
from rag_eval_aiact.questions import Question


def _q(qid, gold):
    return Question(
        id=qid,
        question="A question that is long enough?",
        answerable=bool(gold),
        gold_units=gold,
        answer="a" if gold else None,
    )


def test_retrieval_scores_skip_configs_missing_a_question_and_ignore_unanswerables():
    questions = [_q("dev-001", ("art-1-1",)), _q("dev-002", ("art-2-1", "art-2-2")), _q("dev-003", ())]
    rows = [
        {"config": "bm25/units", "question": "dev-001", "units": ["art-1-1"]},
        {"config": "bm25/units", "question": "dev-002", "units": ["art-9-9", "art-2-1"]},
        {"config": "dense/units", "question": "dev-001", "units": ["art-1-1"]},  # dev-002 missing
    ]
    scores = report.retrieval_scores(questions, rows)
    assert list(scores) == ["bm25/units"]
    assert scores["bm25/units"]["recall@5"] == pytest.approx([1.0, 0.5])
    assert scores["bm25/units"]["mrr@10"] == pytest.approx([1.0, 0.5])


def test_cell_formats_interval_or_dash():
    assert report.cell({"estimate": 0.5, "low": 0.25, "high": 0.75}) == "0.500 [0.250, 0.750]"
    assert report.cell(None) == "-"


def test_cost_rows_give_percentiles_and_tolerate_rows_without_time():
    ranked = [{"config": "rerank/units", "ms": float(ms)} for ms in (100, 200, 300)]
    generated = [
        {"config": "rerank/units", "usd": 0.001},  # pilot row, recorded before generation time existed
        {"config": "rerank/units", "usd": 0.003, "ms": 900.0},
    ]
    (line,) = report.cost_rows(ranked, generated)
    assert line == "| Hybrid + reranker | legal units | 200 / 290 | 900 / 900 | 0.00200 / 0.00290 | 0.0040 |"


def test_percentiles_dash_without_values():
    assert report.percentiles([]) == "-"
