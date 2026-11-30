"""Answer scoring and context records, without models or API calls."""

import pytest

from rag_eval_aiact import answers, rankings
from rag_eval_aiact.parse import Unit
from rag_eval_aiact.questions import Question

REFS = {"Art. 4": "art-4", "Art. 6(2)": "art-6-2", "Art. 6(3)": "art-6-3"}


def _q(qid, gold):
    answerable = bool(gold)
    return Question(
        id=qid,
        question="A question that is long enough?",
        answerable=answerable,
        gold_units=gold,
        answer="a" if answerable else None,
    )


def test_score_counts_each_metric_on_its_own_subset():
    questions = [_q("dev-001", ("art-4",)), _q("dev-002", ("art-6-2", "art-6-3")), _q("dev-003", ())]
    rows = [
        {"question": "dev-001", "text": "Yes [Art. 4]."},
        {"question": "dev-002", "text": "NOT_IN_DOCUMENT"},
        {"question": "dev-003", "text": " NOT_IN_DOCUMENT\n"},
    ]
    result = answers.score(questions, rows, REFS)
    assert (result["answerable"], result["unanswerable"]) == (2, 1)
    assert result["citation_precision"]["estimate"] == pytest.approx(0.5)
    assert result["citation_recall"]["estimate"] == pytest.approx(0.5)
    assert result["false_abstention"]["estimate"] == pytest.approx(0.5)
    assert result["abstention_accuracy"]["estimate"] == pytest.approx(1.0)


def test_unit_contexts_use_ref_and_text_in_rank_order():
    units = [Unit("art-4", "article", "Art. 4", "AI literacy", "four", 0, article=4)] + [
        Unit(f"art-6-{i}", "article_paragraph", f"Art. 6({i})", "", f"six {i}", i, article=6)
        for i in range(1, 8)
    ]
    contexts = answers.Contexts(units)
    row = {"units": ["art-6-3", "art-4", "art-6-1", "art-6-2", "art-6-4", "art-6-5"], "chunks": None}
    records = contexts.records(row)
    assert [r.reference for r in records] == ["Art. 6(3)", "Art. 4", "Art. 6(1)", "Art. 6(2)", "Art. 6(4)"]
    assert records[1].text == "four"


def test_pending_skips_rows_already_ranked():
    questions = [_q("dev-001", ("art-4",)), _q("dev-002", ())]
    done = [{"config": "rerank/units", "question": "dev-001"}]
    todo = rankings.pending(questions, ["rerank/units"], done)
    assert [(c, q.id) for c, q in todo] == [("rerank/units", "dev-002")]


def test_fixed_chunks_only_for_the_selected_variant():
    assert rankings.FIXED_CONFIG == "rerank/fixed"
    assert rankings.CONFIGS[-1] == rankings.FIXED_CONFIG
    with pytest.raises(ValueError, match="selected variant"):
        rankings.Rankers([]).rank("bm25/fixed", "query")


def test_generate_and_report_end_to_end_with_a_fake_client(tmp_path, monkeypatch):
    """Two dev questions through generate, resume and the report, without models or the API."""
    from rag_eval_aiact import generate as g
    from rag_eval_aiact import report
    from rag_eval_aiact.questions import load_questions

    dev = load_questions("dev")
    picked = sorted(
        [next(q for q in dev if q.answerable), next(q for q in dev if not q.answerable)], key=lambda q: q.id
    )
    ranking_rows = [
        {
            "config": "rerank/units",
            "question": q.id,
            "units": list(q.gold_units) or ["art-4"],
            "chunks": None,
            "ms": 1.0,
        }
        for q in picked
    ]
    ranked_path = tmp_path / "rankings.jsonl"
    ranked_path.write_text(
        "".join(__import__("json").dumps(r) + "\n" for r in ranking_rows), encoding="utf-8"
    )
    monkeypatch.setattr(rankings, "path_for", lambda split: ranked_path)
    monkeypatch.setattr(answers, "path_for", lambda split: tmp_path / "generations.jsonl")
    monkeypatch.setattr(report, "load_questions", lambda split: picked)

    calls = []

    def fake(system, user):
        calls.append(user)
        return g.Completion("NOT_IN_DOCUMENT", "end_turn", 1000, 5, f"resp_{len(calls)}")

    ledger = g.Ledger(tmp_path / "ledger.jsonl")
    ids = [q.id for q in picked]
    answers.generate("dev", ["rerank/units"], ids, fake, ledger)
    answers.generate("dev", ["rerank/units"], ids, fake, ledger)  # resumes: nothing new to pay for
    assert len(calls) == 2
    for prompt, q in zip(calls, picked, strict=True):
        assert prompt.startswith(f"Question: {q.question}\n\nContext records:")
        assert all(unit not in prompt for unit in q.gold_units)  # references only, never gold IDs
    assert ledger.committed() == pytest.approx(2 * g.billed_usd(fake("", "")))

    text = report.tables("dev")
    assert "| Hybrid + reranker | legal units | 1.000 [1.000, 1.000]" in text
    assert "abstention accuracy" in text

    with pytest.raises(ValueError, match="no ranking"):
        answers.generate("dev", ["bm25/units"], ids, fake, ledger)


def test_rank_split_appends_and_resumes_with_bm25(tmp_path, monkeypatch):
    path = tmp_path / "rankings.jsonl"
    monkeypatch.setattr(rankings, "path_for", lambda split: path)
    rankings.rank_split("dev", ["bm25/units"], ["dev-001", "dev-002"])
    rankings.rank_split("dev", ["bm25/units"], ["dev-001", "dev-002"])
    rows = rankings.read(path)
    assert [(r["config"], r["question"]) for r in rows] == [
        ("bm25/units", "dev-001"),
        ("bm25/units", "dev-002"),
    ]
    assert all(r["chunks"] is None and len(r["units"]) <= 20 for r in rows)
    with pytest.raises(ValueError, match="unknown configurations"):
        rankings.rank_split("dev", ["dense/fixed"])
    with pytest.raises(ValueError, match="unknown question IDs"):
        rankings.rank_split("dev", ["bm25/units"], ["dev-999"])


def test_generate_rejects_unknown_ids_before_any_call(tmp_path):
    from rag_eval_aiact import generate as g

    def never(system, user):
        raise AssertionError("no call expected")

    with pytest.raises(ValueError, match="unknown question IDs"):
        answers.generate("dev", ["rerank/units"], ["dev-001 dev-002"], never, g.Ledger(tmp_path / "l.jsonl"))


def test_require_complete_names_the_first_missing_question():
    questions = [_q("test-001", ("art-4",)), _q("test-002", ())]
    complete = [{"config": "bm25/units", "question": q} for q in ("test-001", "test-002")]
    answers.require_complete(questions, complete, "answers")
    with pytest.raises(ValueError, match="dense/units miss 1 questions, e.g. test-002"):
        answers.require_complete(
            questions, [*complete, {"config": "dense/units", "question": "test-001"}], "answers"
        )
