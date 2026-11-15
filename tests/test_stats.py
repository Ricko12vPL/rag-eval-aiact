"""Tests for aggregate question statistics. The output must never contain question text."""

import json

import pytest

from rag_eval_aiact import stats
from rag_eval_aiact.questions import Question

TEXTS = {
    "art-3-1": "'AI system' means a machine-based system",
    "art-6-2": "AI systems referred to in Annex III shall be considered to be high-risk",
    "art-99-3": "fines of up to EUR 35 000 000",
    "anx-III-5": "creditworthiness of natural persons",
    "rct-58": "credit score should be classified as high-risk",
}
KINDS = {
    "art-3-1": "article_point",
    "art-6-2": "article_paragraph",
    "art-99-3": "article_paragraph",
    "anx-III-5": "annex_point",
    "rct-58": "recital",
}


def _q(number, question, gold, split="dev"):
    answerable = bool(gold)
    return Question(
        id=f"{split}-{number:03d}",
        question=question,
        answerable=answerable,
        gold_units=gold,
        answer="short answer" if answerable else None,
    )


QUESTIONS = [
    _q(1, "What is an AI system under the Act?", ["art-3-1"]),
    _q(2, "Is a credit-scoring model high-risk?", ["art-6-2", "anx-III-5"]),
    _q(3, "Why is credit scoring classified as high-risk?", ["rct-58", "art-6-2"]),
    _q(4, "What is the maximum fine for a prohibited practice?", ["art-99-3"]),
    _q(5, "Which Python package must detect bias?", []),
]


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("art-3-12", "Art. 1-4"),
        ("art-4", "Art. 1-4"),
        ("art-5-1", "Art. 5"),
        ("art-6-2", "Art. 6-7"),
        ("art-7-1", "Art. 6-7"),
        ("art-49-1", "Art. 8-49"),
        ("art-50-2", "Art. 50-56"),
        ("art-56-1", "Art. 50-56"),
        ("art-73-2", "Art. 57-94"),
        ("art-95-1", "Art. 95-113"),
        ("art-113", "Art. 95-113"),
        ("anx-III-5", "Annexes"),
        ("anx-VIII-A-3", "Annexes"),
        ("rct-58", "Recitals"),
    ],
)
def test_area_of_a_unit(unit, expected):
    assert stats.area(unit) == expected


@pytest.mark.parametrize(
    ("gold", "expected"),
    [
        (("art-6-2",), False),
        (("art-6-2", "art-6-3"), False),  # same article
        (("art-6-2", "art-7-1"), True),  # different articles
        (("art-6-2", "anx-III-5"), True),  # includes an annex
        (("anx-III-5",), True),
        (("art-6-2", "rct-58"), False),  # a recital alone does not make it cross-article
    ],
)
def test_cross_article_or_annex(gold, expected):
    assert stats.is_cross_article_or_annex(gold) is expected


def test_split_stats_counts():
    result = stats.split_stats("dev", QUESTIONS, TEXTS, KINDS)
    assert (result.total, result.answerable, result.unanswerable) == (5, 4, 1)
    assert result.gold_refs == 6
    assert result.distinct_gold == 5
    assert result.multi_unit == 2
    assert result.cross_article_or_annex == 1
    assert result.with_annex == 1
    assert result.with_recital == 1
    assert result.definition_refs == 1
    assert result.max_article == 99
    assert result.areas == {"Art. 1-4": 1, "Art. 6-7": 2, "Art. 95-113": 1, "Annexes": 1, "Recitals": 1}
    assert result.kinds["article_paragraph"] == 3


def test_overlap_is_question_tokens_found_in_gold_text():
    one = [_q(1, "Which annex lists high-risk credit systems?", ["art-6-2"])]
    result = stats.split_stats("dev", one, TEXTS, KINDS)
    # 7 question tokens (which annex lists high risk credit systems); 4 occur in art-6-2
    # (annex high risk systems)
    assert result.mean_overlap == pytest.approx(4 / 7)


def test_unanswerable_vocabulary_share():
    one = [_q(1, "Which Python package must detect bias?", [])]
    result = stats.split_stats("dev", one, TEXTS, KINDS)
    assert result.unanswerable_vocab == pytest.approx(0 / 6)


def test_empty_split_does_not_divide_by_zero():
    result = stats.split_stats("dev", [], TEXTS, KINDS)
    assert result.total == 0
    assert result.mean_overlap == 0.0
    assert result.max_article is None
    assert "dev: 0 questions" in stats.format_stats(result)


def test_formatted_output_contains_no_question_text_or_gold_ids():
    output = stats.format_stats(stats.split_stats("test", QUESTIONS, TEXTS, KINDS))
    for question in QUESTIONS:
        assert question.question not in output
        for unit in question.gold_units:
            assert unit not in output
    assert "test: 5 questions" in output


def test_report_reads_files_without_unsealing(tmp_path, monkeypatch):
    monkeypatch.delenv("RAG_EVAL_UNSEAL_TEST", raising=False)
    units = tmp_path / "units.jsonl"
    units.write_text(
        "".join(json.dumps({"id": k, "kind": KINDS[k], "text": v}) + "\n" for k, v in TEXTS.items()),
        encoding="utf-8",
    )
    for split in ("dev", "test"):
        rows = [q.model_copy(update={"id": q.id.replace("dev", split)}) for q in QUESTIONS]
        (tmp_path / f"{split}.jsonl").write_text(
            "".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8"
        )
    output = stats.report(tmp_path, units)
    assert "dev: 5 questions" in output
    assert "test: 5 questions" in output
    assert "gold units shared by dev and test: 5" in output
    assert "test questions with exactly the gold set of a dev question: 4" in output


def test_same_gold_set_ignores_order_and_unanswerables():
    dev = [_q(1, "Is a credit-scoring model high-risk?", ["art-6-2", "anx-III-5"])]
    test = [
        _q(1, "Does Annex III cover loan scoring?", ["anx-III-5", "art-6-2"], split="test"),
        _q(2, "Is a hiring tool high-risk?", ["art-6-2"], split="test"),
        _q(3, "Which Python package must detect bias?", [], split="test"),
    ]
    assert stats.same_gold_set(dev, test) == 1


def test_cli_stats_runs_on_the_shipped_files(capsys):
    from rag_eval_aiact.questions import main

    assert main(["stats"]) == 0
    output = capsys.readouterr().out
    assert output.startswith("dev: ")
    assert "gold units shared by dev and test" in output
