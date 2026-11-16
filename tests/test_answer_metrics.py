import pytest

from rag_eval_aiact.answer_metrics import (
    citation_precision,
    citation_recall,
    citations,
    cited_units,
    is_abstention,
)

UNITS = {"Art. 4": "art-4", "Art. 6(2)": "art-6-2", "Art. 6(3)": "art-6-3", "Annex III, point 1": "anx-III-1"}


def test_abstention_is_exact_after_strip():
    assert is_abstention("  NOT_IN_DOCUMENT\n")
    assert not is_abstention("NOT_IN_DOCUMENT [Art. 4]")
    assert not is_abstention("The context does not say. NOT_IN_DOCUMENT")
    assert not is_abstention("not_in_document")


def test_citations_split_on_semicolon_not_comma_and_dedupe():
    text = "A [Art. 6(2); Art. 6(3)]. B [Annex III, point 1]. C [Art. 6(2)]."
    assert citations(text) == ["Art. 6(2)", "Art. 6(3)", "Annex III, point 1"]


def test_whole_article_citation_does_not_expand():
    # No unit has the reference "Art. 6", so it is a wrong citation.
    cited = cited_units("High-risk rules [Art. 6].", UNITS)
    assert cited == [None]
    assert citation_precision(cited, ["art-6-2"]) == 0.0
    assert citation_recall(cited, ["art-6-2"]) == 0.0


def test_whole_article_unit_can_match():
    assert cited_units("[Art. 4]", UNITS) == ["art-4"]


def test_unknown_citations_stay_in_precision_denominator():
    cited = cited_units("x [Art. 6(2)] y [Art. 99(9)] z [Art. 6(2)]", UNITS)
    assert cited == ["art-6-2", None]
    assert citation_precision(cited, ["art-6-2"]) == 0.5


def test_no_citations_gives_zero_precision_and_recall():
    assert citation_precision([], ["art-4"]) == 0.0
    assert citation_recall([], ["art-4"]) == 0.0


def test_recall_is_fraction_of_gold():
    cited = cited_units("[Art. 6(2)] [Art. 4]", UNITS)
    assert citation_recall(cited, ["art-6-2", "art-6-3"]) == pytest.approx(0.5)
    assert citation_precision(cited, ["art-6-2", "art-6-3"]) == pytest.approx(0.5)
