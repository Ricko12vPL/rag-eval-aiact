"""Tests for the legal-unit parser.

The coverage test re-reads the source with its own minimal logic, so a parser
bug that drops or duplicates text cannot hide behind shared code.
"""

import re
from collections import Counter

import pytest
from lxml import etree

import hashlib

from rag_eval_aiact import parse
from rag_eval_aiact.config import RAW_PATH, UNITS_PATH, UNITS_SHA256
from rag_eval_aiact.parse import load_units, parse_file, units_to_jsonl

XHTML = "{http://www.w3.org/1999/xhtml}"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII"]
ID_PATTERN = re.compile(r"^(art-\d+(-(\d+|intro))?|rct-\d+|anx-[IVX]+(-[A-Z0-9]+)?(-(\d+|[a-z]|intro))?)$")


@pytest.fixture(scope="module")
def units():
    return parse_file(RAW_PATH)


@pytest.fixture(scope="module")
def by_id(units):
    return {u.id: u for u in units}


@pytest.fixture(scope="module")
def source_root():
    parser = etree.XMLParser(no_network=True, resolve_entities=False)
    return etree.parse(str(RAW_PATH), parser).getroot()


# --- structure -------------------------------------------------------------


def test_counts_match_the_regulation(units):
    articles = {u.article for u in units if u.article is not None}
    recitals = {u.recital for u in units if u.recital is not None}
    annexes = {u.annex for u in units if u.annex is not None}
    assert articles == set(range(1, 114))
    assert recitals == set(range(1, 181))
    assert annexes == set(ROMAN)


def test_ids_are_unique_and_well_formed(units):
    counts = Counter(u.id for u in units)
    assert [i for i, n in counts.items() if n > 1] == []
    assert [u.id for u in units if not ID_PATTERN.match(u.id)] == []


def test_no_empty_units(units):
    assert [u.id for u in units if not u.text.strip()] == []


def test_text_is_normalised(units):
    assert [u.id for u in units if "\xa0" in u.text or "  " in u.text] == []


def test_order_is_document_order(units):
    assert [u.order for u in units] == list(range(len(units)))
    kinds = [u.id.split("-")[0] for u in units]
    first_art, first_anx = kinds.index("art"), kinds.index("anx")
    assert set(kinds[:first_art]) == {"rct"}
    assert set(kinds[first_art:first_anx]) == {"art"}
    assert set(kinds[first_anx:]) == {"anx"}


# --- spot checks -----------------------------------------------------------


def test_article_paragraphs(by_id):
    unit = by_id["art-6-2"]
    assert unit.text.startswith("2. In addition to the high-risk AI systems")
    assert "Annex III" in unit.text
    assert unit.title == "Classification rules for high-risk AI systems"
    assert unit.ref == "Art. 6(2)"


def test_article_points_are_kept_inside_their_paragraph(by_id):
    text = by_id["art-6-1"].text
    assert "(a) the AI system is intended to be used as a safety component" in text
    assert "(b) the product whose safety component" in text


def test_definitions_are_split_per_point(by_id):
    definitions = [i for i in by_id if re.fullmatch(r"art-3-\d+", i)]
    assert len(definitions) == 68
    assert by_id["art-3-1"].text.startswith("(1) ‘AI system’ means a machine-based system")
    assert by_id["art-3-1"].ref == "Art. 3(1)"
    assert "art-3-intro" in by_id


def test_article_without_paragraphs_is_one_unit(by_id):
    assert "art-4" in by_id
    assert by_id["art-4"].title == "AI literacy"
    assert not any(i.startswith("art-4-") for i in by_id)


def test_recitals(by_id):
    assert by_id["rct-1"].text.startswith("(1) The purpose of this Regulation")
    assert by_id["rct-180"].ref == "Recital 180"


@pytest.mark.parametrize(
    "unit_id, needle",
    [
        ("anx-III-1", "Biometrics"),
        ("anx-III-intro", "High-risk AI systems pursuant to Article 6(2)"),
        ("anx-I-A-1", "Directive 2006/42/EC"),
        ("anx-I-B-13", "Regulation (EC) No 300/2008"),
        ("anx-VI-1", "1. The conformity assessment procedure"),
        ("anx-VII-3", "3.1."),
        ("anx-VIII-C-1", "1."),
        ("anx-X-3", "Eurodac"),
        ("anx-XI-2-intro", "Section 2"),
        ("anx-XIII-a", "(a)"),
    ],
)
def test_annex_points(by_id, unit_id, needle):
    assert unit_id in by_id
    assert needle in by_id[unit_id].text


def test_annex_without_points_is_one_unit(by_id):
    assert "anx-II" in by_id
    assert not any(i.startswith("anx-II-") for i in by_id)


def test_footnote_markers_and_bodies_are_removed(by_id):
    # In the source, Recital 11 ends with footnote marker (15); Articles 102-109
    # quote amending text with a "(*)" marker and a footnote body.
    assert by_id["rct-11"].text.endswith("of the European Parliament and of the Council.")
    assert all("(*)" not in u.text for u in by_id.values())
    assert all("OJ C 517" not in u.text for u in by_id.values())


def test_superscript_exponent_is_kept(by_id):
    # Art. 51(2): the systemic-risk threshold is 10^25 FLOPs, not 1025.
    assert "greater than 10^25." in by_id["art-51-2"].text


def test_refs_are_unique(units):
    counts = Counter(u.ref for u in units)
    assert [r for r, n in counts.items() if n > 1] == []


def _expected_label(unit) -> str | None:
    tail = unit.id.rsplit("-", 1)[-1]
    if unit.kind == "article_paragraph":
        return f"{tail}."
    if unit.kind in {"article_point", "recital"}:
        return f"({tail})"
    if unit.kind == "annex_point":
        return f"{tail}." if tail.isdigit() else f"({tail})"
    return None


def test_unit_text_starts_with_the_label_its_id_implies(units):
    wrong = [u.id for u in units if (label := _expected_label(u)) and not u.text.startswith(label + " ")]
    assert wrong == []


def test_annex_key_reopened_twice_is_an_error():
    xml = (
        '<div xmlns="http://www.w3.org/1999/xhtml" class="eli-container" id="anx_IX">'
        '<p class="oj-doc-ti">ANNEX IX</p><p class="oj-doc-ti">Title</p>'
        '<div class="oj-enumeration-spacing"><p>1. First.</p></div>'
        '<div class="oj-enumeration-spacing"><p>2. Second.</p></div>'
        '<div class="oj-enumeration-spacing"><p>1. First again.</p></div>'
        "</div>"
    )
    with pytest.raises(ValueError, match="reopened"):
        parse._annex(etree.fromstring(xml), "IX")


# --- coverage --------------------------------------------------------------


def _is_excluded(element) -> bool:
    cls = element.get("class") or ""
    href = element.get("href") or ""
    if element.tag == f"{XHTML}p" and cls == "oj-note":
        return True
    if element.tag == f"{XHTML}a" and href.startswith("#nt"):
        return True
    return cls in {"oj-ti-art", "eli-title", "oj-doc-ti"}


def _alnum_count(element) -> int:
    if _is_excluded(element):
        return 0
    total = sum(ch.isalnum() for ch in (element.text or ""))
    for child in element:
        total += _alnum_count(child)
        total += sum(ch.isalnum() for ch in (child.tail or ""))
    return total


def _source_counts(root) -> dict:
    counts = {}
    for element in root.iter():
        element_id = element.get("id") or ""
        if re.fullmatch(r"(art|rct|anx)_[0-9IVX]+", element_id):
            counts[element_id.replace("_", "-")] = _alnum_count(element)
    return counts


def _unit_group(unit) -> str:
    if unit.article is not None:
        return f"art-{unit.article}"
    if unit.recital is not None:
        return f"rct-{unit.recital}"
    return f"anx-{unit.annex}"


def test_every_character_lands_in_exactly_one_unit(units, source_root):
    expected = _source_counts(source_root)
    actual = Counter()
    for unit in units:
        actual[_unit_group(unit)] += sum(ch.isalnum() for ch in unit.text)
    mismatches = {k: (expected[k], actual[k]) for k in expected if expected[k] != actual[k]}
    assert len(expected) == 113 + 180 + 13
    assert mismatches == {}


def test_excluded_links_are_only_footnote_markers(source_root):
    links = [a for a in source_root.iter(f"{XHTML}a") if (a.get("href") or "").startswith("#ntr")]
    texts = {"".join(a.itertext()).replace("\xa0", " ").strip() for a in links}
    assert links and all(re.fullmatch(r"\((\d+|\*)\)", t) for t in texts)


def _count(text: str) -> int:
    return sum(ch.isalnum() for ch in text)


def test_article_paragraphs_match_their_source_element(by_id, source_root):
    """Per-unit check: each paragraph unit equals the source element carrying its paragraph ID."""
    mismatches = []
    for element in source_root.iter(f"{XHTML}div"):
        match = re.fullmatch(r"(\d{3})\.(\d{3})", element.get("id") or "")
        parent_id = element.getparent().get("id") or ""
        # Paragraph divs quoted inside amending articles (102-110) belong to those articles.
        if match and parent_id == f"art_{int(match.group(1))}":
            unit_id = f"art-{int(match.group(1))}-{int(match.group(2))}"
            if _alnum_count(element) != _count(by_id[unit_id].text):
                mismatches.append(unit_id)
    assert len([i for i in by_id if by_id[i].kind == "article_paragraph"]) == 500
    assert mismatches == []


def test_definitions_match_their_source_table(by_id, source_root):
    article = source_root.find(f".//*[@id='art_3']")
    tables = [c for c in article if c.tag == f"{XHTML}table"]
    assert len(tables) == 68
    for number, table in enumerate(tables, start=1):
        assert _alnum_count(table) == _count(by_id[f"art-3-{number}"].text), number


def test_committed_units_file_hash_is_pinned():
    # Gold labels refer to unit IDs; if the units file changes, the pin must be
    # updated deliberately (and the question set re-checked).
    assert hashlib.sha256(UNITS_PATH.read_bytes()).hexdigest() == UNITS_SHA256


# --- reproducibility -------------------------------------------------------


def test_parse_is_deterministic():
    assert units_to_jsonl(parse_file(RAW_PATH)) == units_to_jsonl(parse_file(RAW_PATH))


def test_committed_units_file_is_up_to_date(units):
    assert load_units(UNITS_PATH) == units
