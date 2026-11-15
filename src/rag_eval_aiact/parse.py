"""Split the AI Act XHTML into legal units with stable IDs.

Unit IDs:
    art-6-1        Article 6, paragraph 1
    art-3-12       Article 3, definition (12); art-3-intro is the lead-in sentence
    art-4          an article without numbered paragraphs, kept whole
    rct-27         Recital 27
    anx-III-1      Annex III, point 1
    anx-VIII-A-3   Annex VIII, Section A, point 3
    anx-XIII-a     Annex XIII, point (a)
    anx-III-intro  Annex text before the first point (or a section's lead-in)
    anx-II         an annex without top-level points, kept whole

Footnote markers and footnote bodies are dropped. Titles are kept in `title`,
not in `text`.
"""

import json
import re
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from lxml import etree

from rag_eval_aiact.config import RAW_PATH, UNITS_PATH
from rag_eval_aiact.fetch import ensure_source

XHTML = "{http://www.w3.org/1999/xhtml}"
GROUP_ID = re.compile(r"(art|rct|anx)_([0-9IVX]+)")
PARAGRAPH_ID = re.compile(r"(\d{3})\.(\d{3})")
# A line that is only a list label, e.g. "1.", "3.1.", "(a)", "(iv)", "(12)", or a dash.
LABEL = re.compile(r"\([0-9a-z]{1,5}\)|\d+(\.\d+)*\.|[—–-]")
SECTION_HEADING = re.compile(r"Section\s+([A-Z0-9]+)\b")
NUMBERED_HEADING = re.compile(r"(\d+)\.\s")


@dataclass(frozen=True)
class Unit:
    id: str
    kind: str
    ref: str
    title: str
    text: str
    order: int
    article: int | None = None
    recital: int | None = None
    annex: str | None = None


# --- text extraction -------------------------------------------------------


def _local(element) -> str:
    tag = element.tag
    return tag.replace(XHTML, "") if isinstance(tag, str) else ""


def _cls(element) -> str:
    return element.get("class") or ""


def _is_excluded(element) -> bool:
    """Footnote bodies and footnote reference markers carry no regulation text."""
    if _local(element) == "p" and _cls(element) == "oj-note":
        return True
    return _local(element) == "a" and (element.get("href") or "").startswith("#nt")


def _clean(text: str) -> str:
    """Collapse whitespace; drop the space a removed footnote marker leaves before punctuation."""
    collapsed = re.sub(r"\s+", " ", text.replace("\xa0", " "))
    return re.sub(r" ([.,;:])", r"\1", collapsed).strip()


def _is_superscript(element) -> bool:
    return _local(element) == "span" and "oj-super" in _cls(element).split()


def _inline_text(element) -> str:
    """Inline text without footnote markers; superscripts become '^' (10^25, not 1025)."""
    parts = [element.text or ""]
    for child in element:
        if not _is_excluded(child):
            prefix = "^" if _is_superscript(child) else ""
            parts.append(prefix + _inline_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


BLOCK_TAGS = {"p", "div", "table", "tbody", "tr", "td", "col"}


def _has_block_descendant(element) -> bool:
    return any(_local(d) in BLOCK_TAGS for d in element.iterdescendants())


def _lines(element) -> list[str]:
    """Text blocks in document order.

    A paragraph, or any element with no block-level descendants, is one block.
    Inside a container, inline text between block children (e.g. a table cell
    holding a <span> lead-in followed by a nested list) becomes its own block.
    """
    if _is_excluded(element):
        return []
    if _local(element) == "p" or not _has_block_descendant(element):
        line = _clean(_inline_text(element))
        return [line] if line else []
    lines: list[str] = []
    run = [element.text or ""]
    for child in element:
        if _is_excluded(child):
            run.append(child.tail or "")
            continue
        if _local(child) in BLOCK_TAGS or _has_block_descendant(child):
            lines.extend(_flush(run))
            lines.extend(_lines(child))
            run = [child.tail or ""]
        else:
            run.extend([_inline_text(child), child.tail or ""])
    lines.extend(_flush(run))
    return lines


def _flush(run: list[str]) -> list[str]:
    line = _clean("".join(run))
    return [line] if line else []


def _join(lines: list[str]) -> str:
    """Join blocks with newlines, attaching a bare list label to the block after it."""
    out: list[str] = []
    pending = ""
    for line in lines:
        if LABEL.fullmatch(line):
            pending = f"{pending} {line}".strip()
            continue
        out.append(f"{pending} {line}".strip() if pending else line)
        pending = ""
    if pending:
        out.append(pending)
    return "\n".join(out)


def _first_label(table) -> str:
    for cell in table.iter(f"{XHTML}td"):
        text = _clean(_inline_text(cell))
        if text:
            return text
    return ""


# --- recitals and articles -------------------------------------------------


def _recital(element, number: int) -> list[dict]:
    return [
        dict(
            id=f"rct-{number}",
            kind="recital",
            ref=f"Recital {number}",
            title="",
            text=_join(_lines(element)),
            recital=number,
        )
    ]


def _article_title(element) -> str:
    title = element.find(f"{XHTML}div[@class='eli-title']")
    return _clean(_inline_text(title)) if title is not None else ""


def _paragraph(element, article: int, base: dict) -> dict:
    match = PARAGRAPH_ID.fullmatch(element.get("id") or "")
    if match is None or int(match.group(1)) != article:
        raise ValueError(f"Article {article}: unexpected paragraph id {element.get('id')!r}")
    number = int(match.group(2))
    return dict(
        base,
        id=f"art-{article}-{number}",
        kind="article_paragraph",
        ref=f"Art. {article}({number})",
        text=_join(_lines(element)),
    )


def _article(element, number: int) -> list[dict]:
    title = _article_title(element)
    body = [c for c in element if _cls(c) not in {"oj-ti-art", "eli-title"}]
    base = dict(title=title, article=number)

    paragraphs = [c for c in body if PARAGRAPH_ID.fullmatch(c.get("id") or "")]
    if paragraphs:
        if len(paragraphs) != len(body):
            raise ValueError(f"Article {number}: text outside numbered paragraphs")
        return [_paragraph(p, number, base) for p in paragraphs]

    points = [c for c in body if _local(c) == "table" and re.fullmatch(r"\(\d+\)", _first_label(c))]
    if points:
        intro = [c for c in body if c not in points]
        units = [
            dict(
                base,
                id=f"art-{number}-intro",
                kind="article_intro",
                ref=f"Art. {number}",
                text=_join([line for c in intro for line in _lines(c)]),
            )
        ]
        for table in points:
            point = int(_first_label(table).strip("()"))
            units.append(
                dict(
                    base,
                    id=f"art-{number}-{point}",
                    kind="article_point",
                    ref=f"Art. {number}({point})",
                    text=_join(_lines(table)),
                )
            )
        return units

    return [
        dict(
            base,
            id=f"art-{number}",
            kind="article",
            ref=f"Art. {number}",
            text=_join([line for c in body for line in _lines(c)]),
        )
    ]


# --- annexes ---------------------------------------------------------------


def _annex_event(child) -> tuple[str, str]:
    """Classify a top-level annex block as (event, key)."""
    text = _clean(_inline_text(child))
    if _cls(child) == "oj-ti-grseq-1":
        if match := SECTION_HEADING.match(text):
            return "section", match.group(1)
        if match := NUMBERED_HEADING.match(text):
            return "group", match.group(1)
        return "append", ""
    label = _first_label(child) if _local(child) == "table" else text.split(" ", 1)[0]
    if _local(child) in {"table", "div"} and re.fullmatch(r"\d+\.", label):
        return "point", label.rstrip(".")
    if _local(child) == "table" and re.fullmatch(r"\([a-z]\)", label):
        return "letter", label.strip("()")
    return "append", ""


def _annex_ref(annex: str, section: str | None, point: str) -> str:
    ref = f"Annex {annex}" + (f", Section {section}" if section else "")
    if point == "intro":
        return f"{ref}, introduction"
    return f"{ref}, point {point}" if point.isdigit() else f"{ref}, point ({point})"


def _annex(element, annex: str) -> list[dict]:
    headings = [c for c in element if _cls(c) == "oj-doc-ti"]
    title = _clean(_inline_text(headings[1])) if len(headings) > 1 else ""
    groups: dict[tuple[str | None, str], list[str]] = {}
    section: str | None = None
    current: tuple[str | None, str] | None = None
    in_group = False

    for child in element:
        if _cls(child) == "oj-doc-ti":
            continue
        event, key = _annex_event(child)
        opened: tuple[str | None, str] | None = None
        if event == "section":
            opened, in_group = (key, "intro"), False
        elif event == "group":
            opened, in_group = (section, key), True
        elif event == "point" or (event == "letter" and not in_group):
            opened, in_group = (section, key), False
        elif current is None:
            opened = (section, "intro")
        if opened is not None:
            if opened in groups:
                raise ValueError(f"Annex {annex}: unit key {opened} reopened; IDs would collide")
            section, current = opened[0], opened
            groups[current] = []
        assert current is not None
        groups[current].extend(_lines(child))

    if list(groups) == [(None, "intro")]:
        return [
            dict(
                id=f"anx-{annex}",
                kind="annex",
                ref=f"Annex {annex}",
                title=title,
                text=_join(groups[(None, "intro")]),
                annex=annex,
            )
        ]
    return [
        dict(
            id="-".join(p for p in ("anx", annex, sec, point) if p),
            kind="annex_intro" if point == "intro" else "annex_point",
            ref=_annex_ref(annex, sec, point),
            title=title,
            text=_join(lines),
            annex=annex,
        )
        for (sec, point), lines in groups.items()
    ]


# --- entry points ----------------------------------------------------------


def _groups(root) -> Iterator[tuple[str, str, object]]:
    for element in root.iter():
        if isinstance(element.tag, str) and (m := GROUP_ID.fullmatch(element.get("id") or "")):
            yield m.group(1), m.group(2), element


def parse_file(path: Path) -> list[Unit]:
    parser = etree.XMLParser(no_network=True, resolve_entities=False)
    root = etree.parse(str(path), parser).getroot()
    raw: list[dict] = []
    for kind, number, element in _groups(root):
        if kind == "rct":
            raw.extend(_recital(element, int(number)))
        elif kind == "art":
            raw.extend(_article(element, int(number)))
        else:
            raw.extend(_annex(element, number))
    return [Unit(order=i, **fields) for i, fields in enumerate(raw)]


def units_to_jsonl(units: list[Unit]) -> str:
    return "".join(json.dumps(asdict(u), ensure_ascii=False) + "\n" for u in units)


def load_units(path: Path = UNITS_PATH) -> list[Unit]:
    with path.open(encoding="utf-8") as handle:
        return [Unit(**json.loads(line)) for line in handle if line.strip()]


def main() -> int:
    try:
        units = parse_file(ensure_source(RAW_PATH))
    except (RuntimeError, ValueError) as error:
        sys.stderr.write(f"{error}\n")
        return 1
    UNITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    UNITS_PATH.write_text(units_to_jsonl(units), encoding="utf-8")
    kinds: dict[str, int] = {}
    for unit in units:
        kinds[unit.kind] = kinds.get(unit.kind, 0) + 1
    sys.stdout.write(f"wrote {len(units)} units to {UNITS_PATH.name}: {kinds}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
