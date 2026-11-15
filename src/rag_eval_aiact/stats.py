"""Aggregate statistics of the question splits, for checking coverage and difficulty.

The output holds counts and averages only, never question text, answers or gold
unit IDs, so the sealed test split can be checked for balance without reading
it. This is not evaluation: no retrieval or model is involved, and the seal on
`load_questions("test")` is unchanged.

Definitions:
    area              where a gold unit sits: an article range, Annexes or Recitals
    multi-unit        an answerable question with two or more gold units
    cross-article     its gold units span different article numbers or include an annex
    definition ref    a gold unit from Article 3 (art-3-*)
    overlap           share of a question's word tokens that occur in its gold text
    unanswerable vocab  share of an unanswerable question's tokens found anywhere in the corpus
    same gold set     a test question whose gold units equal those of some dev question
"""

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rag_eval_aiact.questions import SPLITS, Question, _normalise, _read_rows

# (last article in the range, label), in document order.
ARTICLE_AREAS = (
    (4, "Art. 1-4"),
    (5, "Art. 5"),
    (7, "Art. 6-7"),
    (49, "Art. 8-49"),
    (56, "Art. 50-56"),
    (94, "Art. 57-94"),
    (113, "Art. 95-113"),
)
AREA_ORDER = [label for _, label in ARTICLE_AREAS] + ["Annexes", "Recitals"]
ARTICLE = re.compile(r"art-(\d+)")


@dataclass(frozen=True)
class SplitStats:
    split: str
    total: int
    answerable: int
    unanswerable: int
    gold_refs: int
    distinct_gold: int
    multi_unit: int
    cross_article_or_annex: int
    with_annex: int
    with_recital: int
    definition_refs: int
    max_article: int | None
    areas: dict[str, int]
    kinds: dict[str, int]
    mean_overlap: float
    unanswerable_vocab: float


def _article(unit: str) -> int | None:
    match = ARTICLE.match(unit)
    return int(match.group(1)) if match else None


def area(unit: str) -> str:
    if unit.startswith("anx-"):
        return "Annexes"
    if unit.startswith("rct-"):
        return "Recitals"
    number = _article(unit)
    if number is None:
        raise ValueError(f"not a unit ID: {unit!r}")
    return next(label for last, label in ARTICLE_AREAS if number <= last)


def is_cross_article_or_annex(gold: Sequence[str]) -> bool:
    articles = {n for n in map(_article, gold) if n is not None}
    return len(articles) > 1 or any(u.startswith("anx-") for u in gold)


def _tokens(text: str) -> set[str]:
    return set(_normalise(text).split())


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _share(part: set[str], whole: set[str]) -> float:
    return len(part & whole) / len(part) if part else 0.0


def split_stats(
    split: str, questions: Sequence[Question], texts: dict[str, str], kinds: dict[str, str]
) -> SplitStats:
    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    golds = [u for q in answerable for u in q.gold_units]
    articles = [n for n in map(_article, golds) if n is not None]
    corpus_vocab = set().union(*(_tokens(t) for t in texts.values()))
    overlaps = [
        _share(_tokens(q.question), _tokens(" ".join(texts[u] for u in q.gold_units))) for q in answerable
    ]
    areas = Counter(area(u) for u in golds)
    return SplitStats(
        split=split,
        total=len(questions),
        answerable=len(answerable),
        unanswerable=len(unanswerable),
        gold_refs=len(golds),
        distinct_gold=len(set(golds)),
        multi_unit=sum(len(q.gold_units) > 1 for q in answerable),
        cross_article_or_annex=sum(
            len(q.gold_units) > 1 and is_cross_article_or_annex(q.gold_units) for q in answerable
        ),
        with_annex=sum(any(u.startswith("anx-") for u in q.gold_units) for q in answerable),
        with_recital=sum(any(u.startswith("rct-") for u in q.gold_units) for q in answerable),
        definition_refs=sum(u.startswith("art-3-") for u in golds),
        max_article=max(articles, default=None),
        areas={label: areas[label] for label in AREA_ORDER if areas[label]},
        kinds=dict(sorted(Counter(kinds[u] for u in golds).items())),
        mean_overlap=_mean(overlaps),
        unanswerable_vocab=_mean([_share(_tokens(q.question), corpus_vocab) for q in unanswerable]),
    )


def _pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else f"{part}/0"


def format_stats(s: SplitStats) -> str:
    areas = ", ".join(f"{label} {count}" for label, count in s.areas.items()) or "none"
    kinds = ", ".join(f"{kind} {count}" for kind, count in s.kinds.items()) or "none"
    return "\n".join(
        [
            f"{s.split}: {s.total} questions, {s.answerable} answerable, {s.unanswerable} unanswerable",
            f"  gold refs {s.gold_refs} ({s.distinct_gold} distinct), highest article {s.max_article}",
            f"  gold refs by area: {areas}",
            f"  gold refs by kind: {kinds}",
            f"  Art. 3 definitions: {_pct(s.definition_refs, s.gold_refs)} of gold refs",
            f"  multi-unit: {_pct(s.multi_unit, s.total)} of questions, "
            f"{s.cross_article_or_annex} cross-article or annex",
            f"  questions with annex evidence {s.with_annex}, with recital evidence {s.with_recital}",
            f"  question-to-gold token overlap: mean {s.mean_overlap:.3f}",
            f"  unanswerable tokens found in corpus: mean {s.unanswerable_vocab:.3f}",
        ]
    )


def _load_units(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {r["id"]: r["text"] for r in rows}, {r["id"]: r["kind"] for r in rows}


def _gold_set(questions: Iterable[Question]) -> set[str]:
    return {u for q in questions for u in q.gold_units}


def same_gold_set(dev: Iterable[Question], test: Iterable[Question]) -> int:
    """Test questions whose gold set equals some dev question's: likely the same topic twice."""
    dev_sets = {frozenset(q.gold_units) for q in dev if q.gold_units}
    return sum(frozenset(q.gold_units) in dev_sets for q in test if q.gold_units)


def report(directory: Path, units_path: Path) -> str:
    """Statistics for dev and test. Rows that fail the schema are skipped; run `validate` for those."""
    texts, kinds = _load_units(units_path)
    by_split = {}
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        rows, _ = _read_rows(path) if path.exists() else ([], [])
        questions = [q for _, q in rows if all(u in texts for u in q.gold_units)]
        by_split[split] = questions
    blocks = [format_stats(split_stats(split, qs, texts, kinds)) for split, qs in by_split.items()]
    shared = len(_gold_set(by_split["dev"]) & _gold_set(by_split["test"]))
    same = same_gold_set(by_split["dev"], by_split["test"])
    return (
        "\n".join(
            [
                *blocks,
                f"gold units shared by dev and test: {shared}",
                f"test questions with exactly the gold set of a dev question: {same}",
            ]
        )
        + "\n"
    )
