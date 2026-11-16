"""Answer metrics (PROTOCOL.md section 6).

A citation is the text inside one pair of square brackets. Several references
in one pair separated by ";" count as separate citations ("[Art. 6(2); Art.
6(3)]"); commas do not split, because references such as "Annex III, point 1"
contain them. Repeated citation strings count once. A string that is not the
`ref` of any unit stays in the denominator as a wrong citation.

Abstention is the exact output NOT_IN_DOCUMENT after stripping leading and
trailing whitespace; anything else is an answer.
"""

import re
from collections.abc import Mapping, Sequence

ABSTAIN = "NOT_IN_DOCUMENT"
BRACKETS = re.compile(r"\[([^\[\]]+)\]")


def is_abstention(output: str) -> bool:
    return output.strip() == ABSTAIN


def citations(output: str) -> list[str]:
    """Citation strings in order of first appearance, without repeats."""
    out: list[str] = []
    for inside in BRACKETS.findall(output):
        for part in inside.split(";"):
            ref = part.strip()
            if ref and ref not in out:
                out.append(ref)
    return out


def cited_units(output: str, unit_by_ref: Mapping[str, str]) -> list[str | None]:
    """Unit ID for each citation string; None when no unit has that reference."""
    return [unit_by_ref.get(ref) for ref in citations(output)]


def citation_precision(cited: Sequence[str | None], gold: Sequence[str]) -> float:
    """Cited units that are gold / all citations, unknown ones included; 0 without citations."""
    if not cited:
        return 0.0
    return sum(unit in gold for unit in cited) / len(cited)


def citation_recall(cited: Sequence[str | None], gold: Sequence[str]) -> float:
    """Gold units cited at least once / all gold units."""
    return sum(unit in cited for unit in set(gold)) / len(set(gold))
