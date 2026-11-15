"""Re-run the seed-0 split allocation from PROTOCOL.md section 2 and compare it with the files.

The pool is rebuilt from dev.jsonl + test.jsonl and the stratum memberships in
NOTES.md. The allocation is then repeated: Mulberry32 seeded with 0, descending
Fisher-Yates, each stratum sorted by question text before shuffling. The output
is only whether the result matches the committed files, never question text.
"""

import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from rag_eval_aiact.config import QUESTIONS_DIR, ROOT
from rag_eval_aiact.questions import Question, _read_rows
from rag_eval_aiact.stats import is_cross_article_or_annex

MASK = 0xFFFFFFFF
NOTES_PATH = ROOT / "NOTES.md"

# Dev counts per (topic, evidence) and per unanswerable stratum, in visit order (PROTOCOL.md section 2).
ANSWERABLE_DEV_COUNTS = {
    "Articles 1–4": (5, 1, 0),
    "Article 5": (3, 0, 0),
    "Classification / Annexes I and III": (2, 0, 4),
    "Articles 8–49": (7, 0, 1),
    "Articles 50–56": (4, 0, 1),
    "Articles 57–94": (3, 1, 0),
    "Articles 95–113": (3, 1, 0),
    "Recitals": (2, 0, 0),
}
UNANSWERABLE_DEV_COUNTS = {
    "Standards, templates and codes": 4,
    "National details": 4,
    "Later events": 3,
    "Out-of-domain controls": 1,
}


def mulberry32(seed: int) -> Callable[[], float]:
    """The common JavaScript Mulberry32 PRNG, with 32-bit unsigned arithmetic."""
    state = seed & MASK

    def random() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & MASK
        t = ((state ^ (state >> 15)) * (state | 1)) & MASK
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & MASK
        return ((t ^ (t >> 14)) & MASK) / 2**32

    return random


def shuffle(items: Sequence[str], random: Callable[[], float]) -> list[str]:
    """Descending Fisher-Yates: for i = n-1 .. 1, swap i with j = floor(random() * (i + 1))."""
    out = list(items)
    for i in range(len(out) - 1, 0, -1):
        j = int(random() * (i + 1))
        out[i], out[j] = out[j], out[i]
    return out


def evidence(question: Question) -> int:
    """0 single unit, 1 same-article multi, 2 cross-article or annex multi."""
    if len(question.gold_units) == 1:
        return 0
    return 2 if is_cross_article_or_annex(question.gold_units) else 1


def memberships(notes: str) -> dict[str, list[str]]:
    """Stratum name -> question IDs, from the two tables in NOTES.md."""
    out: dict[str, list[str]] = {}
    for line in notes.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0] in ANSWERABLE_DEV_COUNTS | UNANSWERABLE_DEV_COUNTS:
            out[cells[0]] = re.findall(r"(?:dev|test)-\d{3}", cells[1] + " " + cells[2])
    return out


def allocate(strata: dict[str, list[Question]], seed: int = 0) -> tuple[list[str], list[str]]:
    """Dev and test question texts in final ID order."""
    random = mulberry32(seed)
    dev: list[str] = []
    test: list[str] = []

    def take(pool: list[str], count: int) -> None:
        shuffled = shuffle(sorted(pool), random)
        dev.extend(shuffled[:count])
        test.extend(shuffled[count:])

    for topic, counts in ANSWERABLE_DEV_COUNTS.items():
        for kind, count in enumerate(counts):
            take([q.question for q in strata[topic] if evidence(q) == kind], count)
    for stratum, count in UNANSWERABLE_DEV_COUNTS.items():
        take([q.question for q in strata[stratum]], count)
    return shuffle(dev, random), shuffle(test, random)


def check(directory: Path = QUESTIONS_DIR, notes_path: Path = NOTES_PATH) -> dict[str, bool]:
    files = {s: [q for _, q in _read_rows(directory / f"{s}.jsonl")[0]] for s in ("dev", "test")}
    by_id = {q.id: q for qs in files.values() for q in qs}
    members = memberships(notes_path.read_text(encoding="utf-8"))
    strata = {name: [by_id[i] for i in ids] for name, ids in members.items()}
    listed = sorted(i for ids in members.values() for i in ids)
    dev, test = allocate(strata)
    actual_dev = [q.question for q in files["dev"]]
    actual_test = [q.question for q in files["test"]]
    return {
        "every question listed once in NOTES.md": listed == sorted(by_id),
        "dev membership": set(dev) == set(actual_dev),
        "test membership": set(test) == set(actual_test),
        "dev ID order": dev == actual_dev,
        "test ID order": test == actual_test,
    }


def main() -> int:
    results = check()
    for name, ok in results.items():
        sys.stdout.write(f"{'match' if ok else 'MISMATCH'}: {name}\n")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
