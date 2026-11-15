"""Question schema, file validation and the test-split seal.

Files: data/questions/{dev,test}.jsonl, one JSON object per line:

    {"id": "dev-001",
     "question": "...",                 # the author's own words
     "answerable": true,
     "gold_units": ["art-6-2"],         # unit IDs from data/processed/units.jsonl
     "answer": "short reference answer"}

Unanswerable questions have "answerable": false, "gold_units": [] and "answer": null.
data/questions/examples.jsonl shows the format and is excluded from every metric.

The test split is sealed: load_questions("test") raises unless the environment
variable RAG_EVAL_UNSEAL_TEST=1 is set, which happens once, for the final run.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from rag_eval_aiact.config import (
    NEAR_DUPLICATE_JACCARD,
    QUESTIONS_DIR,
    TARGET_COUNTS,
    TARGET_UNANSWERABLE_SHARE,
    TEST_SHA256,
    UNANSWERABLE_SHARE_TOLERANCE,
    UNITS_PATH,
)

UNSEAL_ENV = "RAG_EVAL_UNSEAL_TEST"
SPLITS = ("dev", "test")
MIN_QUESTION_CHARS = 15
UnitId = Annotated[str, StringConstraints(pattern=r"^(art|rct|anx)(-[A-Za-z0-9]+)+$")]


class Question(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^(dev|test|example)-\d{3}$")
    question: str
    answerable: StrictBool
    gold_units: tuple[UnitId, ...]
    answer: str | None = None

    @field_validator("question")
    @classmethod
    def _long_enough(cls, text: str) -> str:
        if len(text.strip()) < MIN_QUESTION_CHARS:
            raise ValueError(f"question must have at least {MIN_QUESTION_CHARS} non-blank characters")
        return text

    @field_validator("gold_units")
    @classmethod
    def _unique_units(cls, units: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(units)) != len(units):
            raise ValueError("gold_units contains duplicates")
        return units

    @model_validator(mode="after")
    def _answerable_consistency(self) -> Self:
        has_answer = bool(self.answer and self.answer.strip())
        if self.answerable and not (self.gold_units and has_answer):
            raise ValueError("answerable questions need gold_units and a non-empty answer")
        if not self.answerable and (self.gold_units or self.answer is not None):
            raise ValueError("unanswerable questions must have empty gold_units and answer null")
        return self

    @property
    def split(self) -> str:
        return self.id.split("-", 1)[0]


@dataclass(frozen=True)
class Report:
    split: str
    errors: list[str] = field(default_factory=list)
    total: int = 0
    unanswerable: int = 0
    multi_unit: int = 0


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalise(text: str) -> str:
    """NFKC, lower case, punctuation and symbols to spaces, collapsed whitespace."""
    folded = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^\w]+", " ", folded).split())


def _read_rows(path: Path) -> tuple[list[tuple[int, Question]], list[str]]:
    rows: list[tuple[int, Question]] = []
    errors: list[str] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append((number, Question(**json.loads(line))))
        except (json.JSONDecodeError, TypeError, ValidationError) as error:
            first = str(error).splitlines()[0]
            errors.append(f"{path.name}:{number}: {first}")
    return rows, errors


def validate_file(path: Path, split: str, known_units: set[str]) -> Report:
    rows, errors = _read_rows(path)
    seen: set[str] = set()
    for number, question in rows:
        where = f"{path.name}:{number}"
        if question.id in seen:
            errors.append(f"{where}: duplicate id {question.id}")
        seen.add(question.id)
        if question.split != split:
            errors.append(f"{where}: id {question.id} does not belong to split {split!r}")
        missing = [u for u in question.gold_units if u not in known_units]
        if missing:
            errors.append(f"{where}: unknown gold unit(s) {', '.join(missing)}")
    questions = [question for _, question in rows]
    return Report(
        split=split,
        errors=errors,
        total=len(questions),
        unanswerable=sum(not x.answerable for x in questions),
        multi_unit=sum(len(x.gold_units) > 1 for x in questions),
    )


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def duplicate_question_errors(paths: dict[str, Path]) -> list[str]:
    """Repeated or near-identical questions within or across files.

    Across dev and test this is a leak (a test item would be tuned on); a test
    question copied into the public examples file would also be exposed.
    """
    seen: list[tuple[str, str, set[str]]] = []
    errors: list[str] = []
    for path in paths.values():
        if not path.exists():
            continue
        rows, _ = _read_rows(path)
        for number, question in rows:
            text = _normalise(question.question)
            tokens = set(text.split())
            match = next(
                (
                    qid
                    for qid, other, other_tokens in seen
                    if other == text or _jaccard(tokens, other_tokens) >= NEAR_DUPLICATE_JACCARD
                ),
                None,
            )
            if match is not None:
                errors.append(f"{path.name}:{number}: {question.id} repeats or nearly repeats {match}")
            seen.append((question.id, text, tokens))
    return errors


def target_errors(report: Report) -> list[str]:
    errors = []
    expected = TARGET_COUNTS[report.split]
    if report.total != expected:
        errors.append(f"{report.split}: {report.total} questions, protocol target {expected}")
    share = report.unanswerable / report.total if report.total else 0.0
    if abs(share - TARGET_UNANSWERABLE_SHARE) > UNANSWERABLE_SHARE_TOLERANCE:
        errors.append(
            f"{report.split}: unanswerable share {share:.2f}, protocol target {TARGET_UNANSWERABLE_SHARE:.2f}"
        )
    return errors


def load_questions(
    split: str,
    directory: Path = QUESTIONS_DIR,
    known_units: set[str] | None = None,
    test_sha256: str | None = TEST_SHA256,
) -> list[Question]:
    """Load a split for evaluation, with the same checks as `questions validate`.

    The test split opens only when RAG_EVAL_UNSEAL_TEST=1 is set, its hash is
    pinned in config.TEST_SHA256, and the file still matches that hash.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    path = directory / f"{split}.jsonl"
    if split == "test":
        _check_seal(path, test_sha256)
    report = validate_file(path, split, _known_units() if known_units is None else known_units)
    if report.errors:
        raise ValueError("invalid question file:\n" + "\n".join(report.errors))
    rows, _ = _read_rows(path)
    return [question for _, question in rows]


def _check_seal(path: Path, pinned: str | None) -> None:
    if os.environ.get(UNSEAL_ENV) != "1":
        raise PermissionError(f"the test split is sealed; set {UNSEAL_ENV}=1 only for the single final run")
    if pinned is None:
        raise PermissionError(
            "the test split hash is not pinned in config.TEST_SHA256; freeze the protocol first"
        )
    actual = file_sha256(path)
    if actual != pinned:
        raise PermissionError(
            f"test split hash {actual} does not match the pinned {pinned}; the file changed"
        )


# --- CLI -------------------------------------------------------------------


def _known_units() -> set[str]:
    with UNITS_PATH.open(encoding="utf-8") as handle:
        return {json.loads(line)["id"] for line in handle if line.strip()}


def _cmd_validate(final: bool) -> int:
    known = _known_units()
    errors: list[str] = []
    lines: list[str] = []
    for split in ("example", *SPLITS):
        path = QUESTIONS_DIR / f"{'examples' if split == 'example' else split}.jsonl"
        if not path.exists():
            errors.extend([f"{path.name}: missing"] if final else [])
            lines.append(f"{split}: not written yet")
            continue
        report = validate_file(path, split, known)
        errors.extend(report.errors)
        if final and split in SPLITS:
            errors.extend(target_errors(report))
        lines.append(
            f"{split}: {report.total} questions, {report.unanswerable} unanswerable, "
            f"{report.multi_unit} multi-unit, {len(report.errors)} errors"
        )
    errors.extend(
        duplicate_question_errors(
            {split: QUESTIONS_DIR / f"{split}.jsonl" for split in SPLITS}
            | {"example": QUESTIONS_DIR / "examples.jsonl"}
        )
    )
    sys.stdout.write("\n".join(lines + errors) + "\n")
    return 1 if errors else 0


def _cmd_hash() -> int:
    path = QUESTIONS_DIR / "test.jsonl"
    if not path.exists():
        sys.stderr.write(f"{path.name}: missing\n")
        return 1
    sys.stdout.write(f"{file_sha256(path)}  data/questions/{path.name}\n")
    return 0


def _cmd_stats() -> int:
    # Imported here because stats builds on this module (Question, _read_rows).
    from rag_eval_aiact.stats import report

    sys.stdout.write(report(QUESTIONS_DIR, UNITS_PATH))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_aiact.questions")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="check question files against the schema and corpus")
    validate.add_argument("--final", action="store_true", help="also enforce protocol counts")
    commands.add_parser("hash", help="print the SHA-256 of the test split for PROTOCOL.md")
    commands.add_parser("stats", help="aggregate coverage statistics, without question text")
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _cmd_validate(args.final)
    return _cmd_hash() if args.command == "hash" else _cmd_stats()


if __name__ == "__main__":
    raise SystemExit(main())
