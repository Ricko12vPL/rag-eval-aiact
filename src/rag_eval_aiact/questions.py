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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from rag_eval_aiact.config import (
    QUESTIONS_DIR,
    TARGET_COUNTS,
    TARGET_UNANSWERABLE_SHARE,
    UNANSWERABLE_SHARE_TOLERANCE,
    UNITS_PATH,
)

UNSEAL_ENV = "RAG_EVAL_UNSEAL_TEST"
SPLITS = ("dev", "test")
MIN_QUESTION_CHARS = 15


class Question(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^(dev|test|example)-\d{3}$")
    question: str = Field(min_length=MIN_QUESTION_CHARS)
    answerable: bool
    gold_units: tuple[str, ...]
    answer: str | None = None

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
    return re.sub(r"\s+", " ", text).strip().lower()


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


def cross_split_errors(dev_path: Path, test_path: Path) -> list[str]:
    """The same question text in dev and test would leak test items into tuning."""
    dev_rows, _ = _read_rows(dev_path)
    test_rows, _ = _read_rows(test_path)
    dev_texts = {_normalise(q.question) for _, q in dev_rows}
    return [
        f"{test_path.name}:{n}: {q.id} repeats a dev question"
        for n, q in test_rows
        if _normalise(q.question) in dev_texts
    ]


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


def load_questions(split: str, directory: Path = QUESTIONS_DIR) -> list[Question]:
    """Load a split for evaluation. The test split stays sealed unless explicitly unsealed."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and os.environ.get(UNSEAL_ENV) != "1":
        raise PermissionError(f"the test split is sealed; set {UNSEAL_ENV}=1 only for the single final run")
    rows, errors = _read_rows(directory / f"{split}.jsonl")
    if errors:
        raise ValueError("invalid question file:\n" + "\n".join(errors))
    return [question for _, question in rows]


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
    dev, test = QUESTIONS_DIR / "dev.jsonl", QUESTIONS_DIR / "test.jsonl"
    if dev.exists() and test.exists():
        errors.extend(cross_split_errors(dev, test))
    sys.stdout.write("\n".join(lines + errors) + "\n")
    return 1 if errors else 0


def _cmd_hash() -> int:
    path = QUESTIONS_DIR / "test.jsonl"
    if not path.exists():
        sys.stderr.write(f"{path.name}: missing\n")
        return 1
    sys.stdout.write(f"{file_sha256(path)}  data/questions/{path.name}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_aiact.questions")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="check question files against the schema and corpus")
    validate.add_argument("--final", action="store_true", help="also enforce protocol counts")
    commands.add_parser("hash", help="print the SHA-256 of the test split for PROTOCOL.md")
    args = parser.parse_args(argv)
    return _cmd_validate(args.final) if args.command == "validate" else _cmd_hash()


if __name__ == "__main__":
    raise SystemExit(main())
