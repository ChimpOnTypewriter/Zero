"""Validate an EventLogger JSONL ledger without changing runtime behavior."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO


# Allow ``python tools/validate_event_log.py`` from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
from ..config import path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.event_schemas import EVENT_SCHEMAS, TypeSpec  # noqa: E402


DEFAULT_LOG = path("paths.events")
MAX_REPORTED_ISSUES = 20
TOP_ERROR_COUNT = 5


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    code: str
    message: str
    line_number: int | None = None
    event_type: str | None = None


@dataclass(slots=True)
class ValidationSummary:
    total_events: int = 0
    invalid_events: int = 0
    unknown_types: Counter[str] = field(default_factory=Counter)
    error_counts: Counter[str] = field(default_factory=Counter)
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return self.invalid_events > 0

    def add(self, issues: list[ValidationIssue]) -> None:
        if not issues:
            return
        self.invalid_events += 1
        for issue in issues:
            self.error_counts[issue.message] += 1
            if issue.code == "unknown_event_type" and issue.event_type is not None:
                self.unknown_types[issue.event_type] += 1
            if len(self.issues) < MAX_REPORTED_ISSUES:
                self.issues.append(issue)


def _type_name(expected: TypeSpec) -> str:
    choices = expected if isinstance(expected, tuple) else (expected,)
    names = []
    for choice in choices:
        name = "null" if choice is type(None) else choice.__name__
        if name not in names:
            names.append(name)
    return " or ".join(names)


def _matches_type(value: object, expected: TypeSpec) -> bool:
    # EventLogger intentionally replaces large/binary values with this marker.
    if value == "<omitted>":
        return True

    choices = expected if isinstance(expected, tuple) else (expected,)
    # bool is an int subclass, but almost always indicates a corrupt numeric field.
    if isinstance(value, bool) and bool not in choices:
        return False
    return isinstance(value, choices)


def validate_event(
    record: object,
    *,
    line_number: int | None = None,
) -> list[ValidationIssue]:
    """Validate one current or legacy event record and return all issues."""

    issues: list[ValidationIssue] = []
    if not isinstance(record, dict):
        return [ValidationIssue("invalid_record", "event must be a JSON object", line_number)]

    event_type = record.get("event_type", record.get("type"))
    if not isinstance(event_type, str) or not event_type:
        issues.append(
            ValidationIssue(
                "invalid_event_type",
                "event type must be a non-empty string",
                line_number,
            )
        )
        return issues

    schema = EVENT_SCHEMAS.get(event_type)
    if schema is None:
        issues.append(
            ValidationIssue(
                "unknown_event_type",
                f"unknown event type: {event_type}",
                line_number,
                event_type,
            )
        )

    payload = record.get("payload")
    if not isinstance(payload, dict):
        issues.append(
            ValidationIssue(
                "invalid_payload_type",
                f"{event_type}: payload expected dict, got {type(payload).__name__}",
                line_number,
                event_type,
            )
        )
        return issues

    if schema is None:
        return issues

    for field_name, expected in schema.required.items():
        if field_name not in payload:
            issues.append(
                ValidationIssue(
                    "missing_required_field",
                    f"{event_type}: missing required payload field '{field_name}'",
                    line_number,
                    event_type,
                )
            )

    expected_fields = {**schema.optional, **schema.required}
    for field_name, expected in expected_fields.items():
        if field_name not in payload:
            continue
        value = payload[field_name]
        try:
            matches = _matches_type(value, expected)
        except Exception:
            # A bizarre user-defined value should be reported, never fatal.
            matches = False
        if not matches:
            issues.append(
                ValidationIssue(
                    "suspicious_field_type",
                    (
                        f"{event_type}: payload field '{field_name}' expected "
                        f"{_type_name(expected)}, got {type(value).__name__}"
                    ),
                    line_number,
                    event_type,
                )
            )

    return issues


def validate_event_log(path: str | Path) -> ValidationSummary:
    """Stream a JSONL event log and return a bounded validation summary."""

    summary = ValidationSummary()
    # ``utf-8-sig`` is identical to UTF-8 except that it also tolerates a BOM
    # occasionally added by Windows tooling.
    with Path(path).open("r", encoding="utf-8-sig") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            if not line.strip():
                continue
            summary.total_events += 1
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeError) as exc:
                summary.add(
                    [
                        ValidationIssue(
                            "invalid_json",
                            f"invalid JSON: {exc}",
                            line_number,
                        )
                    ]
                )
                continue
            summary.add(validate_event(record, line_number=line_number))
    return summary


def print_summary(
    summary: ValidationSummary,
    *,
    output: TextIO = sys.stdout,
) -> None:
    """Print representative issues and a concise aggregate summary."""

    if summary.issues:
        print("Validation issues:", file=output)
        for issue in summary.issues:
            location = f"line {issue.line_number}: " if issue.line_number else ""
            print(f"  {location}{issue.message}", file=output)
        unreported = sum(summary.error_counts.values()) - len(summary.issues)
        if unreported > 0:
            print(f"  ... {unreported} additional issue(s)", file=output)

    print("Summary:", file=output)
    print(f"  Total events: {summary.total_events}", file=output)
    print(f"  Unknown types: {len(summary.unknown_types)}", file=output)
    print(f"  Invalid events: {summary.invalid_events}", file=output)
    print("  Top errors:", file=output)
    if not summary.error_counts:
        print("    none", file=output)
    else:
        for message, count in summary.error_counts.most_common(TOP_ERROR_COUNT):
            print(f"    {count}x {message}", file=output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a JSONL event log.")
    parser.add_argument(
        "log_path",
        nargs="?",
        type=Path,
        help="event log path",
    )
    parser.add_argument(
        "--log",
        dest="log_option",
        type=Path,
        help=f"event log path (default: {DEFAULT_LOG})",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit nonzero when validation errors are found",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log_path = args.log_option or args.log_path or DEFAULT_LOG
    try:
        summary = validate_event_log(log_path)
    except OSError as exc:
        print(f"validate_event_log: {exc}", file=sys.stderr)
        return 2

    print_summary(summary)
    return 1 if args.strict and summary.has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
