"""Replay an EventLogger JSONL ledger through the in-process EventBus."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import TextIO


# Allow ``python tools/replay_events.py`` from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
from ..config import path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.event_bus import Event, EventBus  # noqa: E402


DEFAULT_LOG = path("paths.events")


class EventParseError(ValueError):
    """Raised when a JSONL record cannot be reconstructed as an Event."""


class _NoOpLogger:
    """Prevent replayed events from being written back to the source ledger."""

    async def log_event(self, event_type: str, payload: dict[str, object]) -> None:
        return None


def _parse_timestamp(value: object) -> float:
    if isinstance(value, bool):
        raise EventParseError("timestamp must be a number or ISO-8601 string")

    if isinstance(value, (int, float)):
        timestamp = float(value)
    elif isinstance(value, str):
        text = value.strip()
        try:
            timestamp = float(text)
        except ValueError:
            try:
                timestamp = datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
            except ValueError as exc:
                raise EventParseError(f"invalid timestamp: {value!r}") from exc
    else:
        raise EventParseError("timestamp must be a number or ISO-8601 string")

    if not math.isfinite(timestamp):
        raise EventParseError("timestamp must be finite")
    return timestamp


def parse_event_line(line: str, *, line_number: int | None = None) -> Event:
    """Parse one current or legacy EventLogger JSONL record into an Event."""

    context = f"line {line_number}: " if line_number is not None else ""
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise EventParseError(f"{context}invalid JSON: {exc.msg}") from exc

    if not isinstance(record, dict):
        raise EventParseError(f"{context}event record must be a JSON object")

    event_type = record.get("type", record.get("event_type"))
    timestamp_value = record.get("timestamp", record.get("logged_at"))
    payload = record.get("payload")

    if not isinstance(event_type, str) or not event_type:
        raise EventParseError(f"{context}event type must be a non-empty string")
    if timestamp_value is None:
        raise EventParseError(f"{context}event timestamp is required")
    if not isinstance(payload, dict):
        raise EventParseError(f"{context}event payload must be a JSON object")

    source = record.get("source", "replay")
    priority = record.get("priority", 0.5)
    ttl_ms = record.get("ttl_ms")
    event_id = record.get("id", record.get("event_id"))

    if not isinstance(source, str):
        raise EventParseError(f"{context}event source must be a string")
    if isinstance(priority, bool) or not isinstance(priority, (int, float)):
        raise EventParseError(f"{context}event priority must be a number")
    priority = float(priority)
    if not math.isfinite(priority):
        raise EventParseError(f"{context}event priority must be finite")
    if ttl_ms is not None and (isinstance(ttl_ms, bool) or not isinstance(ttl_ms, int)):
        raise EventParseError(f"{context}event ttl_ms must be an integer or null")
    if event_id is not None and not isinstance(event_id, str):
        raise EventParseError(f"{context}event id must be a string")

    kwargs = {
        "type": event_type,
        "source": source,
        "payload": payload,
        "priority": priority,
        "timestamp": _parse_timestamp(timestamp_value),
        "ttl_ms": ttl_ms,
    }
    if event_id is not None:
        kwargs["id"] = event_id
    return Event(**kwargs)


def type_matches(event_type: str, prefix: str | None) -> bool:
    """Return whether an event type matches a CLI prefix expression."""

    if prefix is None:
        return True
    if prefix.endswith("*"):
        prefix = prefix[:-1]
    return event_type.startswith(prefix)


def iter_events(path: Path, *, type_prefix: str | None = None) -> Iterable[Event]:
    """Stream valid, matching events from a JSONL file."""

    with path.open("r", encoding="utf-8") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            if not line.strip():
                continue
            event = parse_event_line(line, line_number=line_number)
            if type_matches(event.type, type_prefix):
                yield event


async def replay_events(
    events: Iterable[Event],
    bus: EventBus,
    *,
    speed: float = 1.0,
    dry_run: bool = False,
    max_events: int | None = None,
    output: TextIO = sys.stdout,
) -> int:
    """Replay events with their original inter-event delays.

    Dry runs intentionally skip delays so a ledger can be inspected quickly.
    """

    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be a finite number greater than zero")
    if max_events is not None and max_events < 0:
        raise ValueError("max_events must be zero or greater")
    if max_events == 0:
        return 0

    previous_timestamp: float | None = None
    replayed = 0

    for event in events:
        if max_events is not None and replayed >= max_events:
            break

        if not dry_run and previous_timestamp is not None:
            delay = max(0.0, event.timestamp - previous_timestamp) / speed
            if delay:
                await asyncio.sleep(delay)

        if dry_run:
            print(json.dumps(event.to_dict(), ensure_ascii=False), file=output)
        else:
            await bus.publish(event)

        previous_timestamp = event.timestamp
        replayed += 1

    return replayed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay an EventLogger JSONL ledger through EventBus.",
    )
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="JSONL event log path")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="timing multiplier (default: 1.0; 2.0 is twice as fast)",
    )
    parser.add_argument(
        "--from-type",
        dest="type_prefix",
        help="only replay event types matching this prefix (for example, vision.*)",
    )
    parser.add_argument("--dry-run", action="store_true", help="print events without publishing")
    parser.add_argument("--max", dest="max_events", type=int, help="maximum events to replay")
    return parser


async def _run(args: argparse.Namespace) -> int:
    bus = EventBus(logger=_NoOpLogger())
    events = iter_events(args.log, type_prefix=args.type_prefix)
    return await replay_events(
        events,
        bus,
        speed=args.speed,
        dry_run=args.dry_run,
        max_events=args.max_events,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be a finite number greater than zero")
    if args.max_events is not None and args.max_events < 0:
        parser.error("--max must be zero or greater")

    try:
        replayed = asyncio.run(_run(args))
    except (OSError, EventParseError) as exc:
        parser.exit(1, f"replay_events: {exc}\n")

    if not args.dry_run:
        print(f"Replayed {replayed} event(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
