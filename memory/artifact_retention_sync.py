#!/usr/bin/env python3
"""Synchronize memory artifact references into SenseStore retention metadata.

The current SenseStore keeps vision and audio artifacts in one SQLite index.  The
``--vision-db`` and ``--audio-db`` options may therefore name the same database;
connections and updates are deduplicated by path.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


from ..config import get, path
DEFAULT_MEMORY_DB = path("paths.memory_db")
DEFAULT_SENSE_DB = path("paths.sense_db")

RETENTION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("retain", "INTEGER DEFAULT 0"),
    ("expires_at", "TEXT"),
    ("retention_status", "TEXT"),
    ("retention_reason", "TEXT"),
    ("referenced_by_json", "TEXT"),
)


@dataclass(slots=True)
class Summary:
    selected_artifacts_seen: int = 0
    deferred_artifacts_seen: int = 0
    vision_updated: int = 0
    audio_updated: int = 0
    missing_artifacts: int = 0
    skipped: int = 0

    def print(self) -> None:
        for name in (
            "selected_artifacts_seen",
            "deferred_artifacts_seen",
            "vision_updated",
            "audio_updated",
            "missing_artifacts",
            "skipped",
        ):
            print(f"{name}: {getattr(self, name)}")


@dataclass(slots=True)
class MemoryReferences:
    selected: dict[str, set[str]] = field(default_factory=dict)
    deferred: dict[str, set[str]] = field(default_factory=dict)

    @property
    def artifact_ids(self) -> set[str]:
        return set(self.selected) | set(self.deferred)

    def references_for(self, artifact_id: str) -> set[str]:
        return self.selected.get(artifact_id, set()) | self.deferred.get(
            artifact_id, set()
        )

    def status_for(self, artifact_id: str) -> str:
        return "selected" if artifact_id in self.selected else "deferred"


@dataclass(slots=True)
class SenseDatabase:
    path: Path
    modalities: set[str] = field(default_factory=set)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def connect_read_only(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA busy_timeout=30000")
    return connection


def table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    escaped = table.replace('"', '""')
    rows = connection.execute(f'PRAGMA table_info("{escaped}")').fetchall()
    return {str(row[1]) for row in rows}


def load_memory_references(
    path: Path, summary: Summary
) -> MemoryReferences:
    references = MemoryReferences()
    connection = connect_read_only(path)
    try:
        memory_columns = table_columns(connection, "memories")
        artifact_columns = table_columns(connection, "memory_artifacts")
        if not {"memory_id", "status"}.issubset(memory_columns):
            raise RuntimeError("memory database has no compatible memories table")
        if not {"memory_id", "artifact_id"}.issubset(artifact_columns):
            raise RuntimeError(
                "memory database has no compatible memory_artifacts table"
            )

        rows = connection.execute(
            """
            SELECT m.memory_id, m.status, ma.artifact_id
            FROM memories AS m
            JOIN memory_artifacts AS ma ON ma.memory_id = m.memory_id
            WHERE m.status IN ('selected', 'deferred')
            ORDER BY ma.artifact_id, m.memory_id
            """
        )
        for row in rows:
            memory_id = str(row["memory_id"] or "").strip()
            artifact_id = str(row["artifact_id"] or "").strip()
            status = str(row["status"] or "").strip()
            if not memory_id or not artifact_id or status not in {
                "selected",
                "deferred",
            }:
                summary.skipped += 1
                continue
            target = (
                references.selected
                if status == "selected"
                else references.deferred
            )
            target.setdefault(artifact_id, set()).add(memory_id)

    finally:
        connection.close()

    summary.selected_artifacts_seen = len(references.selected)
    summary.deferred_artifacts_seen = len(references.deferred)
    return references


def configured_databases(vision_db: Path, audio_db: Path) -> list[SenseDatabase]:
    databases: dict[Path, SenseDatabase] = {}
    for modality, path in (("vision", vision_db), ("audio", audio_db)):
        resolved = path.expanduser().resolve()
        database = databases.setdefault(resolved, SenseDatabase(path=resolved))
        database.modalities.add(modality)
    return list(databases.values())


def modality_from_artifact_id(artifact_id: str) -> str | None:
    for modality in ("vision", "audio"):
        if artifact_id.startswith(f"{modality}_"):
            return modality
    return None


def eligible_for_database(artifact_id: str, database: SenseDatabase) -> bool:
    modality = modality_from_artifact_id(artifact_id)
    return modality is None or modality in database.modalities


def decode_json_object(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, str):
        return None
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        return None
    return decoded if isinstance(decoded, dict) else None


def decode_references(value: Any) -> set[str]:
    if value is None:
        return set()
    decoded: Any = value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            decoded = [value]
    if isinstance(decoded, str):
        decoded = [decoded]
    if not isinstance(decoded, list):
        return set()
    return {str(item).strip() for item in decoded if str(item).strip()}


def latest_expiration(values: Iterable[Any]) -> tuple[datetime | None, str | None]:
    latest: datetime | None = None
    latest_text: str | None = None
    for value in values:
        parsed = parse_datetime(value)
        if parsed is not None and (latest is None or parsed > latest):
            latest = parsed
            latest_text = str(value)
    return latest, latest_text


def normalized_retain(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def row_value(row: sqlite3.Row, columns: set[str], name: str) -> Any:
    return row[name] if name in columns else None


def apply_policy(
    connection: sqlite3.Connection,
    row: sqlite3.Row,
    columns: set[str],
    *,
    artifact_id: str,
    status: str,
    memory_ids: set[str],
    inferred_modality: str | None,
    deferred_ttl_s: float,
    now: datetime,
    dry_run: bool,
    planned_columns: set[str] | None = None,
) -> tuple[str | None, list[str] | None]:
    planned_columns = planned_columns or set()
    snapshot: dict[str, Any] | None = None
    if "snapshot" in columns:
        snapshot = decode_json_object(row["snapshot"])
        if snapshot is None:
            return None, None

    modality = str(
        row_value(row, columns, "modality")
        or (snapshot or {}).get("modality")
        or inferred_modality
        or ""
    ).strip()
    if modality not in {"vision", "audio"}:
        return None, None

    existing_references: set[str] = set()
    if snapshot is not None:
        existing_references.update(decode_references(snapshot.get("referenced_by")))
    existing_references.update(
        decode_references(row_value(row, columns, "referenced_by_json"))
    )
    existing_references.update(
        decode_references(row_value(row, columns, "referenced_by"))
    )
    single_reference = row_value(row, columns, "referenced_by_memory_id")
    if single_reference:
        existing_references.add(str(single_reference))

    desired_references = sorted(existing_references | memory_ids)
    reason = f"memory_{status}"

    snapshot_retain = normalized_retain((snapshot or {}).get("retain", False))
    direct_retain = normalized_retain(row_value(row, columns, "retain"))
    expiration_values = [row_value(row, columns, "expires_at")]
    if snapshot is not None:
        expiration_values.append(snapshot.get("expires_at"))
    existing_expiration, existing_expiration_text = latest_expiration(
        expiration_values
    )

    if status == "selected":
        desired_retain = True
        desired_expiration = None
    else:
        desired_retain = False
        requested_expiration = now + timedelta(seconds=deferred_ttl_s)
        policy_is_current = (
            row_value(row, columns, "retention_status") == "deferred"
            and row_value(row, columns, "retention_reason") == reason
            and not direct_retain
            and not snapshot_retain
            and memory_ids.issubset(existing_references)
            and existing_expiration is not None
            and existing_expiration > now
        )
        if policy_is_current:
            # Preserve an active lease when its policy and references are unchanged.
            # This makes repeated syncs idempotent instead of moving expires_at by
            # the few milliseconds between runs.
            desired_expiration = existing_expiration_text
        elif existing_expiration is not None and existing_expiration > requested_expiration:
            desired_expiration = existing_expiration_text
        else:
            desired_expiration = utc_iso(requested_expiration)

    changes: dict[str, Any] = {}
    if snapshot is not None:
        desired_snapshot = dict(snapshot)
        desired_snapshot.update(
            {
                "retain": desired_retain,
                "expires_at": desired_expiration,
                "retention_status": status,
                "retention_reason": reason,
                "referenced_by": desired_references,
            }
        )
        if desired_snapshot != snapshot:
            changes["snapshot"] = json.dumps(
                desired_snapshot, ensure_ascii=False, separators=(",", ":")
            )

    direct_values = {
        "retain": 1 if desired_retain else 0,
        "expires_at": desired_expiration,
        "retention_status": status,
        "retention_reason": reason,
        "referenced_by_json": json.dumps(
            desired_references, ensure_ascii=False, separators=(",", ":")
        ),
    }
    if "referenced_by" in columns:
        direct_values["referenced_by"] = direct_values["referenced_by_json"]
    if "referenced_by_memory_id" in columns:
        direct_values["referenced_by_memory_id"] = (
            sorted(memory_ids)[0] if memory_ids else None
        )

    for name, desired in direct_values.items():
        if name not in columns:
            if name in planned_columns:
                changes[name] = desired
            continue
        current = row[name]
        if name == "retain":
            equal = normalized_retain(current) == desired_retain
        elif name in {"referenced_by_json", "referenced_by"}:
            equal = decode_references(current) == set(desired_references)
        else:
            equal = current == desired
        if not equal:
            changes[name] = desired

    if not changes:
        return modality, []

    changed_fields = sorted(changes)
    if "updated_at" in columns:
        changes["updated_at"] = utc_iso(now)
    if not dry_run:
        assignments = ", ".join(f'"{name}" = ?' for name in changes)
        connection.execute(
            f'UPDATE artifacts SET {assignments} WHERE artifact_id = ?',
            [*changes.values(), artifact_id],
        )
    return modality, changed_fields


def synchronize_database(
    database: SenseDatabase,
    references: MemoryReferences,
    summary: Summary,
    matched: set[str],
    *,
    deferred_ttl_s: float,
    now: datetime,
    dry_run: bool,
) -> None:
    if not database.path.is_file():
        print(f"warning: sense database not found: {database.path}")
        return

    connection = (
        connect_read_only(database.path)
        if dry_run
        else sqlite3.connect(str(database.path), timeout=30.0)
    )
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA busy_timeout=30000")
        columns = table_columns(connection, "artifacts")
        if "artifact_id" not in columns:
            raise RuntimeError(
                f"sense database has no compatible artifacts table: {database.path}"
            )

        missing_columns = [
            (name, declaration)
            for name, declaration in RETENTION_COLUMNS
            if name not in columns
        ]
        if dry_run:
            for name, declaration in missing_columns:
                print(
                    f"DRY-RUN schema {database.path}: "
                    f"ADD COLUMN {name} {declaration}"
                )
        else:
            connection.execute("BEGIN IMMEDIATE")
            for name, declaration in missing_columns:
                connection.execute(
                    f'ALTER TABLE artifacts ADD COLUMN "{name}" {declaration}'
                )
            columns = table_columns(connection, "artifacts")

        planned_columns = {name for name, _ in missing_columns} if dry_run else set()

        for artifact_id in sorted(references.artifact_ids):
            if not eligible_for_database(artifact_id, database):
                continue
            row = connection.execute(
                "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
            if row is None:
                continue

            inferred = modality_from_artifact_id(artifact_id)
            modality, changed_fields = apply_policy(
                connection,
                row,
                columns,
                artifact_id=artifact_id,
                status=references.status_for(artifact_id),
                memory_ids=references.references_for(artifact_id),
                inferred_modality=inferred,
                deferred_ttl_s=deferred_ttl_s,
                now=now,
                dry_run=dry_run,
                planned_columns=planned_columns,
            )
            if modality is None or changed_fields is None:
                summary.skipped += 1
                continue

            matched.add(artifact_id)
            if not changed_fields:
                summary.skipped += 1
                continue
            if modality == "vision":
                summary.vision_updated += 1
            else:
                summary.audio_updated += 1
            if dry_run:
                print(
                    f"DRY-RUN {modality} {artifact_id}: "
                    f"status={references.status_for(artifact_id)} "
                    f"fields={','.join(changed_fields)}"
                )

        if not dry_run:
            connection.commit()
    except Exception:
        if not dry_run:
            connection.rollback()
        raise
    finally:
        connection.close()


def sync_artifact_retention(
    *,
    memory_db: Path,
    vision_db: Path,
    audio_db: Path,
    deferred_ttl_s: float,
    dry_run: bool,
) -> Summary:
    if deferred_ttl_s < 0:
        raise ValueError("deferred_ttl_s must be non-negative")

    summary = Summary()
    references = load_memory_references(memory_db, summary)
    matched: set[str] = set()
    now = utc_now()
    for database in configured_databases(vision_db, audio_db):
        synchronize_database(
            database,
            references,
            summary,
            matched,
            deferred_ttl_s=deferred_ttl_s,
            now=now,
            dry_run=dry_run,
        )
    summary.missing_artifacts = len(references.artifact_ids - matched)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Synchronize selected/deferred memory references into shared "
            "SenseStore artifact retention metadata."
        )
    )
    parser.add_argument("--memory-db", default=DEFAULT_MEMORY_DB, type=Path)
    parser.add_argument(
        "--vision-db",
        default=DEFAULT_SENSE_DB,
        type=Path,
        help="vision SenseStore database (default: shared data/senses/index.sqlite3)",
    )
    parser.add_argument(
        "--audio-db",
        default=DEFAULT_SENSE_DB,
        type=Path,
        help="audio SenseStore database (default: shared data/senses/index.sqlite3)",
    )
    parser.add_argument("--deferred-ttl-s", default=get("memory.deferred_artifact_ttl_s"), type=float)
    parser.add_argument(
        "--dry-run", action="store_true", help="report changes without writing"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = sync_artifact_retention(
            memory_db=args.memory_db,
            vision_db=args.vision_db,
            audio_db=args.audio_db,
            deferred_ttl_s=args.deferred_ttl_s,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, RuntimeError, sqlite3.Error, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    summary.print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
