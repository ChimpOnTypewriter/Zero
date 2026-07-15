#!/usr/bin/env python3
"""
artifact_cleanup.py

Tier 1 artifact forgetting for Zero.

Retention sync decides what matters.
Cleanup only removes expired, unprotected artifacts.

This module:
- Opens one or more shared or modality-specific SenseStore SQLite databases.
- Finds artifacts that are expired and not retained.
- Refuses to delete artifacts with references / reference_count > 0.
- Deletes artifact files from disk.
- Removes deleted artifact rows from the sense store database.

It deliberately does NOT:
- Inspect memory.sqlite3
- Promote/demote memories
- Change retention policy
- Delete selected/deferred memories
- Summarize or compress memories
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


DEFAULT_TABLE_CANDIDATES = (
    "artifacts",
    "sense_artifacts",
    "artifact_index",
)

from ..config import path
DEFAULT_SENSE_DB = path("paths.sense_db")


@dataclass(slots=True)
class CleanupConfig:
    dry_run: bool = False
    vacuum: bool = False
    missing_file_deletes_row: bool = True


@dataclass(slots=True)
class ArtifactRow:
    artifact_id: str
    path: str | None
    retain: bool
    expires_at: str | None
    reference_count: int
    referenced_by: list[str]
    retention_status: str | None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DbCleanupStats:
    db_path: str
    table: str | None = None
    scanned: int = 0
    expired: int = 0
    retained_skipped: int = 0
    referenced_skipped: int = 0
    not_expired_skipped: int = 0
    missing_file_rows_removed: int = 0
    files_deleted: int = 0
    rows_deleted: int = 0
    errors: int = 0
    dry_run: bool = False

    def snapshot(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "table": self.table,
            "scanned": self.scanned,
            "expired": self.expired,
            "retained_skipped": self.retained_skipped,
            "referenced_skipped": self.referenced_skipped,
            "not_expired_skipped": self.not_expired_skipped,
            "missing_file_rows_removed": self.missing_file_rows_removed,
            "files_deleted": self.files_deleted,
            "rows_deleted": self.rows_deleted,
            "errors": self.errors,
            "dry_run": self.dry_run,
        }


def cleanup_sense_db(
    db_path: str | Path,
    *,
    table: str | None = None,
    config: CleanupConfig | None = None,
) -> DbCleanupStats:
    cfg = config or CleanupConfig()
    db_path = Path(db_path)
    stats = DbCleanupStats(db_path=str(db_path), dry_run=cfg.dry_run)

    if not db_path.exists():
        print(f"[artifact_cleanup] missing DB: {db_path}")
        stats.errors += 1
        return stats

    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row

    try:
        resolved_table = table or find_artifact_table(conn)
        stats.table = resolved_table

        if resolved_table is None:
            print(f"[artifact_cleanup] no artifact table found in {db_path}")
            stats.errors += 1
            return stats

        columns = table_columns(conn, resolved_table)
        if "artifact_id" not in columns or not {"path", "snapshot"}.intersection(
            columns
        ):
            print(
                f"[artifact_cleanup] table {resolved_table} must contain artifact_id "
                "and either path or snapshot"
            )
            stats.errors += 1
            return stats

        ensure_cleanup_indexes(conn, resolved_table, columns)
        now = datetime.now(timezone.utc)
        rows = cleanup_candidate_rows(conn, resolved_table, columns, now)

        with conn:
            for row in rows:
                stats.scanned += 1
                artifact = parse_artifact_row(row)

                if artifact.retain:
                    stats.retained_skipped += 1
                    continue

                if artifact.reference_count > 0 or artifact.referenced_by:
                    stats.referenced_skipped += 1
                    continue

                expires_at = parse_datetime(artifact.expires_at)
                if expires_at is None or expires_at > now:
                    stats.not_expired_skipped += 1
                    continue

                stats.expired += 1

                try:
                    removed_file = delete_artifact_file(
                        artifact.path,
                        dry_run=cfg.dry_run,
                    )

                    if removed_file:
                        stats.files_deleted += 1
                    else:
                        if cfg.missing_file_deletes_row:
                            stats.missing_file_rows_removed += 1
                        else:
                            continue

                    if not cfg.dry_run:
                        conn.execute(
                            f"DELETE FROM {quote_ident(resolved_table)} WHERE artifact_id = ?",
                            (artifact.artifact_id,),
                        )
                    stats.rows_deleted += 1

                except Exception as exc:
                    print(
                        "[artifact_cleanup] failed artifact "
                        f"{artifact.artifact_id}: {exc!r}"
                    )
                    stats.errors += 1

        if cfg.vacuum and not cfg.dry_run:
            conn.execute("VACUUM")

    finally:
        conn.close()

    return stats


def ensure_cleanup_indexes(
    conn: sqlite3.Connection,
    table: str,
    columns: set[str],
) -> None:
    if {"retain", "expires_at"}.issubset(columns):
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS {quote_ident('idx_' + table + '_cleanup_expiry')} "
            f"ON {quote_ident(table)}(retain, expires_at)"
        )
    if {"retention_status", "expires_at"}.issubset(columns):
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS {quote_ident('idx_' + table + '_retention_status_expiry')} "
            f"ON {quote_ident(table)}(retention_status, expires_at)"
        )


def cleanup_candidate_rows(
    conn: sqlite3.Connection,
    table: str,
    columns: set[str],
    now: datetime,
):
    if {"retain", "expires_at", "referenced_by_json"}.issubset(columns):
        return conn.execute(
            f"""
            SELECT *
            FROM {quote_ident(table)}
            WHERE (retain IS NULL OR retain = 0)
              AND expires_at IS NOT NULL
              AND expires_at <= ?
              AND (
                    referenced_by_json IS NULL
                 OR referenced_by_json = ''
                 OR referenced_by_json = '[]'
              )
            """,
            (now.isoformat(),),
        )
    return conn.execute(f"SELECT * FROM {quote_ident(table)}")


def find_artifact_table(conn: sqlite3.Connection) -> str | None:
    existing = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }

    for candidate in DEFAULT_TABLE_CANDIDATES:
        if candidate in existing:
            return candidate

    for table in existing:
        cols = table_columns(conn, table)
        if "artifact_id" in cols and {"path", "snapshot"}.intersection(cols):
            return table

    return None


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({quote_ident(table)})")
    }


def parse_artifact_row(row: sqlite3.Row) -> ArtifactRow:
    raw = dict(row)
    snapshot, snapshot_is_valid = json_object(raw.get("snapshot"))

    artifact_id = str(raw.get("artifact_id") or "")
    path = optional_str(raw.get("path")) or optional_str(snapshot.get("path"))

    # Protection metadata may be present in the canonical snapshot, mirrored
    # columns added by retention sync, or both. Treat either representation as
    # authoritative so a partially synchronized row is never deleted early.
    retain = truthy(raw.get("retain", False)) or truthy(
        snapshot.get("retain", False)
    )
    expires_at = latest_expiration(
        raw.get("expires_at"),
        snapshot.get("expires_at"),
    )
    retention_status = optional_str(raw.get("retention_status")) or optional_str(
        snapshot.get("retention_status")
    )

    reference_count = max(
        int_or_zero(raw.get("reference_count")),
        int_or_zero(snapshot.get("reference_count")),
    )

    references: set[str] = set()
    for value in (
        raw.get("referenced_by_json"),
        raw.get("referenced_by"),
        snapshot.get("referenced_by"),
    ):
        references.update(decode_references(value))
    for value in (
        raw.get("referenced_by_memory_id"),
        snapshot.get("referenced_by_memory_id"),
    ):
        reference = optional_str(value)
        if reference:
            references.add(reference)
    if raw.get("snapshot") is not None and not snapshot_is_valid:
        references.add("__malformed_snapshot__")

    return ArtifactRow(
        artifact_id=artifact_id,
        path=path,
        retain=retain,
        expires_at=expires_at,
        reference_count=reference_count,
        referenced_by=sorted(references),
        retention_status=retention_status,
        raw=raw,
    )


def delete_artifact_file(path: str | None, *, dry_run: bool) -> bool:
    if not path:
        return False

    p = Path(path)

    if not p.exists():
        return False

    if p.is_dir():
        raise IsADirectoryError(p)

    if dry_run:
        return True

    p.unlink()
    return True


def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None

    try:
        dt = datetime.fromisoformat(value)
    except Exception:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def json_object(value: Any) -> tuple[dict[str, Any], bool]:
    if value is None:
        return {}, True
    if isinstance(value, dict):
        return value, True
    if not isinstance(value, str):
        return {}, False
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        return {}, False
    return (decoded, True) if isinstance(decoded, dict) else ({}, False)


def decode_references(value: Any) -> set[str]:
    if value is None or value == "":
        return set()

    decoded = value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return {"__malformed_reference_metadata__"}

    if isinstance(decoded, dict):
        decoded = decoded.values()
    elif isinstance(decoded, str):
        decoded = [decoded]
    elif not isinstance(decoded, (list, tuple, set)):
        return {"__malformed_reference_metadata__"}

    return {str(item) for item in decoded if item}


def latest_expiration(*values: Any) -> str | None:
    parsed_values: list[tuple[datetime, str]] = []
    for value in values:
        text = optional_str(value)
        if text is None:
            continue
        parsed = parse_datetime(text)
        if parsed is None:
            # An invalid lease is not proof that the artifact has expired.
            return None
        parsed_values.append((parsed, text))
    if not parsed_values:
        return None
    return max(parsed_values, key=lambda item: item[0])[1]


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, float):
        return value != 0.0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def int_or_zero(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value)
    except Exception:
        return 0


def optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def cleanup_many(
    *,
    vision_db: str | Path | None,
    audio_db: str | Path | None,
    extra_dbs: list[str],
    table: str | None,
    config: CleanupConfig,
) -> list[DbCleanupStats]:
    dbs: list[str | Path] = []

    if vision_db:
        dbs.append(vision_db)
    if audio_db:
        dbs.append(audio_db)
    dbs.extend(extra_dbs)

    results = []
    seen: set[Path] = set()
    for db in dbs:
        resolved = Path(db).expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        results.append(cleanup_sense_db(db, table=table, config=config))

    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--vision-db", default=DEFAULT_SENSE_DB)
    parser.add_argument("--audio-db", default=DEFAULT_SENSE_DB)
    parser.add_argument(
        "--db",
        action="append",
        default=[],
        help="Additional sense store DB path. Can be passed multiple times.",
    )

    parser.add_argument(
        "--table",
        default=None,
        help="Artifact table name. If omitted, auto-detects a compatible artifact table.",
    )

    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--vacuum", action="store_true", default=False)
    parser.add_argument(
        "--keep-missing-file-rows",
        action="store_true",
        default=False,
        help="Do not delete expired DB rows whose artifact file is already missing.",
    )
    parser.add_argument("--json", action="store_true", default=False)

    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    config = CleanupConfig(
        dry_run=args.dry_run,
        vacuum=args.vacuum,
        missing_file_deletes_row=not args.keep_missing_file_rows,
    )

    results = cleanup_many(
        vision_db=args.vision_db,
        audio_db=args.audio_db,
        extra_dbs=args.db,
        table=args.table,
        config=config,
    )

    snapshots = [r.snapshot() for r in results]

    if args.json:
        print(json.dumps({"results": snapshots}, indent=2, sort_keys=True))
        return

    for item in snapshots:
        print(
            "[artifact_cleanup] "
            f"db={item['db_path']} "
            f"table={item['table']} "
            f"scanned={item['scanned']} "
            f"expired={item['expired']} "
            f"files_deleted={item['files_deleted']} "
            f"rows_deleted={item['rows_deleted']} "
            f"retained_skipped={item['retained_skipped']} "
            f"referenced_skipped={item['referenced_skipped']} "
            f"not_expired_skipped={item['not_expired_skipped']} "
            f"errors={item['errors']} "
            f"dry_run={item['dry_run']}"
        )


if __name__ == "__main__":
    main()
