#!/usr/bin/env python3
"""
memory_store.py

SQLite-backed v1 memory store for Zero.

Selected/deferred memories get full storage.
Rejected memories get decision/provenance receipts only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import struct
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from ..config import get, path
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal


MemoryStatus = Literal["selected", "deferred"]
SCHEMA_VERSION = 3
DEFAULT_EMBED_URL = get("services.embedding.url")
DEFAULT_EMBEDDING_MODEL = get("services.embedding.model")


@dataclass(slots=True)
class ImportStats:
    selected: int = 0
    deferred: int = 0
    decisions: int = 0
    rejected_receipts: int = 0
    memory_inserted: int = 0
    memory_updated: int = 0
    memory_unchanged: int = 0
    memory_errors: int = 0
    decision_inserted: int = 0
    decision_updated: int = 0
    decision_unchanged: int = 0
    decision_errors: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "selected": self.selected,
            "deferred": self.deferred,
            "decisions": self.decisions,
            "rejected_receipts": self.rejected_receipts,
            "memory_inserted": self.memory_inserted,
            "memory_updated": self.memory_updated,
            "memory_unchanged": self.memory_unchanged,
            "memory_errors": self.memory_errors,
            "decision_inserted": self.decision_inserted,
            "decision_updated": self.decision_updated,
            "decision_unchanged": self.decision_unchanged,
            "decision_errors": self.decision_errors,
        }


class EmbeddingError(RuntimeError):
    pass


class EmbeddingClient:
    def __init__(self, *, url: str, model: str, timeout_s: float = 15.0):
        self.url = url
        self.model = model
        self.timeout_s = timeout_s

    def embed(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "input": text}).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise EmbeddingError(f"embedding server returned HTTP {exc.code}") from exc
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            raise EmbeddingError(f"embedding server unavailable: {exc}") from exc

        try:
            obj = json.loads(raw.decode("utf-8"))
            data = obj["data"]
            embedding = data[0]["embedding"]
        except Exception as exc:
            raise EmbeddingError("embedding response did not contain data[0].embedding") from exc

        if not isinstance(embedding, list):
            raise EmbeddingError("embedding response data[0].embedding was not a list")

        try:
            return [float(value) for value in embedding]
        except Exception as exc:
            raise EmbeddingError("embedding response contained non-numeric values") from exc


class MemoryStore:
    def __init__(self, db_path: str | Path = path("paths.memory_db")):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._embedding_disabled = False
        self._embedding_warning_printed = False
        self.init_schema()

    def close(self) -> None:
        self.conn.close()

    def init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                status TEXT NOT NULL CHECK(status IN ('selected', 'deferred')),
                memory_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                canonical INTEGER NOT NULL DEFAULT 1,
                salience REAL NOT NULL DEFAULT 0.0,
                source_episode_id TEXT,
                started_at TEXT,
                ended_at TEXT,
                created_at TEXT,
                imported_at TEXT NOT NULL,
                retrieval_text TEXT,
                raw_json TEXT NOT NULL,
                raw_hash TEXT,
                retrieval_hash TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status);
            CREATE INDEX IF NOT EXISTS idx_memories_episode ON memories(source_episode_id);
            CREATE INDEX IF NOT EXISTS idx_memories_started_at ON memories(started_at);
            CREATE INDEX IF NOT EXISTS idx_memories_salience ON memories(salience);
            CREATE INDEX IF NOT EXISTS idx_memories_status_salience_started
                ON memories(status, salience DESC, started_at DESC, imported_at DESC, memory_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
            USING fts5(memory_id UNINDEXED, retrieval_text);

            CREATE TABLE IF NOT EXISTS memory_tags (
                memory_id TEXT NOT NULL,
                tag TEXT NOT NULL,
                PRIMARY KEY(memory_id, tag),
                FOREIGN KEY(memory_id) REFERENCES memories(memory_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_memory_tags_tag ON memory_tags(tag);

            CREATE TABLE IF NOT EXISTS memory_entities (
                memory_id TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                entity_type TEXT,
                display_name TEXT,
                confidence REAL,
                raw_json TEXT NOT NULL,
                PRIMARY KEY(memory_id, entity_id),
                FOREIGN KEY(memory_id) REFERENCES memories(memory_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_memory_entities_entity_id ON memory_entities(entity_id);
            CREATE INDEX IF NOT EXISTS idx_memory_entities_type ON memory_entities(entity_type);

            CREATE TABLE IF NOT EXISTS memory_artifacts (
                memory_id TEXT NOT NULL,
                artifact_id TEXT NOT NULL,
                PRIMARY KEY(memory_id, artifact_id),
                FOREIGN KEY(memory_id) REFERENCES memories(memory_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_memory_artifacts_artifact_id ON memory_artifacts(artifact_id);

            CREATE TABLE IF NOT EXISTS memory_conversations (
                memory_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                PRIMARY KEY(memory_id, conversation_id),
                FOREIGN KEY(memory_id) REFERENCES memories(memory_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_memory_conversations_conversation_id ON memory_conversations(conversation_id);

            CREATE TABLE IF NOT EXISTS memory_events (
                memory_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                PRIMARY KEY(memory_id, event_id),
                FOREIGN KEY(memory_id) REFERENCES memories(memory_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_memory_events_event_id ON memory_events(event_id);

            CREATE TABLE IF NOT EXISTS claim_candidates (
                claim_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                subject TEXT,
                predicate TEXT,
                object TEXT,
                value_json TEXT,
                confidence REAL,
                raw_json TEXT NOT NULL,
                FOREIGN KEY(memory_id) REFERENCES memories(memory_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_claim_candidates_memory_id ON claim_candidates(memory_id);
            CREATE INDEX IF NOT EXISTS idx_claim_candidates_subject ON claim_candidates(subject);

            CREATE TABLE IF NOT EXISTS selection_decisions (
                decision_id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL,
                source_episode_id TEXT,
                decision TEXT NOT NULL,
                score REAL NOT NULL DEFAULT 0.0,
                decided_at TEXT,
                imported_at TEXT NOT NULL,
                reasons_json TEXT,
                summary TEXT,
                raw_json TEXT NOT NULL,
                raw_hash TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_selection_candidate ON selection_decisions(candidate_id);
            CREATE INDEX IF NOT EXISTS idx_selection_decision ON selection_decisions(decision);
            CREATE INDEX IF NOT EXISTS idx_selection_episode ON selection_decisions(source_episode_id);

            CREATE TABLE IF NOT EXISTS rejected_memory_receipts (
                candidate_id TEXT PRIMARY KEY,
                source_episode_id TEXT,
                score REAL NOT NULL DEFAULT 0.0,
                decided_at TEXT,
                imported_at TEXT NOT NULL,
                reasons_json TEXT,
                summary TEXT,
                decision_id TEXT,
                FOREIGN KEY(decision_id) REFERENCES selection_decisions(decision_id)
            );
            CREATE INDEX IF NOT EXISTS idx_rejected_episode ON rejected_memory_receipts(source_episode_id);

            CREATE TABLE IF NOT EXISTS memory_embeddings (
                memory_id TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                dims INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                text_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(memory_id) REFERENCES memories(memory_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_memory_embeddings_model ON memory_embeddings(model);
            CREATE INDEX IF NOT EXISTS idx_memory_embeddings_text_hash ON memory_embeddings(text_hash);

            CREATE TABLE IF NOT EXISTS memory_access (
                memory_id TEXT PRIMARY KEY,
                access_count INTEGER NOT NULL DEFAULT 0,
                last_accessed_at TEXT,
                last_query TEXT,
                last_score REAL,
                FOREIGN KEY(memory_id) REFERENCES memories(memory_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_memory_access_last_accessed_at
                ON memory_access(last_accessed_at);

            CREATE TABLE IF NOT EXISTS memory_pipeline_state (
                stage TEXT PRIMARY KEY,
                state_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memory_pipeline_runs (
                run_id TEXT PRIMARY KEY,
                reason TEXT,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                ok INTEGER,
                summary_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_memory_pipeline_runs_started
                ON memory_pipeline_runs(started_at);

            CREATE TABLE IF NOT EXISTS memory_pipeline_stage_runs (
                run_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                ok INTEGER,
                metrics_json TEXT,
                PRIMARY KEY(run_id, stage),
                FOREIGN KEY(run_id) REFERENCES memory_pipeline_runs(run_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_memory_pipeline_stage_runs_stage
                ON memory_pipeline_stage_runs(stage);
            """
        )
        self._ensure_column("memories", "retrieval_text", "TEXT")
        self._ensure_column("memories", "raw_hash", "TEXT")
        self._ensure_column("memories", "retrieval_hash", "TEXT")
        self._ensure_column("selection_decisions", "raw_hash", "TEXT")
        self.conn.execute(
            """
            INSERT INTO meta(key, value)
            VALUES('schema_version', ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value
            """,
            (str(SCHEMA_VERSION),),
        )
        self.conn.commit()

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        columns = {
            str(row["name"])
            for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def import_selector_outputs(
        self,
        *,
        selected_path: str | Path,
        deferred_path: str | Path,
        decisions_path: str | Path,
        embed_url: str | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        skip_embeddings: bool = False,
    ) -> ImportStats:
        stats = ImportStats()
        embedding_client = self._make_embedding_client(
            embed_url=embed_url,
            embedding_model=embedding_model,
            skip_embeddings=skip_embeddings,
        )
        selected = self.import_memory_file_detailed(
            selected_path,
            status="selected",
            embedding_client=embedding_client,
            embedding_model=embedding_model,
        )
        deferred = self.import_memory_file_detailed(
            deferred_path,
            status="deferred",
            embedding_client=embedding_client,
            embedding_model=embedding_model,
        )
        decisions = self.import_decisions_file_detailed(decisions_path)

        stats.selected = selected["processed"]
        stats.deferred = deferred["processed"]
        stats.decisions = decisions["processed"]
        stats.rejected_receipts = decisions["rejected_receipts"]
        for detail in (selected, deferred):
            stats.memory_inserted += detail["inserted"]
            stats.memory_updated += detail["updated"]
            stats.memory_unchanged += detail["unchanged"]
            stats.memory_errors += detail["errors"]
        stats.decision_inserted = decisions["inserted"]
        stats.decision_updated = decisions["updated"]
        stats.decision_unchanged = decisions["unchanged"]
        stats.decision_errors = decisions["errors"]
        return stats

    def import_memory_file(
        self,
        path: str | Path,
        *,
        status: MemoryStatus,
        embedding_client: EmbeddingClient | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> int:
        return self.import_memory_file_detailed(
            path,
            status=status,
            embedding_client=embedding_client,
            embedding_model=embedding_model,
        )["processed"]

    def import_memory_file_detailed(
        self,
        path: str | Path,
        *,
        status: MemoryStatus,
        embedding_client: EmbeddingClient | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> dict[str, int]:
        stats = {
            "processed": 0,
            "inserted": 0,
            "updated": 0,
            "unchanged": 0,
            "errors": 0,
        }
        with self.conn:
            for obj in read_jsonl(path):
                try:
                    outcome = self.upsert_memory(
                        obj,
                        status=status,
                        embedding_client=embedding_client,
                        embedding_model=embedding_model,
                    )
                    stats["processed"] += 1
                    stats[outcome] += 1
                except Exception as exc:
                    stats["errors"] += 1
                    print(f"[memory_store] skipped memory from {path}: {exc!r}")
        return stats

    def import_decisions_file(self, path: str | Path) -> tuple[int, int]:
        detail = self.import_decisions_file_detailed(path)
        return detail["processed"], detail["rejected_receipts"]

    def import_decisions_file_detailed(self, path: str | Path) -> dict[str, int]:
        stats = {
            "processed": 0,
            "inserted": 0,
            "updated": 0,
            "unchanged": 0,
            "errors": 0,
            "rejected_receipts": 0,
        }
        with self.conn:
            for obj in read_jsonl(path):
                try:
                    outcome = self.upsert_decision(obj)
                    stats["processed"] += 1
                    stats[outcome] += 1
                    if outcome != "unchanged" and obj.get("decision") == "discard":
                        self.upsert_rejected_receipt(obj)
                        stats["rejected_receipts"] += 1
                except Exception as exc:
                    stats["errors"] += 1
                    print(f"[memory_store] skipped decision from {path}: {exc!r}")
        return stats

    def upsert_memory(
        self,
        obj: dict[str, Any],
        *,
        status: MemoryStatus,
        embedding_client: EmbeddingClient | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> str:
        memory_id = str(obj.get("memory_id") or "").strip()
        if not memory_id:
            raise ValueError("memory missing memory_id")

        retrieval_text = build_retrieval_text(obj)
        raw_json = dumps(obj)
        raw_hash = text_hash(raw_json)
        retrieval_hash = text_hash(retrieval_text or "")
        existing = self.conn.execute(
            """
            SELECT status, raw_hash, retrieval_hash
            FROM memories
            WHERE memory_id = ?
            """,
            (memory_id,),
        ).fetchone()

        if (
            existing is not None
            and existing["status"] == status
            and existing["raw_hash"] == raw_hash
            and existing["retrieval_hash"] == retrieval_hash
        ):
            if not self._embedding_needs_update(
                memory_id=memory_id,
                retrieval_text=retrieval_text,
                embedding_client=embedding_client,
                embedding_model=embedding_model,
            ):
                return "unchanged"
            did_update = self._maybe_store_embedding(
                memory_id=memory_id,
                retrieval_text=retrieval_text,
                embedding_client=embedding_client,
                embedding_model=embedding_model,
            )
            return "updated" if did_update else "unchanged"

        outcome = "inserted" if existing is None else "updated"
        self.conn.execute(
            """
            INSERT INTO memories (
                memory_id, status, memory_type, summary, canonical, salience,
                source_episode_id, started_at, ended_at, created_at, imported_at,
                retrieval_text, raw_json, raw_hash, retrieval_hash
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET
                status=excluded.status,
                memory_type=excluded.memory_type,
                summary=excluded.summary,
                canonical=excluded.canonical,
                salience=excluded.salience,
                source_episode_id=excluded.source_episode_id,
                started_at=excluded.started_at,
                ended_at=excluded.ended_at,
                created_at=excluded.created_at,
                imported_at=excluded.imported_at,
                retrieval_text=excluded.retrieval_text,
                raw_json=excluded.raw_json,
                raw_hash=excluded.raw_hash,
                retrieval_hash=excluded.retrieval_hash
            """,
            (
                memory_id,
                status,
                str(obj.get("memory_type") or "unknown"),
                str(obj.get("summary") or ""),
                1 if bool(obj.get("canonical", True)) else 0,
                coerce_float(obj.get("salience"), 0.0),
                optional_str(obj.get("source_episode_id")),
                optional_str(obj.get("started_at")),
                optional_str(obj.get("ended_at")),
                optional_str(obj.get("created_at")),
                utc_now_iso(),
                retrieval_text,
                raw_json,
                raw_hash,
                retrieval_hash,
            ),
        )

        self._delete_memory_children(memory_id)

        for tag in obj.get("tags") or []:
            self.conn.execute(
                "INSERT OR IGNORE INTO memory_tags(memory_id, tag) VALUES (?, ?)",
                (memory_id, str(tag)),
            )

        for entity in obj.get("entities") or []:
            if isinstance(entity, dict):
                self._insert_entity(memory_id, entity)

        for artifact_id in obj.get("artifact_ids") or []:
            self.conn.execute(
                "INSERT OR IGNORE INTO memory_artifacts(memory_id, artifact_id) VALUES (?, ?)",
                (memory_id, str(artifact_id)),
            )

        for conversation_id in obj.get("conversation_ids") or []:
            self.conn.execute(
                "INSERT OR IGNORE INTO memory_conversations(memory_id, conversation_id) VALUES (?, ?)",
                (memory_id, str(conversation_id)),
            )

        for event_id in obj.get("event_ids") or []:
            self.conn.execute(
                "INSERT OR IGNORE INTO memory_events(memory_id, event_id) VALUES (?, ?)",
                (memory_id, str(event_id)),
            )

        for claim in obj.get("claim_candidates") or []:
            if isinstance(claim, dict):
                self._insert_claim_candidate(memory_id, claim)

        self._upsert_memory_fts(memory_id, retrieval_text)
        self._maybe_store_embedding(
            memory_id=memory_id,
            retrieval_text=retrieval_text,
            embedding_client=embedding_client,
            embedding_model=embedding_model,
        )
        return outcome

    def _delete_memory_children(self, memory_id: str) -> None:
        for table in (
            "memory_tags",
            "memory_entities",
            "memory_artifacts",
            "memory_conversations",
            "memory_events",
            "claim_candidates",
        ):
            self.conn.execute(f"DELETE FROM {table} WHERE memory_id = ?", (memory_id,))

    def _insert_entity(self, memory_id: str, entity: dict[str, Any]) -> None:
        entity_id = str(entity.get("entity_id") or "").strip()
        if not entity_id:
            return
        self.conn.execute(
            """
            INSERT OR REPLACE INTO memory_entities (
                memory_id, entity_id, entity_type, display_name, confidence, raw_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                memory_id,
                entity_id,
                optional_str(entity.get("entity_type")),
                optional_str(entity.get("display_name")),
                coerce_float_or_none(entity.get("confidence")),
                dumps(entity),
            ),
        )

    def _insert_claim_candidate(self, memory_id: str, claim: dict[str, Any]) -> None:
        raw_json = dumps(claim)
        claim_id = str(claim.get("claim_id") or f"claim_{memory_id}_{stable_hash(raw_json)}")
        value = claim.get("value")
        self.conn.execute(
            """
            INSERT OR REPLACE INTO claim_candidates (
                claim_id, memory_id, subject, predicate, object, value_json, confidence, raw_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim_id,
                memory_id,
                optional_str(claim.get("subject")),
                optional_str(claim.get("predicate")),
                optional_str(claim.get("object")),
                dumps(value) if value is not None else None,
                coerce_float_or_none(claim.get("confidence")),
                raw_json,
            ),
        )

    def _make_embedding_client(
        self,
        *,
        embed_url: str | None,
        embedding_model: str,
        skip_embeddings: bool,
    ) -> EmbeddingClient | None:
        if skip_embeddings or not embed_url:
            return None
        self._embedding_disabled = False
        self._embedding_warning_printed = False
        return EmbeddingClient(url=embed_url, model=embedding_model)

    def _upsert_memory_fts(self, memory_id: str, retrieval_text: str | None) -> None:
        self.conn.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
        if retrieval_text and retrieval_text.strip():
            self.conn.execute(
                "INSERT INTO memory_fts(memory_id, retrieval_text) VALUES (?, ?)",
                (memory_id, retrieval_text),
            )

    def rebuild_fts(self) -> int:
        self.backfill_retrieval_text()
        with self.conn:
            self.conn.execute("DELETE FROM memory_fts")
            rows = self.conn.execute(
                """
                SELECT memory_id, retrieval_text
                FROM memories
                WHERE status IN ('selected', 'deferred')
                  AND retrieval_text IS NOT NULL
                  AND TRIM(retrieval_text) != ''
                ORDER BY memory_id
                """
            ).fetchall()
            for row in rows:
                self.conn.execute(
                    "INSERT INTO memory_fts(memory_id, retrieval_text) VALUES (?, ?)",
                    (row["memory_id"], row["retrieval_text"]),
                )
        return len(rows)

    def backfill_retrieval_text(self, *, limit: int = 0) -> int:
        sql = """
            SELECT memory_id, raw_json
            FROM memories
            WHERE status IN ('selected', 'deferred')
              AND (retrieval_text IS NULL OR TRIM(retrieval_text) = '')
            ORDER BY imported_at, memory_id
        """
        if limit > 0:
            sql += " LIMIT ?"
            rows = self.conn.execute(sql, (limit,)).fetchall()
        else:
            rows = self.conn.execute(sql).fetchall()

        updated = 0
        with self.conn:
            for row in rows:
                try:
                    obj = json.loads(row["raw_json"])
                except Exception as exc:
                    print(f"[memory_store] could not parse raw_json for {row['memory_id']}: {exc!r}")
                    continue
                if not isinstance(obj, dict):
                    continue

                retrieval_text = build_retrieval_text(obj)
                if not retrieval_text:
                    continue

                self.conn.execute(
                    "UPDATE memories SET retrieval_text = ? WHERE memory_id = ?",
                    (retrieval_text, row["memory_id"]),
                )
                self._upsert_memory_fts(row["memory_id"], retrieval_text)
                updated += 1
        return updated

    def backfill_embeddings(
        self,
        *,
        embed_url: str | None,
        embedding_model: str,
        batch_limit: int = 0,
        skip_embeddings: bool = False,
    ) -> int:
        embedding_client = self._make_embedding_client(
            embed_url=embed_url,
            embedding_model=embedding_model,
            skip_embeddings=skip_embeddings,
        )
        if embedding_client is None:
            return 0

        self.backfill_retrieval_text()
        rows = self.conn.execute(
            """
            SELECT m.memory_id, m.retrieval_text, e.model, e.text_hash
            FROM memories AS m
            LEFT JOIN memory_embeddings AS e ON e.memory_id = m.memory_id
            WHERE m.status IN ('selected', 'deferred')
              AND m.retrieval_text IS NOT NULL
              AND TRIM(m.retrieval_text) != ''
            ORDER BY m.imported_at, m.memory_id
            """
        ).fetchall()

        updated = 0
        for row in rows:
            retrieval_text = str(row["retrieval_text"])
            current_hash = text_hash(retrieval_text)
            if row["model"] == embedding_model and row["text_hash"] == current_hash:
                continue
            if batch_limit > 0 and updated >= batch_limit:
                break
            did_update = self._maybe_store_embedding(
                memory_id=row["memory_id"],
                retrieval_text=retrieval_text,
                embedding_client=embedding_client,
                embedding_model=embedding_model,
            )
            if did_update:
                updated += 1
                self.conn.commit()
            if self._embedding_disabled:
                break
        return updated

    def _embedding_needs_update(
        self,
        *,
        memory_id: str,
        retrieval_text: str | None,
        embedding_client: EmbeddingClient | None,
        embedding_model: str,
    ) -> bool:
        if (
            embedding_client is None
            or self._embedding_disabled
            or not retrieval_text
            or not retrieval_text.strip()
        ):
            return False
        current_hash = text_hash(retrieval_text)
        row = self.conn.execute(
            "SELECT model, text_hash FROM memory_embeddings WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()
        return not (
            row is not None
            and row["model"] == embedding_model
            and row["text_hash"] == current_hash
        )

    def _maybe_store_embedding(
        self,
        *,
        memory_id: str,
        retrieval_text: str | None,
        embedding_client: EmbeddingClient | None,
        embedding_model: str,
    ) -> bool:
        if (
            embedding_client is None
            or self._embedding_disabled
            or not retrieval_text
            or not retrieval_text.strip()
        ):
            return False

        current_hash = text_hash(retrieval_text)
        row = self.conn.execute(
            "SELECT model, text_hash FROM memory_embeddings WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()
        if row and row["model"] == embedding_model and row["text_hash"] == current_hash:
            return False

        try:
            embedding = embedding_client.embed(retrieval_text)
        except EmbeddingError as exc:
            self._warn_embedding_failure(memory_id, exc)
            return False

        self.conn.execute(
            """
            INSERT INTO memory_embeddings (
                memory_id, model, dims, embedding, text_hash, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET
                model=excluded.model,
                dims=excluded.dims,
                embedding=excluded.embedding,
                text_hash=excluded.text_hash,
                created_at=excluded.created_at
            """,
            (
                memory_id,
                embedding_model,
                len(embedding),
                floats_to_blob(embedding),
                current_hash,
                utc_now_iso(),
            ),
        )
        return True

    def _warn_embedding_failure(self, memory_id: str, exc: EmbeddingError) -> None:
        self._embedding_disabled = True
        if not self._embedding_warning_printed:
            print(
                "[memory_store] warning: "
                f"embedding failed for {memory_id}; skipping remaining embeddings this run: {exc}"
            )
            self._embedding_warning_printed = True

    def upsert_decision(self, obj: dict[str, Any]) -> str:
        decision_id = str(obj.get("decision_id") or "").strip()
        if not decision_id:
            decision_id = f"sel_{stable_hash(dumps(obj))}"

        candidate_id = str(obj.get("candidate_id") or "").strip()
        if not candidate_id:
            raise ValueError("decision missing candidate_id")

        raw_json = dumps(obj)
        raw_hash = text_hash(raw_json)
        existing = self.conn.execute(
            "SELECT raw_hash FROM selection_decisions WHERE decision_id = ?",
            (decision_id,),
        ).fetchone()
        if existing is not None and existing["raw_hash"] == raw_hash:
            return "unchanged"
        outcome = "inserted" if existing is None else "updated"

        self.conn.execute(
            """
            INSERT INTO selection_decisions (
                decision_id, candidate_id, source_episode_id, decision, score,
                decided_at, imported_at, reasons_json, summary, raw_json, raw_hash
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(decision_id) DO UPDATE SET
                candidate_id=excluded.candidate_id,
                source_episode_id=excluded.source_episode_id,
                decision=excluded.decision,
                score=excluded.score,
                decided_at=excluded.decided_at,
                imported_at=excluded.imported_at,
                reasons_json=excluded.reasons_json,
                summary=excluded.summary,
                raw_json=excluded.raw_json,
                raw_hash=excluded.raw_hash
            """,
            (
                decision_id,
                candidate_id,
                optional_str(obj.get("source_episode_id")),
                str(obj.get("decision") or "unknown"),
                coerce_float(obj.get("score"), 0.0),
                optional_str(obj.get("decided_at")),
                utc_now_iso(),
                dumps(obj.get("reasons")) if obj.get("reasons") is not None else None,
                optional_str(obj.get("summary")),
                raw_json,
                raw_hash,
            ),
        )
        return outcome

    def upsert_rejected_receipt(self, obj: dict[str, Any]) -> None:
        candidate_id = str(obj.get("candidate_id") or "").strip()
        if not candidate_id:
            return

        self.conn.execute(
            """
            INSERT INTO rejected_memory_receipts (
                candidate_id, source_episode_id, score, decided_at, imported_at,
                reasons_json, summary, decision_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(candidate_id) DO UPDATE SET
                source_episode_id=excluded.source_episode_id,
                score=excluded.score,
                decided_at=excluded.decided_at,
                imported_at=excluded.imported_at,
                reasons_json=excluded.reasons_json,
                summary=excluded.summary,
                decision_id=excluded.decision_id
            """,
            (
                candidate_id,
                optional_str(obj.get("source_episode_id")),
                coerce_float(obj.get("score"), 0.0),
                optional_str(obj.get("decided_at")),
                utc_now_iso(),
                dumps(obj.get("reasons")) if obj.get("reasons") is not None else None,
                optional_str(obj.get("summary")),
                optional_str(obj.get("decision_id")),
            ),
        )

    def promote(self, memory_id: str) -> bool:
        cur = self.conn.execute(
            "UPDATE memories SET status='selected' WHERE memory_id=? AND status='deferred'",
            (memory_id,),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def defer(self, memory_id: str) -> bool:
        cur = self.conn.execute(
            "UPDATE memories SET status='deferred' WHERE memory_id=? AND status='selected'",
            (memory_id,),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def search_memories(
        self,
        query: str | None = None,
        *,
        top_k: int = 5,
        include_deferred: bool = False,
        statuses: list[str] | None = None,
        after: str | None = None,
        before: str | None = None,
        tags: list[str] | None = None,
        entity_ids: list[str] | None = None,
        conversation_ids: list[str] | None = None,
        min_salience: float | None = None,
        source_episode_id: str | None = None,
        embed_url: str | None = DEFAULT_EMBED_URL,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        bm25_limit: int = 100,
        fallback_limit: int = 200,
        record: bool = True,
    ) -> list[dict[str, Any]]:
        top_k = coerce_int(top_k, 5)
        if top_k <= 0:
            return []

        query_text = normalize_text(query) if query is not None else ""
        access_query = query_text or None
        embedding_model = str(embedding_model or DEFAULT_EMBEDDING_MODEL)

        if query_text:
            fts_query = sanitize_fts_query(query_text)
            bm25_candidates = self._bm25_prefilter(
                fts_query,
                include_deferred=include_deferred,
                statuses=statuses,
                after=after,
                before=before,
                tags=tags,
                entity_ids=entity_ids,
                conversation_ids=conversation_ids,
                min_salience=min_salience,
                source_episode_id=source_episode_id,
                limit=bm25_limit,
            )

            if bm25_candidates:
                ranked: list[dict[str, Any]] = []
                if embed_url:
                    try:
                        query_embedding = EmbeddingClient(
                            url=embed_url,
                            model=embedding_model,
                        ).embed(query_text)
                        ranked = self._rank_by_embedding_similarity(
                            query_embedding,
                            bm25_candidates,
                            embedding_model,
                        )
                    except Exception:
                        ranked = []

                if ranked:
                    results = self._load_memory_results(ranked[:top_k])
                    self._record_access_for_results(results, access_query, record)
                    return results

                bm25_records = self._rank_bm25_candidates(bm25_candidates)[:top_k]
                results = self._load_memory_results(bm25_records)
                self._record_access_for_results(results, access_query, record)
                return results

            fallback_candidates = self._fallback_candidates(
                include_deferred=include_deferred,
                statuses=statuses,
                after=after,
                before=before,
                tags=tags,
                entity_ids=entity_ids,
                conversation_ids=conversation_ids,
                min_salience=min_salience,
                source_episode_id=source_episode_id,
                limit=fallback_limit,
            )
            fallback_records = fallback_candidates[:top_k]
            results = self._load_memory_results(fallback_records)
            self._record_access_for_results(results, access_query, record)
            return results

        fallback_candidates = self._fallback_candidates(
            include_deferred=include_deferred,
            statuses=statuses,
            after=after,
            before=before,
            tags=tags,
            entity_ids=entity_ids,
            conversation_ids=conversation_ids,
            min_salience=min_salience,
            source_episode_id=source_episode_id,
            limit=top_k,
        )
        results = self._load_memory_results(fallback_candidates[:top_k])
        self._record_access_for_results(results, access_query, record)
        return results

    def _bm25_prefilter(
        self,
        query: str,
        *,
        include_deferred: bool = False,
        statuses: list[str] | None = None,
        after: str | None = None,
        before: str | None = None,
        tags: list[str] | None = None,
        entity_ids: list[str] | None = None,
        conversation_ids: list[str] | None = None,
        min_salience: float | None = None,
        source_episode_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        fts_query = sanitize_fts_query(query)
        limit = coerce_int(limit, 100)
        if not fts_query or limit <= 0:
            return []

        where_sql, where_params = self._memory_filter_sql(
            include_deferred=include_deferred,
            statuses=statuses,
            after=after,
            before=before,
            tags=tags,
            entity_ids=entity_ids,
            conversation_ids=conversation_ids,
            min_salience=min_salience,
            source_episode_id=source_episode_id,
        )
        sql = f"""
            SELECT memory_fts.memory_id, bm25(memory_fts) AS bm25_score
            FROM memory_fts
            JOIN memories AS m ON m.memory_id = memory_fts.memory_id
            WHERE memory_fts MATCH ?
              AND {where_sql}
            ORDER BY bm25_score ASC, memory_fts.memory_id ASC
            LIMIT ?
        """
        try:
            rows = self.conn.execute(sql, (fts_query, *where_params, limit)).fetchall()
        except sqlite3.OperationalError:
            return []

        return [
            {
                "memory_id": str(row["memory_id"]),
                "bm25_score": coerce_float_or_none(row["bm25_score"]),
            }
            for row in rows
        ]

    def _fallback_candidates(
        self,
        *,
        include_deferred: bool = False,
        statuses: list[str] | None = None,
        after: str | None = None,
        before: str | None = None,
        tags: list[str] | None = None,
        entity_ids: list[str] | None = None,
        conversation_ids: list[str] | None = None,
        min_salience: float | None = None,
        source_episode_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        limit = coerce_int(limit, 200)
        if limit <= 0:
            return []

        where_sql, where_params = self._memory_filter_sql(
            include_deferred=include_deferred,
            statuses=statuses,
            after=after,
            before=before,
            tags=tags,
            entity_ids=entity_ids,
            conversation_ids=conversation_ids,
            min_salience=min_salience,
            source_episode_id=source_episode_id,
        )
        rows = self.conn.execute(
            f"""
            SELECT m.memory_id, COALESCE(m.salience, 0.0) AS score
            FROM memories AS m
            WHERE {where_sql}
            ORDER BY m.salience DESC, m.started_at DESC, m.imported_at DESC, m.memory_id ASC
            LIMIT ?
            """,
            (*where_params, limit),
        ).fetchall()

        return [
            {
                "memory_id": str(row["memory_id"]),
                "score": coerce_float(row["score"], 0.0),
                "score_kind": "sql",
                "bm25_score": None,
            }
            for row in rows
        ]

    def _load_memory_results(self, ranked_records: Iterable[Any]) -> list[dict[str, Any]]:
        records = list(ranked_records)
        if not records:
            return []

        memory_ids: list[str] = []
        metadata_by_id: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        for record in records:
            memory_id, metadata = candidate_metadata(record)
            if not memory_id or memory_id in seen:
                continue
            seen.add(memory_id)
            memory_ids.append(memory_id)
            metadata_by_id[memory_id] = metadata

        if not memory_ids:
            return []

        placeholders = sql_placeholders(len(memory_ids))
        rows = self.conn.execute(
            f"""
            SELECT
                m.memory_id,
                m.status,
                m.memory_type,
                m.summary,
                m.salience,
                m.source_episode_id,
                m.started_at,
                m.ended_at,
                m.created_at,
                m.imported_at,
                m.retrieval_text,
                COALESCE(a.access_count, 0) AS access_count,
                a.last_accessed_at
            FROM memories AS m
            LEFT JOIN memory_access AS a ON a.memory_id = m.memory_id
            WHERE m.memory_id IN ({placeholders})
            """,
            tuple(memory_ids),
        ).fetchall()
        rows_by_id = {str(row["memory_id"]): row for row in rows}

        tags_by_id = self._load_string_children("memory_tags", "tag", memory_ids)
        artifacts_by_id = self._load_string_children(
            "memory_artifacts", "artifact_id", memory_ids
        )
        conversations_by_id = self._load_string_children(
            "memory_conversations", "conversation_id", memory_ids
        )
        events_by_id = self._load_string_children("memory_events", "event_id", memory_ids)
        entities_by_id = self._load_entities(memory_ids)
        claims_by_id = self._load_claims(memory_ids)

        results: list[dict[str, Any]] = []
        for memory_id in memory_ids:
            row = rows_by_id.get(memory_id)
            if row is None:
                continue

            metadata = metadata_by_id.get(memory_id, {})
            results.append(
                {
                    "memory_id": memory_id,
                    "status": row["status"],
                    "memory_type": row["memory_type"],
                    "summary": row["summary"],
                    "salience": coerce_float(row["salience"], 0.0),
                    "source_episode_id": row["source_episode_id"],
                    "started_at": row["started_at"],
                    "ended_at": row["ended_at"],
                    "created_at": row["created_at"],
                    "imported_at": row["imported_at"],
                    "retrieval_text": row["retrieval_text"],
                    "tags": tags_by_id.get(memory_id, []),
                    "entities": entities_by_id.get(memory_id, []),
                    "artifact_ids": artifacts_by_id.get(memory_id, []),
                    "conversation_ids": conversations_by_id.get(memory_id, []),
                    "event_ids": events_by_id.get(memory_id, []),
                    "claims": claims_by_id.get(memory_id, []),
                    "access_count": int(row["access_count"] or 0),
                    "last_accessed_at": row["last_accessed_at"],
                    "score": coerce_float(metadata.get("score"), 0.0),
                    "score_kind": str(metadata.get("score_kind") or "sql"),
                    "bm25_score": coerce_float_or_none(metadata.get("bm25_score")),
                }
            )

        return results

    def _rank_by_embedding_similarity(
        self,
        query_embedding: list[float],
        candidates: Iterable[Any],
        embedding_model: str,
    ) -> list[dict[str, Any]]:
        try:
            query_dims = len(query_embedding)
        except TypeError:
            return []
        if query_dims <= 0:
            return []

        memory_ids: list[str] = []
        bm25_by_id: dict[str, float | None] = {}
        position_by_id: dict[str, int] = {}
        for position, candidate in enumerate(candidates):
            memory_id, metadata = candidate_metadata(candidate)
            if not memory_id or memory_id in position_by_id:
                continue
            memory_ids.append(memory_id)
            position_by_id[memory_id] = position
            bm25_by_id[memory_id] = coerce_float_or_none(metadata.get("bm25_score"))

        if not memory_ids:
            return []

        placeholders = sql_placeholders(len(memory_ids))
        rows = self.conn.execute(
            f"""
            SELECT memory_id, dims, embedding
            FROM memory_embeddings
            WHERE model = ?
              AND memory_id IN ({placeholders})
            """,
            (embedding_model, *memory_ids),
        ).fetchall()

        ranked: list[dict[str, Any]] = []
        for row in rows:
            memory_id = str(row["memory_id"])
            dims = coerce_int(row["dims"], 0)
            if dims != query_dims:
                continue
            try:
                embedding = blob_to_float32_array(row["embedding"])
            except Exception:
                continue
            if len(embedding) != query_dims:
                continue

            score = cosine_similarity(query_embedding, embedding)
            ranked.append(
                {
                    "memory_id": memory_id,
                    "score": score,
                    "score_kind": "embedding",
                    "bm25_score": bm25_by_id.get(memory_id),
                }
            )

        ranked.sort(
            key=lambda record: (
                -coerce_float(record.get("score"), 0.0),
                bm25_sort_value(record.get("bm25_score")),
                position_by_id.get(str(record.get("memory_id")), 0),
            )
        )
        return ranked

    def format_retrieved_memories_for_prompt(
        self,
        results: list[dict[str, Any]],
        *,
        max_chars: int = 1200,
    ) -> str:
        max_chars = coerce_int(max_chars, 1200)
        if not results or max_chars <= 0:
            return ""

        parts = ["Relevant memories:"]
        for result in results:
            summary = normalize_text(result.get("summary"))
            text = summary or first_nonempty_line(result.get("retrieval_text"))
            if not text:
                continue

            started_at = normalize_text(result.get("started_at"))
            date = started_at[:10] if started_at else "unknown date"
            score = coerce_float(result.get("score"), 0.0)
            line = f"* [{date}, score {score:.3f}] {text}"
            candidate = "\n\n".join([*parts, line])
            if len(candidate) > max_chars:
                break
            parts.append(line)

        if len(parts) == 1:
            return ""
        return "\n\n".join(parts)

    def _memory_filter_sql(
        self,
        *,
        include_deferred: bool,
        statuses: list[str] | None,
        after: str | None,
        before: str | None,
        tags: list[str] | None,
        entity_ids: list[str] | None,
        conversation_ids: list[str] | None,
        min_salience: float | None,
        source_episode_id: str | None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        status_values = normalize_status_filter(statuses, include_deferred=include_deferred)
        if not status_values:
            clauses.append("1 = 0")
        else:
            clauses.append(f"m.status IN ({sql_placeholders(len(status_values))})")
            params.extend(status_values)

        after_text = normalize_text(after)
        if after_text:
            clauses.append("m.started_at >= ?")
            params.append(after_text)

        before_text = normalize_text(before)
        if before_text:
            clauses.append("m.started_at <= ?")
            params.append(before_text)

        if min_salience is not None:
            salience = coerce_float_or_none(min_salience)
            if salience is not None:
                clauses.append("m.salience >= ?")
                params.append(salience)

        source_episode = normalize_text(source_episode_id)
        if source_episode:
            clauses.append("m.source_episode_id = ?")
            params.append(source_episode)

        for tag in parse_cli_list(tags):
            clauses.append(
                """
                EXISTS (
                    SELECT 1
                    FROM memory_tags AS mt
                    WHERE mt.memory_id = m.memory_id
                      AND mt.tag = ?
                )
                """
            )
            params.append(tag)

        for entity_id in parse_cli_list(entity_ids):
            clauses.append(
                """
                EXISTS (
                    SELECT 1
                    FROM memory_entities AS me
                    WHERE me.memory_id = m.memory_id
                      AND me.entity_id = ?
                )
                """
            )
            params.append(entity_id)

        for conversation_id in parse_cli_list(conversation_ids):
            clauses.append(
                """
                EXISTS (
                    SELECT 1
                    FROM memory_conversations AS mc
                    WHERE mc.memory_id = m.memory_id
                      AND mc.conversation_id = ?
                )
                """
            )
            params.append(conversation_id)

        return " AND ".join(clauses), params

    def _load_string_children(
        self,
        table: str,
        column: str,
        memory_ids: list[str],
    ) -> dict[str, list[str]]:
        output = {memory_id: [] for memory_id in memory_ids}
        placeholders = sql_placeholders(len(memory_ids))
        rows = self.conn.execute(
            f"""
            SELECT memory_id, {column} AS value
            FROM {table}
            WHERE memory_id IN ({placeholders})
            ORDER BY memory_id, value
            """,
            tuple(memory_ids),
        ).fetchall()
        for row in rows:
            output.setdefault(str(row["memory_id"]), []).append(str(row["value"]))
        return output

    def _load_entities(self, memory_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        output: dict[str, list[dict[str, Any]]] = {memory_id: [] for memory_id in memory_ids}
        placeholders = sql_placeholders(len(memory_ids))
        rows = self.conn.execute(
            f"""
            SELECT memory_id, entity_id, entity_type, display_name, confidence
            FROM memory_entities
            WHERE memory_id IN ({placeholders})
            ORDER BY memory_id, display_name, entity_id
            """,
            tuple(memory_ids),
        ).fetchall()
        for row in rows:
            output.setdefault(str(row["memory_id"]), []).append(
                {
                    "entity_id": row["entity_id"],
                    "entity_type": row["entity_type"],
                    "display_name": row["display_name"],
                    "confidence": coerce_float_or_none(row["confidence"]),
                }
            )
        return output

    def _load_claims(self, memory_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        output: dict[str, list[dict[str, Any]]] = {memory_id: [] for memory_id in memory_ids}
        placeholders = sql_placeholders(len(memory_ids))
        rows = self.conn.execute(
            f"""
            SELECT claim_id, memory_id, subject, predicate, object, value_json, confidence
            FROM claim_candidates
            WHERE memory_id IN ({placeholders})
            ORDER BY memory_id, claim_id
            """,
            tuple(memory_ids),
        ).fetchall()
        for row in rows:
            claim = {
                "claim_id": row["claim_id"],
                "subject": row["subject"],
                "predicate": row["predicate"],
                "object": row["object"],
                "confidence": coerce_float_or_none(row["confidence"]),
            }
            value_json = row["value_json"]
            if value_json is not None:
                try:
                    claim["value"] = json.loads(value_json)
                except Exception:
                    claim["value_json"] = value_json
            output.setdefault(str(row["memory_id"]), []).append(claim)
        return output

    def _rank_bm25_candidates(self, candidates: Iterable[Any]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for index, candidate in enumerate(candidates):
            memory_id, metadata = candidate_metadata(candidate)
            if not memory_id:
                continue
            records.append(
                {
                    "memory_id": memory_id,
                    "score": 1.0 / float(index + 1),
                    "score_kind": "bm25",
                    "bm25_score": coerce_float_or_none(metadata.get("bm25_score")),
                }
            )
        return records

    def _record_access_for_results(
        self,
        results: list[dict[str, Any]],
        query: str | None,
        record: bool,
    ) -> None:
        if not record or not results:
            return
        for result in results:
            self.record_access(
                str(result["memory_id"]),
                query=query,
                score=coerce_float_or_none(result.get("score")),
            )

        memory_ids = [str(result["memory_id"]) for result in results]
        placeholders = sql_placeholders(len(memory_ids))
        access_rows = self.conn.execute(
            f"""
            SELECT memory_id, access_count, last_accessed_at
            FROM memory_access
            WHERE memory_id IN ({placeholders})
            """,
            tuple(memory_ids),
        ).fetchall()
        access_by_id = {str(row["memory_id"]): row for row in access_rows}
        for result in results:
            row = access_by_id.get(str(result["memory_id"]))
            if row is None:
                continue
            result["access_count"] = int(row["access_count"] or 0)
            result["last_accessed_at"] = row["last_accessed_at"]

    def record_access(
        self,
        memory_id: str,
        query: str | None = None,
        score: float | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO memory_access (
                memory_id, access_count, last_accessed_at, last_query, last_score
            )
            VALUES (?, 1, ?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET
                access_count=memory_access.access_count + 1,
                last_accessed_at=excluded.last_accessed_at,
                last_query=excluded.last_query,
                last_score=excluded.last_score
            """,
            (memory_id, utc_now_iso(), query, score),
        )
        self.conn.commit()

    def stats(self) -> dict[str, Any]:
        def scalar(sql: str, params: tuple[Any, ...] = ()) -> Any:
            row = self.conn.execute(sql, params).fetchone()
            return row[0] if row else None

        embeddings_by_model = {
            str(row["model"]): int(row["count"])
            for row in self.conn.execute(
                """
                SELECT model, COUNT(*) AS count
                FROM memory_embeddings
                GROUP BY model
                ORDER BY model
                """
            ).fetchall()
        }

        return {
            "db_path": str(self.db_path),
            "memories": {
                "total": scalar("SELECT COUNT(*) FROM memories") or 0,
                "selected": scalar("SELECT COUNT(*) FROM memories WHERE status='selected'") or 0,
                "deferred": scalar("SELECT COUNT(*) FROM memories WHERE status='deferred'") or 0,
                "missing_retrieval_text": scalar(
                    """
                    SELECT COUNT(*) FROM memories
                    WHERE retrieval_text IS NULL OR TRIM(retrieval_text) = ''
                    """
                ) or 0,
                "missing_embeddings_for_selected_deferred": scalar(
                    """
                    SELECT COUNT(*)
                    FROM memories AS m
                    LEFT JOIN memory_embeddings AS e ON e.memory_id = m.memory_id
                    WHERE m.status IN ('selected', 'deferred')
                      AND e.memory_id IS NULL
                    """
                ) or 0,
            },
            "tags": scalar("SELECT COUNT(*) FROM memory_tags") or 0,
            "entities": scalar("SELECT COUNT(*) FROM memory_entities") or 0,
            "artifacts": scalar("SELECT COUNT(*) FROM memory_artifacts") or 0,
            "conversations": scalar("SELECT COUNT(*) FROM memory_conversations") or 0,
            "events": scalar("SELECT COUNT(*) FROM memory_events") or 0,
            "claim_candidates": scalar("SELECT COUNT(*) FROM claim_candidates") or 0,
            "selection_decisions": scalar("SELECT COUNT(*) FROM selection_decisions") or 0,
            "rejected_receipts": scalar("SELECT COUNT(*) FROM rejected_memory_receipts") or 0,
            "fts": {
                "rows": scalar("SELECT COUNT(*) FROM memory_fts") or 0,
            },
            "embeddings": {
                "total": scalar("SELECT COUNT(*) FROM memory_embeddings") or 0,
                "by_model": embeddings_by_model,
            },
            "access": {
                "rows": scalar("SELECT COUNT(*) FROM memory_access") or 0,
            },
        }

    def get_pipeline_state(self, stage: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT state_json FROM memory_pipeline_state WHERE stage = ?",
            (stage,),
        ).fetchone()
        if row is None:
            return None
        try:
            state = json.loads(row["state_json"])
        except Exception:
            return None
        return state if isinstance(state, dict) else None

    def get_pipeline_states(self) -> dict[str, dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT stage, state_json FROM memory_pipeline_state ORDER BY stage"
        ).fetchall()
        states: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                state = json.loads(row["state_json"])
            except Exception:
                continue
            if isinstance(state, dict):
                states[str(row["stage"])] = state
        return states

    def set_pipeline_state(self, stage: str, state: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO memory_pipeline_state(stage, state_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(stage) DO UPDATE SET
                state_json=excluded.state_json,
                updated_at=excluded.updated_at
            """,
            (stage, dumps(state), utc_now_iso()),
        )
        self.conn.commit()

    def start_pipeline_run(self, *, reason: str, started_at: str) -> str:
        run_id = f"memrun_{uuid.uuid4().hex[:12]}"
        self.conn.execute(
            """
            INSERT INTO memory_pipeline_runs(run_id, reason, started_at)
            VALUES (?, ?, ?)
            """,
            (run_id, reason, started_at),
        )
        self.conn.commit()
        return run_id

    def finish_pipeline_run(
        self,
        *,
        run_id: str,
        ok: bool,
        finished_at: str,
        summary: dict[str, Any],
        stages: dict[str, Any],
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE memory_pipeline_runs
                SET finished_at = ?, ok = ?, summary_json = ?
                WHERE run_id = ?
                """,
                (finished_at, 1 if ok else 0, dumps(summary), run_id),
            )
            for stage, metrics in stages.items():
                if not isinstance(metrics, dict):
                    metrics = {"result": metrics}
                self.conn.execute(
                    """
                    INSERT INTO memory_pipeline_stage_runs(
                        run_id, stage, started_at, finished_at, ok, metrics_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id, stage) DO UPDATE SET
                        started_at=excluded.started_at,
                        finished_at=excluded.finished_at,
                        ok=excluded.ok,
                        metrics_json=excluded.metrics_json
                    """,
                    (
                        run_id,
                        stage,
                        optional_str(metrics.get("started_at")),
                        optional_str(metrics.get("finished_at")),
                        1 if bool(metrics.get("ok", ok)) else 0,
                        dumps(metrics),
                    ),
                )



def read_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        print(f"[memory_store] missing file: {path}")
        return

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except Exception as exc:
                print(f"[memory_store] bad json line {path}:{line_no}: {exc!r}")
                continue
            if isinstance(obj, dict):
                yield obj


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8", errors="replace")).hexdigest()[:16]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def floats_to_blob(values: list[float]) -> bytes:
    floats = [float(value) for value in values]
    if not floats:
        return b""
    return struct.pack(f"<{len(floats)}f", *floats)


def blob_to_float32_array(blob: bytes) -> Any:
    if len(blob) % 4 != 0:
        raise ValueError("float32 embedding blob length must be divisible by 4")
    try:
        import numpy as np

        return np.frombuffer(blob, dtype="<f4")
    except Exception:
        if not blob:
            return []
        return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def sanitize_fts_query(query: Any) -> str:
    text = normalize_text(query)
    if not text:
        return ""

    chars: list[str] = []
    for char in text:
        if char.isalnum() or char == "_":
            chars.append(char)
        else:
            chars.append(" ")

    terms = [term for term in "".join(chars).split() if any(ch.isalnum() for ch in term)]
    return " ".join(terms)


def cosine_similarity(left: Any, right: Any) -> float:
    try:
        import numpy as np

        left_arr = np.asarray(left, dtype=float)
        right_arr = np.asarray(right, dtype=float)
        if left_arr.size == 0 or left_arr.shape != right_arr.shape:
            return 0.0
        left_norm = float(np.linalg.norm(left_arr))
        right_norm = float(np.linalg.norm(right_arr))
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return float(np.dot(left_arr, right_arr) / (left_norm * right_norm))
    except Exception:
        pass

    try:
        left_values = [float(value) for value in left]
        right_values = [float(value) for value in right]
    except Exception:
        return 0.0

    if not left_values or len(left_values) != len(right_values):
        return 0.0

    dot = sum(a * b for a, b in zip(left_values, right_values))
    left_norm = sum(value * value for value in left_values) ** 0.5
    right_norm = sum(value * value for value in right_values) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(dot / (left_norm * right_norm))


def parse_cli_list(values: Any) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        raw_values = [values]
    else:
        try:
            raw_values = list(values)
        except TypeError:
            raw_values = [values]

    output: list[str] = []
    seen: set[str] = set()
    for value in raw_values:
        for part in str(value).split(","):
            text = normalize_text(part)
            if text and text not in seen:
                seen.add(text)
                output.append(text)
    return output


def normalize_status_filter(
    statuses: list[str] | None,
    *,
    include_deferred: bool,
) -> list[str]:
    allowed = {"selected", "deferred"}
    if statuses is None:
        return ["selected", "deferred"] if include_deferred else ["selected"]

    output: list[str] = []
    for status in parse_cli_list(statuses):
        normalized = status.lower()
        if normalized in allowed and normalized not in output:
            output.append(normalized)
    return output


def sql_placeholders(count: int) -> str:
    return ",".join("?" for _ in range(count))


def candidate_metadata(candidate: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(candidate, dict):
        memory_id = normalize_text(candidate.get("memory_id"))
        return memory_id, dict(candidate)

    if isinstance(candidate, (tuple, list)) and candidate:
        memory_id = normalize_text(candidate[0])
        metadata: dict[str, Any] = {"memory_id": memory_id}
        if len(candidate) > 1:
            metadata["bm25_score"] = candidate[1]
        if len(candidate) > 2:
            metadata["score"] = candidate[2]
        return memory_id, metadata

    memory_id = normalize_text(candidate)
    return memory_id, {"memory_id": memory_id}


def bm25_sort_value(value: Any) -> float:
    parsed = coerce_float_or_none(value)
    if parsed is None:
        return float("inf")
    return parsed


def first_nonempty_line(value: Any) -> str:
    if value is None:
        return ""
    for line in str(value).splitlines():
        text = normalize_text(line)
        if text:
            return text
    return ""


def coerce_int(value: Any, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


def build_retrieval_text(obj: dict[str, Any]) -> str | None:
    existing = obj.get("retrieval_text")
    if existing is not None:
        text = normalize_retrieval_text(existing)
        if text:
            return text

    lines: list[str] = []
    append_retrieval_line(lines, normalize_text(obj.get("summary")))

    tags = sorted_unique_strings(obj.get("tags") or [])
    if tags:
        append_retrieval_line(lines, "tags: " + ", ".join(tags))

    entity_lines: list[str] = []
    for entity in obj.get("entities") or []:
        if not isinstance(entity, dict):
            continue
        pieces = [
            normalize_text(entity.get("display_name")),
            normalize_text(entity.get("entity_id")),
            normalize_text(entity.get("entity_type")),
        ]
        pieces = [piece for piece in pieces if piece]
        if pieces:
            entity_lines.append(" | ".join(pieces))
    if entity_lines:
        append_retrieval_line(lines, "entities: " + "; ".join(sorted(set(entity_lines))))

    claim_lines: list[str] = []
    for claim in obj.get("claim_candidates") or []:
        if not isinstance(claim, dict):
            continue
        parts = []
        for key in ("subject", "predicate", "object"):
            value = normalize_text(claim.get(key))
            if value:
                parts.append(f"{key}={value}")
        if "value" in claim and claim.get("value") is not None:
            value = retrieval_value_text(claim.get("value"))
            if value:
                parts.append(f"value={value}")
        elif "value_json" in claim and claim.get("value_json") is not None:
            value = normalize_text(claim.get("value_json"))
            if value:
                parts.append(f"value={value}")
        if parts:
            claim_lines.append(" ".join(parts))
    if claim_lines:
        append_retrieval_line(lines, "claims: " + "; ".join(sorted(set(claim_lines))))

    source_episode_id = normalize_text(obj.get("source_episode_id"))
    if source_episode_id:
        append_retrieval_line(lines, f"source_episode_id: {source_episode_id}")

    conversation_ids = sorted_unique_strings(obj.get("conversation_ids") or [])
    if conversation_ids:
        append_retrieval_line(lines, "conversation_ids: " + ", ".join(conversation_ids))

    return "\n".join(lines) if lines else None


def retrieval_value_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return normalize_text(value)
    return normalize_text(dumps(value))


def normalize_retrieval_text(value: Any) -> str | None:
    if value is None:
        return None
    lines = [normalize_text(line) for line in str(value).splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines) or None


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def append_retrieval_line(lines: list[str], text: str | None) -> None:
    if text and text not in lines:
        lines.append(text)


def sorted_unique_strings(values: Iterable[Any]) -> list[str]:
    return sorted({normalize_text(value) for value in values if normalize_text(value)})


def optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def coerce_float(value: Any, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except Exception:
        return default


def coerce_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=path("paths.memory_db"))
    parser.add_argument("--selected", default=path("paths.selected_memories"))
    parser.add_argument("--deferred", default=path("paths.deferred_memories"))
    parser.add_argument("--decisions", default=path("paths.memory_decisions"))
    parser.add_argument("--import-selector-outputs", action="store_true", default=False)
    parser.add_argument("--stats", action="store_true", default=False)
    parser.add_argument("--promote", default=None)
    parser.add_argument("--defer", dest="defer_memory_id", default=None)
    parser.add_argument("--embed-url", default=DEFAULT_EMBED_URL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--skip-embeddings", action="store_true", default=False)
    parser.add_argument("--backfill-embeddings", action="store_true", default=False)
    parser.add_argument("--embedding-batch-limit", type=int, default=0)
    parser.add_argument("--rebuild-fts", action="store_true", default=False)
    parser.add_argument("--retrieve", default=None)
    parser.add_argument("--top-k", type=int, default=get("memory.retrieval.top_k"))
    parser.add_argument("--include-deferred", action="store_true", default=False)
    parser.add_argument("--after", default=None)
    parser.add_argument("--before", default=None)
    parser.add_argument("--tag", action="append", default=None)
    parser.add_argument("--entity-id", action="append", default=None)
    parser.add_argument("--conversation-id", action="append", default=None)
    parser.add_argument("--min-salience", type=float, default=None)
    parser.add_argument("--source-episode-id", default=None)
    parser.add_argument("--bm25-limit", type=int, default=get("memory.retrieval.bm25_limit"))
    parser.add_argument("--fallback-limit", type=int, default=get("memory.retrieval.fallback_limit"))
    parser.add_argument("--prompt-format", action="store_true", default=False)
    parser.add_argument("--no-record-access", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = MemoryStore(args.db)
    try:
        did_action = False

        if args.import_selector_outputs:
            did_action = True
            stats = store.import_selector_outputs(
                selected_path=args.selected,
                deferred_path=args.deferred,
                decisions_path=args.decisions,
                embed_url=args.embed_url,
                embedding_model=args.embedding_model,
                skip_embeddings=args.skip_embeddings,
            )
            print(f"[memory_store] imported {json.dumps(stats.snapshot(), sort_keys=True)}")

        if args.rebuild_fts:
            did_action = True
            count = store.rebuild_fts()
            print(f"[memory_store] rebuilt FTS rows: {count}")

        if args.backfill_embeddings:
            did_action = True
            if args.skip_embeddings:
                print("[memory_store] embedding backfill skipped (--skip-embeddings)")
            else:
                count = store.backfill_embeddings(
                    embed_url=args.embed_url,
                    embedding_model=args.embedding_model,
                    batch_limit=args.embedding_batch_limit,
                )
                print(f"[memory_store] backfilled embeddings: {count}")

        if args.promote:
            did_action = True
            ok = store.promote(args.promote)
            print(f"[memory_store] promote {args.promote}: {'ok' if ok else 'not_found_or_not_deferred'}")

        if args.defer_memory_id:
            did_action = True
            ok = store.defer(args.defer_memory_id)
            print(f"[memory_store] defer {args.defer_memory_id}: {'ok' if ok else 'not_found_or_not_selected'}")

        if args.retrieve is not None:
            did_action = True
            results = store.search_memories(
                args.retrieve,
                top_k=args.top_k,
                include_deferred=args.include_deferred,
                after=args.after,
                before=args.before,
                tags=args.tag,
                entity_ids=args.entity_id,
                conversation_ids=args.conversation_id,
                min_salience=args.min_salience,
                source_episode_id=args.source_episode_id,
                embed_url=None if args.skip_embeddings else args.embed_url,
                embedding_model=args.embedding_model,
                bm25_limit=args.bm25_limit,
                fallback_limit=args.fallback_limit,
                record=not args.no_record_access,
            )
            if args.prompt_format:
                print(store.format_retrieved_memories_for_prompt(results))
            else:
                print(json.dumps(results, indent=2, sort_keys=True))

        if args.stats or not did_action:
            print(json.dumps(store.stats(), indent=2, sort_keys=True))

    finally:
        store.close()


if __name__ == "__main__":
    main()
