"""Standalone HTTP daemon for Zero memory."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from contextlib import asynccontextmanager
import json
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import uvicorn
import websockets
from fastapi import FastAPI, HTTPException

from . import artifact_cleanup, artifact_retention_sync, episode_builder
from . import episode_consolidator, memory_selector
from .memory_models import (
    AccessRequest,
    BackfillEmbeddingsRequest,
    ImportSelectorOutputsRequest,
    MemoryInsertRequest,
    RunEncodingPassRequest,
    SearchRequest,
)
from .memory_store import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBED_URL,
    EmbeddingClient,
    MemoryStore,
    utc_now_iso,
)
from ..config import get, path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MEMORY_BACKFILL_REQUESTED = "memory.backfill_requested"
MEMORY_REBUILD_FTS_REQUESTED = "memory.rebuild_fts_requested"
MEMORY_PROMOTE_REQUESTED = "memory.promote_requested"
MEMORY_DEFER_REQUESTED = "memory.defer_requested"
MEMORY_INSERT_REQUESTED = "memory.insert_requested"
MEMORY_ENCODING_REQUESTED = "memory.encoding_requested"

MEMORY_BACKFILL_FINISHED = "memory.backfill_finished"
MEMORY_REBUILD_FTS_FINISHED = "memory.rebuild_fts_finished"
MEMORY_PROMOTE_FINISHED = "memory.promote_finished"
MEMORY_DEFER_FINISHED = "memory.defer_finished"
MEMORY_INSERT_FINISHED = "memory.insert_finished"
MEMORY_ENCODING_STARTED = "memory.encoding_started"
MEMORY_ENCODING_FINISHED = "memory.encoding_finished"
MEMORY_ENCODING_FAILED = "memory.encoding_failed"
MEMORY_SERVICE_ERROR = "memory.service_error"

REQUEST_EVENT_TYPES = {
    MEMORY_BACKFILL_REQUESTED,
    MEMORY_REBUILD_FTS_REQUESTED,
    MEMORY_PROMOTE_REQUESTED,
    MEMORY_DEFER_REQUESTED,
    MEMORY_INSERT_REQUESTED,
    MEMORY_ENCODING_REQUESTED,
}


@dataclass(slots=True)
class MemoryServiceConfig:
    host: str = get("services.memory.host")
    port: int = get("services.memory.port")
    db_path: Path = path("paths.memory_db")
    embed_url: str | None = DEFAULT_EMBED_URL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    disable_embeddings: bool = False
    allow_manual_insert: bool = True
    allow_import_endpoint: bool = False
    gateway: str = get("services.gateway.ws_url")
    listen_gateway_events: bool = False
    gateway_source: str = "memory_service"
    enable_encoding_loop: bool = False
    encoding_interval_s: float = get("memory.encoding_interval_s")
    run_encoding_on_startup: bool = False
    events_path: Path = path("paths.events")
    episodes_path: Path = path("paths.episodes")
    memory_candidates_path: Path = path("paths.memory_candidates")
    selected_path: Path = path("paths.selected_memories")
    deferred_path: Path = path("paths.deferred_memories")
    discarded_path: Path = path("paths.discarded_memories")
    decisions_path: Path = path("paths.memory_decisions")
    memory_db: Path | None = None
    vision_sense_db: Path = path("paths.sense_db")
    audio_sense_db: Path = path("paths.sense_db")
    memory_root: Path = path("paths.memory_root")
    deferred_artifact_ttl_s: float = get("memory.deferred_artifact_ttl_s")
    incremental_encoding: bool = True
    force_full_encoding: bool = False
    cleanup_interval_s: float = get("memory.cleanup_interval_s")

    @property
    def effective_memory_db(self) -> Path:
        return self.memory_db or self.db_path

    @property
    def effective_embed_url(self) -> str | None:
        if self.disable_embeddings:
            return None
        return self.embed_url


class MemoryServiceState:
    def __init__(self, config: MemoryServiceConfig):
        self.config = config
        self._store: MemoryStore | None = None
        self.encoding_lock = asyncio.Lock()
        self.encoding_running = False
        self.last_started_at: str | None = None
        self.last_finished_at: str | None = None
        self.last_duration_s: float | None = None
        self.last_ok: bool | None = None
        self.last_error: str | None = None
        self.last_stages: dict[str, Any] | None = None
        self.encoding_loop_task: asyncio.Task[None] | None = None
        self.startup_encoding_task: asyncio.Task[dict[str, Any]] | None = None
        self.gateway_task: asyncio.Task[None] | None = None

    @property
    def store(self) -> MemoryStore:
        if self._store is None:
            self._store = MemoryStore(self.config.db_path)
        return self._store

    def open(self) -> None:
        _ = self.store

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None

    def memory_exists(self, memory_id: str) -> bool:
        row = self.store.conn.execute(
            "SELECT 1 FROM memories WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()
        return row is not None

    def inspect_memory(self, memory_id: str, *, include_raw: bool = False) -> dict[str, Any]:
        validate_memory_id(memory_id)
        row = self.store.conn.execute(
            """
            SELECT
                memory_id, status, memory_type, summary, canonical, salience,
                source_episode_id, started_at, ended_at, created_at, imported_at,
                retrieval_text, raw_json
            FROM memories
            WHERE memory_id = ?
            """,
            (memory_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"memory not found: {memory_id}")

        memory = row_to_dict(row)
        raw_json = memory.pop("raw_json", None)

        access = self.store.conn.execute(
            """
            SELECT access_count, last_accessed_at, last_query, last_score
            FROM memory_access
            WHERE memory_id = ?
            """,
            (memory_id,),
        ).fetchone()
        embedding = self.store.conn.execute(
            """
            SELECT model, dims, text_hash, created_at
            FROM memory_embeddings
            WHERE memory_id = ?
            """,
            (memory_id,),
        ).fetchone()

        output: dict[str, Any] = {
            "ok": True,
            "memory": memory,
            "tags": self._string_children("memory_tags", "tag", memory_id),
            "entities": self._entities(memory_id),
            "artifact_ids": self._string_children(
                "memory_artifacts", "artifact_id", memory_id
            ),
            "conversation_ids": self._string_children(
                "memory_conversations", "conversation_id", memory_id
            ),
            "event_ids": self._string_children("memory_events", "event_id", memory_id),
            "claims": self._claims(memory_id),
            "access": (
                row_to_dict(access)
                if access is not None
                else {
                    "access_count": 0,
                    "last_accessed_at": None,
                    "last_query": None,
                    "last_score": None,
                }
            ),
            "embedding": (
                {**row_to_dict(embedding), "has_embedding": True}
                if embedding is not None
                else {
                    "has_embedding": False,
                    "model": None,
                    "dims": None,
                    "text_hash": None,
                    "created_at": None,
                }
            ),
        }
        if include_raw:
            output["raw"] = parse_json_or_text(raw_json)
        return output

    def _string_children(self, table: str, column: str, memory_id: str) -> list[str]:
        rows = self.store.conn.execute(
            f"""
            SELECT {column} AS value
            FROM {table}
            WHERE memory_id = ?
            ORDER BY value
            """,
            (memory_id,),
        ).fetchall()
        return [str(row["value"]) for row in rows]

    def _entities(self, memory_id: str) -> list[dict[str, Any]]:
        rows = self.store.conn.execute(
            """
            SELECT entity_id, entity_type, display_name, confidence
            FROM memory_entities
            WHERE memory_id = ?
            ORDER BY display_name, entity_id
            """,
            (memory_id,),
        ).fetchall()
        return [row_to_dict(row) for row in rows]

    def _claims(self, memory_id: str) -> list[dict[str, Any]]:
        rows = self.store.conn.execute(
            """
            SELECT claim_id, subject, predicate, object, value_json, confidence
            FROM claim_candidates
            WHERE memory_id = ?
            ORDER BY claim_id
            """,
            (memory_id,),
        ).fetchall()
        claims = []
        for row in rows:
            claim = row_to_dict(row)
            value_json = claim.pop("value_json", None)
            if value_json is not None:
                try:
                    claim["value"] = json.loads(value_json)
                except Exception:
                    claim["value_json"] = value_json
            claims.append(claim)
        return claims

    def insert_manual_memory(self, request: MemoryInsertRequest) -> dict[str, Any]:
        if not self.config.allow_manual_insert:
            raise HTTPException(status_code=403, detail="manual insert endpoint disabled")

        memory_id = request.memory_id.strip() if request.memory_id else ""
        if not memory_id:
            memory_id = generate_manual_memory_id()
        validate_memory_id(memory_id)

        created_by = request.created_by or "external_api"
        confidence = 1.0 if request.confidence is None else request.confidence
        tags = sorted_unique([*request.tags, "manual", "external_insert"])
        now = utc_now_iso()
        obj = {
            "memory_id": memory_id,
            "summary": request.summary,
            "memory_type": request.memory_type or "manual_note",
            "canonical": request.canonical,
            "salience": request.salience,
            "source_episode_id": request.source_episode_id,
            "started_at": request.started_at,
            "ended_at": request.ended_at,
            "created_at": request.created_at or now,
            "tags": tags,
            "entities": [model_to_dict(entity) for entity in request.entities],
            "claim_candidates": request.claim_candidates,
            "conversation_ids": request.conversation_ids,
            "artifact_ids": request.artifact_ids,
            "event_ids": request.event_ids,
            "source": "manual",
            "created_by": created_by,
            "manual": True,
            "confidence": confidence,
            "metadata": {
                "source": "manual",
                "created_by": created_by,
                "manual": True,
                "confidence": confidence,
            },
        }
        embedding_client = None
        if self.config.effective_embed_url:
            embedding_client = EmbeddingClient(
                url=self.config.effective_embed_url,
                model=self.config.embedding_model,
            )

        with self.store.conn:
            self.store.upsert_memory(
                obj,
                status=request.status,
                embedding_client=embedding_client,
                embedding_model=self.config.embedding_model,
            )

        return {
            "ok": True,
            "memory_id": memory_id,
            "memory": self.inspect_memory(memory_id, include_raw=True),
        }

    async def run_encoding_pass(self, request: RunEncodingPassRequest) -> dict[str, Any]:
        if self.encoding_lock.locked():
            return {"ok": False, "error": "encoding_pass_already_running"}

        async with self.encoding_lock:
            started_perf = time.perf_counter()
            started_at = utc_now_iso()
            run_id = None
            if not request.dry_run:
                run_id = self.store.start_pipeline_run(
                    reason=request.reason,
                    started_at=started_at,
                )

            self.encoding_running = True
            self.last_started_at = started_at
            self.last_finished_at = None
            self.last_duration_s = None
            self.last_ok = None
            self.last_error = None
            self.last_stages = {}

            ok = True
            error = None
            stages: dict[str, Any] = {}
            force_full = request.force_full or self.config.force_full_encoding
            try:
                stages["episode_builder"] = await self._run_checkpointed_stage(
                    "episode_builder",
                    lambda: episode_builder.run_once(
                        event_log_path=self.config.events_path,
                        episode_log_path=self.config.episodes_path,
                        config=episode_builder.EpisodeBuilderConfig(),
                        append=False,
                    ),
                    request=request,
                    force_full=force_full,
                    input_paths=[self.config.events_path],
                    output_paths=[self.config.episodes_path],
                    config={"episode_builder": asdict(episode_builder.EpisodeBuilderConfig())},
                    result_key="episodes",
                )
                stages["episode_consolidator"] = await self._run_checkpointed_stage(
                    "episode_consolidator",
                    lambda: episode_consolidator.run_once(
                        episodes_path=self.config.episodes_path,
                        output_path=self.config.memory_candidates_path,
                        events_path=self.config.events_path,
                        config=episode_consolidator.ConsolidatorConfig(),
                        append=False,
                    ),
                    request=request,
                    force_full=force_full,
                    input_paths=[self.config.episodes_path, self.config.events_path],
                    output_paths=[self.config.memory_candidates_path],
                    upstream=[self._stage_identity(stages["episode_builder"])],
                    config={"episode_consolidator": asdict(episode_consolidator.ConsolidatorConfig())},
                    result_key="memory_candidates",
                )
                stages["memory_selector"] = await self._run_checkpointed_stage(
                    "memory_selector",
                    lambda: memory_selector.run_once(
                        candidates_path=self.config.memory_candidates_path,
                        decisions_path=self.config.decisions_path,
                        selected_path=self.config.selected_path,
                        deferred_path=self.config.deferred_path,
                        discarded_path=self.config.discarded_path,
                        config=memory_selector.SelectionConfig(),
                        append=False,
                    ),
                    request=request,
                    force_full=force_full,
                    input_paths=[self.config.memory_candidates_path],
                    output_paths=[
                        self.config.decisions_path,
                        self.config.selected_path,
                        self.config.deferred_path,
                        self.config.discarded_path,
                    ],
                    upstream=[self._stage_identity(stages["episode_consolidator"])],
                    config={"memory_selector": asdict(memory_selector.SelectionConfig())},
                )
                stages["memory_store_import"] = await self._run_checkpointed_stage(
                    "memory_store_import",
                    self._import_selector_outputs_for_encoding(request),
                    request=request,
                    force_full=force_full,
                    input_paths=[
                        self.config.selected_path,
                        self.config.deferred_path,
                        self.config.decisions_path,
                    ],
                    output_paths=[self.config.effective_memory_db],
                    upstream=[self._stage_identity(stages["memory_selector"])],
                    config={
                        "embedding_model": self.config.embedding_model,
                        "skip_embeddings": request.skip_embeddings or self.config.disable_embeddings,
                        "embed_url": self.config.effective_embed_url,
                    },
                )
                stages["artifact_retention_sync"] = await self._run_checkpointed_stage(
                    "artifact_retention_sync",
                    lambda: artifact_retention_sync.sync_artifact_retention(
                        memory_db=self.config.effective_memory_db,
                        vision_db=self.config.vision_sense_db,
                        audio_db=self.config.audio_sense_db,
                        deferred_ttl_s=self.config.deferred_artifact_ttl_s,
                        dry_run=False,
                    ),
                    request=request,
                    force_full=force_full,
                    input_paths=[],
                    output_paths=[self.config.vision_sense_db, self.config.audio_sense_db],
                    upstream=[self._stage_identity(stages["memory_store_import"])],
                    config={
                        "memory_db": str(self.config.effective_memory_db),
                        "vision_sense_db": str(self.config.vision_sense_db),
                        "audio_sense_db": str(self.config.audio_sense_db),
                        "deferred_artifact_ttl_s": self.config.deferred_artifact_ttl_s,
                    },
                )
                if request.skip_artifact_cleanup:
                    stages["artifact_cleanup"] = {
                        "ok": True,
                        "skipped": True,
                        "skip_reason": "request_skip_artifact_cleanup",
                        "reason": "request_skip_artifact_cleanup",
                    }
                else:
                    cleanup_bucket = int(time.time() // max(1.0, self.config.cleanup_interval_s))
                    stages["artifact_cleanup"] = await self._run_checkpointed_stage(
                        "artifact_cleanup",
                        lambda: artifact_cleanup.cleanup_many(
                            vision_db=self.config.vision_sense_db,
                            audio_db=self.config.audio_sense_db,
                            extra_dbs=[],
                            table=None,
                            config=artifact_cleanup.CleanupConfig(),
                        ),
                        request=request,
                        force_full=force_full,
                        input_paths=[],
                        output_paths=[self.config.vision_sense_db, self.config.audio_sense_db],
                        upstream=[self._stage_identity(stages["artifact_retention_sync"])],
                        config={
                            "vision_sense_db": str(self.config.vision_sense_db),
                            "audio_sense_db": str(self.config.audio_sense_db),
                            "cleanup_interval_s": self.config.cleanup_interval_s,
                            "cleanup_bucket": cleanup_bucket,
                        },
                    )
                stages["memory_promotion_forgetting"] = {
                    "ok": True,
                    "skipped": True,
                    "skip_reason": "not_implemented",
                    "reason": "not_implemented",
                }
            except Exception as exc:
                ok = False
                error = repr(exc)

            finished_at = utc_now_iso()
            duration_s = time.perf_counter() - started_perf
            result = {
                "ok": ok,
                "run_id": run_id,
                "dry_run": request.dry_run,
                "started_at": started_at,
                "finished_at": finished_at,
                "duration_s": duration_s,
                "reason": request.reason,
                "stages": stages,
            }
            if error is not None:
                result["error"] = error

            self.encoding_running = False
            self.last_finished_at = finished_at
            self.last_duration_s = duration_s
            self.last_ok = ok
            self.last_error = error
            self.last_stages = stages
            if run_id is not None:
                self.store.finish_pipeline_run(
                    run_id=run_id,
                    ok=ok,
                    finished_at=finished_at,
                    summary={
                        "duration_s": duration_s,
                        "reason": request.reason,
                        "dry_run": request.dry_run,
                        "error": error,
                    },
                    stages=stages,
                )
            return result

    async def _run_checkpointed_stage(
        self,
        name: str,
        func: Callable[[], Any],
        *,
        request: RunEncodingPassRequest,
        force_full: bool,
        input_paths: list[Path],
        output_paths: list[Path],
        config: dict[str, Any],
        upstream: list[str] | None = None,
        result_key: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "stage": name,
            "inputs": [file_signature(path) for path in input_paths],
            "upstream": upstream or [],
            "config": config,
        }
        input_signature = stable_json_hash(payload)
        previous = self.store.get_pipeline_state(name)
        should_skip = (
            self.config.incremental_encoding
            and not force_full
            and previous is not None
            and previous.get("input_signature") == input_signature
            and previous.get("last_ok") is True
        )
        if request.dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "skipped": should_skip,
                "would_run": not should_skip,
                "input_signature": input_signature,
                "skip_reason": "input_signature_unchanged" if should_skip else None,
                "inputs": payload["inputs"],
            }
        if should_skip:
            return {
                "ok": True,
                "skipped": True,
                "skip_reason": "input_signature_unchanged",
                "input_signature": input_signature,
                "output_signature": previous.get("output_signature"),
                "previous_finished_at": previous.get("finished_at"),
                "previous_duration_s": previous.get("duration_s"),
            }

        started_at = utc_now_iso()
        started = time.perf_counter()
        stage_result = await self._run_stage(name, func, result_key=result_key)
        finished_at = utc_now_iso()
        output_signature_payload = {
            "outputs": [file_signature(path) for path in output_paths],
            "result": stage_result,
        }
        output_signature = stable_json_hash(output_signature_payload)
        stage_result.update(
            {
                "started_at": started_at,
                "finished_at": finished_at,
                "duration_s": time.perf_counter() - started,
                "skipped": False,
                "input_signature": input_signature,
                "output_signature": output_signature,
                "inputs": payload["inputs"],
                "outputs": output_signature_payload["outputs"],
            }
        )
        self.store.set_pipeline_state(
            name,
            {
                "input_signature": input_signature,
                "output_signature": output_signature,
                "last_ok": bool(stage_result.get("ok", True)),
                "finished_at": finished_at,
                "duration_s": stage_result.get("duration_s"),
                "result": compact_stage_result(stage_result),
            },
        )
        return stage_result

    def _stage_identity(self, stage_result: dict[str, Any]) -> str:
        return str(
            stage_result.get("output_signature")
            or stage_result.get("input_signature")
            or stable_json_hash(stage_result)
        )

    def _import_selector_outputs_for_encoding(
        self,
        request: RunEncodingPassRequest,
    ) -> Callable[[], Any]:
        def run() -> Any:
            store = MemoryStore(self.config.effective_memory_db)
            try:
                return store.import_selector_outputs(
                    selected_path=self.config.selected_path,
                    deferred_path=self.config.deferred_path,
                    decisions_path=self.config.decisions_path,
                    embed_url=self.config.effective_embed_url,
                    embedding_model=self.config.embedding_model,
                    skip_embeddings=request.skip_embeddings or self.config.disable_embeddings,
                )
            finally:
                store.close()

        return run

    async def _run_stage(
        self,
        name: str,
        func: Callable[[], Any],
        *,
        result_key: str | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        result = await asyncio.to_thread(func)
        snapshot = snapshot_value(result)
        output: dict[str, Any] = {
            "ok": True,
            "duration_s": time.perf_counter() - started,
        }
        if result_key is not None:
            output[result_key] = snapshot
        else:
            output["result"] = snapshot
        return output

    def encoding_status(self) -> dict[str, Any]:
        return {
            "running": self.encoding_running,
            "last_started_at": self.last_started_at,
            "last_finished_at": self.last_finished_at,
            "last_duration_s": self.last_duration_s,
            "last_ok": self.last_ok,
            "last_error": self.last_error,
            "last_stages": self.last_stages or {},
            "stage_states": self.store.get_pipeline_states(),
        }

    async def start_background_tasks(self) -> None:
        if self.config.run_encoding_on_startup:
            self.startup_encoding_task = asyncio.create_task(
                self.run_encoding_pass(RunEncodingPassRequest(reason="startup")),
                name="memory-startup-encoding-pass",
            )
        if self.config.enable_encoding_loop:
            self.encoding_loop_task = asyncio.create_task(
                self._encoding_loop(),
                name="memory-encoding-loop",
            )
        if self.config.listen_gateway_events:
            self.gateway_task = asyncio.create_task(
                MemoryGatewayBridge(self).run(),
                name="memory-gateway-listener",
            )

    async def stop_background_tasks(self) -> None:
        tasks = [
            self.startup_encoding_task,
            self.encoding_loop_task,
            self.gateway_task,
        ]
        for task in tasks:
            if task is not None:
                task.cancel()
        await asyncio.gather(
            *(task for task in tasks if task is not None),
            return_exceptions=True,
        )

    async def _encoding_loop(self) -> None:
        interval = max(1.0, float(self.config.encoding_interval_s))
        while True:
            await asyncio.sleep(interval)
            if self.encoding_lock.locked():
                continue
            try:
                await self.run_encoding_pass(RunEncodingPassRequest(reason="scheduled"))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = repr(exc)
                self.last_ok = False


class MemoryGatewayBridge:
    def __init__(self, state: MemoryServiceState):
        self.state = state
        self.ws = None

    async def run(self) -> None:
        while True:
            try:
                async with websockets.connect(self.state.config.gateway) as ws:
                    self.ws = ws
                    await self._subscribe(ws)
                    async for raw in ws:
                        await self._handle_raw(raw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[memory_service] gateway listener reconnecting after: {exc!r}")
                self.ws = None
                await asyncio.sleep(1.0)

    async def _subscribe(self, ws) -> None:
        await ws.send(json.dumps({
            "op": "subscribe",
            "request_id": uuid.uuid4().hex[:8],
            "topics": ["memory.*"],
            "source": self.state.config.gateway_source,
        }))

    async def _handle_raw(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except Exception:
            return
        event = msg.get("event")
        if not isinstance(event, dict):
            return
        if event.get("source") == self.state.config.gateway_source:
            return
        event_type = str(event.get("type") or "")
        if event_type not in REQUEST_EVENT_TYPES:
            return

        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        try:
            if event_type == MEMORY_BACKFILL_REQUESTED:
                request = BackfillEmbeddingsRequest(**payload)
                result = await asyncio.to_thread(self._backfill_embeddings, request)
                await self.emit(MEMORY_BACKFILL_FINISHED, result)
            elif event_type == MEMORY_REBUILD_FTS_REQUESTED:
                result = await asyncio.to_thread(self._rebuild_fts)
                await self.emit(MEMORY_REBUILD_FTS_FINISHED, result)
            elif event_type == MEMORY_PROMOTE_REQUESTED:
                memory_id = str(payload.get("memory_id") or "")
                validate_memory_id(memory_id)
                promoted = self.state.store.promote(memory_id)
                await self.emit(
                    MEMORY_PROMOTE_FINISHED,
                    {"ok": True, "memory_id": memory_id, "promoted": promoted},
                )
            elif event_type == MEMORY_DEFER_REQUESTED:
                memory_id = str(payload.get("memory_id") or "")
                validate_memory_id(memory_id)
                deferred = self.state.store.defer(memory_id)
                await self.emit(
                    MEMORY_DEFER_FINISHED,
                    {"ok": True, "memory_id": memory_id, "deferred": deferred},
                )
            elif event_type == MEMORY_INSERT_REQUESTED:
                result = self.state.insert_manual_memory(MemoryInsertRequest(**payload))
                await self.emit(MEMORY_INSERT_FINISHED, result)
            elif event_type == MEMORY_ENCODING_REQUESTED:
                request = RunEncodingPassRequest(**payload)
                await self.emit(
                    MEMORY_ENCODING_STARTED,
                    {"ok": True, "reason": request.reason, "started_at": utc_now_iso()},
                )
                result = await self.state.run_encoding_pass(request)
                await self.emit(
                    MEMORY_ENCODING_FINISHED if result.get("ok") else MEMORY_ENCODING_FAILED,
                    result,
                )
        except Exception as exc:
            await self.emit(
                MEMORY_SERVICE_ERROR,
                {"ok": False, "event_type": event_type, "error": repr(exc)},
            )

    def _backfill_embeddings(self, request: BackfillEmbeddingsRequest) -> dict[str, Any]:
        store = MemoryStore(self.state.config.db_path)
        try:
            count = store.backfill_embeddings(
                embed_url=(
                    None
                    if self.state.config.disable_embeddings
                    else request.embed_url or self.state.config.embed_url
                ),
                embedding_model=request.embedding_model or self.state.config.embedding_model,
                batch_limit=request.batch_limit,
                skip_embeddings=self.state.config.disable_embeddings,
            )
            return {"ok": True, "count": count}
        finally:
            store.close()

    def _rebuild_fts(self) -> dict[str, Any]:
        store = MemoryStore(self.state.config.db_path)
        try:
            return {"ok": True, "count": store.rebuild_fts()}
        finally:
            store.close()

    async def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.ws is None:
            return
        try:
            await self.ws.send(json.dumps({
                "op": "emit",
                "request_id": uuid.uuid4().hex[:8],
                "event": {
                    "type": event_type,
                    "source": self.state.config.gateway_source,
                    "priority": 0.5,
                    "payload": payload,
                },
            }))
        except Exception:
            pass


def create_app(config: MemoryServiceConfig) -> FastAPI:
    state = MemoryServiceState(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state.open()
        await state.start_background_tasks()
        try:
            yield
        finally:
            await state.stop_background_tasks()
            state.close()

    app = FastAPI(title="Zero Memory Service", lifespan=lifespan)
    app.state.memory_state = state

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "memory",
            "db_path": str(config.db_path),
            "embedding_model": config.embedding_model,
        }

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return state.store.stats()

    @app.post("/search")
    async def search(request: SearchRequest) -> dict[str, Any]:
        def run_search() -> dict[str, Any]:
            store = MemoryStore(config.db_path)
            try:
                query = request.query or ""
                embed_url = config.effective_embed_url if query.strip() else None
                results = store.search_memories(
                    query,
                    top_k=request.top_k,
                    include_deferred=request.include_deferred,
                    statuses=request.statuses,
                    after=request.after,
                    before=request.before,
                    tags=request.tags,
                    entity_ids=request.entity_ids,
                    conversation_ids=request.conversation_ids,
                    min_salience=request.min_salience,
                    source_episode_id=request.source_episode_id,
                    embed_url=embed_url,
                    embedding_model=config.embedding_model,
                    bm25_limit=request.bm25_limit,
                    fallback_limit=request.fallback_limit,
                    record=request.record_access,
                )
                prompt = ""
                if request.prompt_format:
                    prompt = store.format_retrieved_memories_for_prompt(
                        results,
                        max_chars=request.max_prompt_chars,
                    )
                return {
                    "ok": True,
                    "count": len(results),
                    "results": results,
                    "prompt": prompt,
                }
            finally:
                store.close()

        return await asyncio.to_thread(run_search)

    @app.get("/memories/{memory_id}")
    async def get_memory(memory_id: str, include_raw: bool = False) -> dict[str, Any]:
        return state.inspect_memory(memory_id, include_raw=include_raw)

    @app.post("/memories")
    async def insert_memory(request: MemoryInsertRequest) -> dict[str, Any]:
        return state.insert_manual_memory(request)

    @app.post("/memories/{memory_id}/promote")
    async def promote(memory_id: str) -> dict[str, Any]:
        validate_memory_id(memory_id)
        promoted = state.store.promote(memory_id)
        return {"ok": True, "memory_id": memory_id, "promoted": promoted}

    @app.post("/memories/{memory_id}/defer")
    async def defer(memory_id: str) -> dict[str, Any]:
        validate_memory_id(memory_id)
        deferred = state.store.defer(memory_id)
        return {"ok": True, "memory_id": memory_id, "deferred": deferred}

    @app.post("/memories/{memory_id}/access")
    async def record_access(memory_id: str, request: AccessRequest) -> dict[str, Any]:
        validate_memory_id(memory_id)
        if not state.memory_exists(memory_id):
            raise HTTPException(status_code=404, detail=f"memory not found: {memory_id}")
        state.store.record_access(memory_id, query=request.query, score=request.score)
        return {"ok": True}

    @app.post("/maintenance/backfill_embeddings")
    async def backfill_embeddings(
        request: BackfillEmbeddingsRequest,
    ) -> dict[str, Any]:
        def run_backfill() -> dict[str, Any]:
            store = MemoryStore(config.db_path)
            try:
                count = store.backfill_embeddings(
                    embed_url=None if config.disable_embeddings else request.embed_url or config.embed_url,
                    embedding_model=request.embedding_model or config.embedding_model,
                    batch_limit=request.batch_limit,
                    skip_embeddings=config.disable_embeddings,
                )
                return {"ok": True, "count": count}
            finally:
                store.close()

        return await asyncio.to_thread(run_backfill)

    @app.post("/maintenance/rebuild_fts")
    async def rebuild_fts() -> dict[str, Any]:
        def run_rebuild() -> dict[str, Any]:
            store = MemoryStore(config.db_path)
            try:
                return {"ok": True, "count": store.rebuild_fts()}
            finally:
                store.close()

        return await asyncio.to_thread(run_rebuild)

    @app.post("/maintenance/import_selector_outputs")
    async def import_selector_outputs(
        request: ImportSelectorOutputsRequest,
    ) -> dict[str, Any]:
        if not config.allow_import_endpoint:
            raise HTTPException(status_code=403, detail="import endpoint disabled")
        selected_path = resolve_under_memory_root(request.selected_path, config)
        deferred_path = resolve_under_memory_root(request.deferred_path, config)
        decisions_path = resolve_under_memory_root(request.decisions_path, config)
        def run_import() -> dict[str, Any]:
            store = MemoryStore(config.db_path)
            try:
                stats = store.import_selector_outputs(
                    selected_path=selected_path,
                    deferred_path=deferred_path,
                    decisions_path=decisions_path,
                    embed_url=config.effective_embed_url,
                    embedding_model=config.embedding_model,
                    skip_embeddings=request.skip_embeddings or config.disable_embeddings,
                )
                return {"ok": True, "stats": stats.snapshot()}
            finally:
                store.close()

        return await asyncio.to_thread(run_import)

    @app.post("/maintenance/run_encoding_pass")
    async def run_encoding_pass(request: RunEncodingPassRequest) -> dict[str, Any]:
        return await state.run_encoding_pass(request)

    @app.get("/maintenance/encoding_status")
    async def encoding_status() -> dict[str, Any]:
        return state.encoding_status()

    @app.get("/maintenance/pipeline_status")
    async def pipeline_status() -> dict[str, Any]:
        return state.encoding_status()

    return app


def stable_json_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8", errors="replace")).hexdigest()


def file_signature(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        stat = p.stat()
    except FileNotFoundError:
        return {"path": str(p), "exists": False}
    return {
        "path": str(p),
        "exists": True,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "inode": getattr(stat, "st_ino", None),
    }


def compact_stage_result(result: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key in (
        "ok",
        "skipped",
        "skip_reason",
        "duration_s",
        "started_at",
        "finished_at",
        "input_signature",
        "output_signature",
    ):
        if key in result:
            compact[key] = result[key]
    for key in ("result", "episodes", "memory_candidates"):
        if key in result:
            compact[key] = result[key]
    return compact


def validate_memory_id(memory_id: str) -> None:
    if not memory_id or "/" in memory_id or "\\" in memory_id or memory_id in {".", ".."}:
        raise HTTPException(status_code=400, detail="invalid memory_id")


def generate_manual_memory_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"mem_manual_{timestamp}_{uuid.uuid4().hex[:8]}"


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


def parse_json_or_text(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except Exception:
        return value


def model_to_dict(model: Any) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    if hasattr(model, "dict"):
        return model.dict()
    return dict(model)


def sorted_unique(values: list[Any]) -> list[str]:
    return sorted({str(value) for value in values if value is not None and str(value).strip()})


def snapshot_value(value: Any) -> Any:
    if hasattr(value, "snapshot"):
        return value.snapshot()
    if isinstance(value, list):
        return [snapshot_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): snapshot_value(item) for key, item in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return value


def resolve_project_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve(strict=False)


def resolve_under_memory_root(value: str, config: MemoryServiceConfig) -> Path:
    path = resolve_project_path(value)
    root = config.memory_root.resolve(strict=False)
    if path is None:
        raise HTTPException(status_code=400, detail="path is required")
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail=f"path must be under memory_root: {root}",
        ) from exc
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Zero memory service.")
    parser.add_argument("--host", default=get("services.memory.host"))
    parser.add_argument("--port", type=int, default=get("services.memory.port"))
    parser.add_argument("--db", default=path("paths.memory_db"))
    parser.add_argument("--embed-url", default=DEFAULT_EMBED_URL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--disable-embeddings", action="store_true", default=False)
    parser.add_argument(
        "--allow-manual-insert",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--allow-import-endpoint", action="store_true", default=False)
    parser.add_argument("--gateway", default=get("services.gateway.ws_url"))
    parser.add_argument("--listen-gateway-events", action="store_true", default=False)
    parser.add_argument("--gateway-source", default="memory_service")
    parser.add_argument("--enable-encoding-loop", action="store_true", default=False)
    parser.add_argument("--encoding-interval-s", type=float, default=get("memory.encoding_interval_s"))
    parser.add_argument("--run-encoding-on-startup", action="store_true", default=False)
    parser.add_argument("--events-path", default=path("paths.events"))
    parser.add_argument("--episodes-path", default=path("paths.episodes"))
    parser.add_argument("--memory-candidates-path", default=path("paths.memory_candidates"))
    parser.add_argument("--selected-path", default=path("paths.selected_memories"))
    parser.add_argument("--deferred-path", default=path("paths.deferred_memories"))
    parser.add_argument("--discarded-path", default=path("paths.discarded_memories"))
    parser.add_argument("--decisions-path", default=path("paths.memory_decisions"))
    parser.add_argument("--memory-db", default=None)
    parser.add_argument("--vision-sense-db", default=path("paths.sense_db"))
    parser.add_argument("--audio-sense-db", default=path("paths.sense_db"))
    parser.add_argument("--memory-root", default=path("paths.memory_root"))
    parser.add_argument("--deferred-artifact-ttl-s", type=float, default=get("memory.deferred_artifact_ttl_s"))
    parser.add_argument(
        "--incremental-encoding",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--force-full-encoding", action="store_true", default=False)
    parser.add_argument("--cleanup-interval-s", type=float, default=get("memory.cleanup_interval_s"))
    parser.add_argument("--benchmark-encoding-pass", action="store_true", default=False)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> MemoryServiceConfig:
    return MemoryServiceConfig(
        host=args.host,
        port=args.port,
        db_path=resolve_project_path(args.db),
        embed_url=None if args.disable_embeddings else args.embed_url,
        embedding_model=args.embedding_model,
        disable_embeddings=args.disable_embeddings,
        allow_manual_insert=args.allow_manual_insert,
        allow_import_endpoint=args.allow_import_endpoint,
        gateway=args.gateway,
        listen_gateway_events=args.listen_gateway_events,
        gateway_source=args.gateway_source,
        enable_encoding_loop=args.enable_encoding_loop,
        encoding_interval_s=args.encoding_interval_s,
        run_encoding_on_startup=args.run_encoding_on_startup,
        events_path=resolve_project_path(args.events_path),
        episodes_path=resolve_project_path(args.episodes_path),
        memory_candidates_path=resolve_project_path(args.memory_candidates_path),
        selected_path=resolve_project_path(args.selected_path),
        deferred_path=resolve_project_path(args.deferred_path),
        discarded_path=resolve_project_path(args.discarded_path),
        decisions_path=resolve_project_path(args.decisions_path),
        memory_db=resolve_project_path(args.memory_db),
        vision_sense_db=resolve_project_path(args.vision_sense_db),
        audio_sense_db=resolve_project_path(args.audio_sense_db),
        memory_root=resolve_project_path(args.memory_root),
        deferred_artifact_ttl_s=args.deferred_artifact_ttl_s,
        incremental_encoding=args.incremental_encoding,
        force_full_encoding=args.force_full_encoding,
        cleanup_interval_s=args.cleanup_interval_s,
    )


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    if args.benchmark_encoding_pass:
        state = MemoryServiceState(config)
        try:
            result = asyncio.run(
                state.run_encoding_pass(
                    RunEncodingPassRequest(reason="benchmark", dry_run=True)
                )
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        finally:
            state.close()
        return
    app = create_app(config)
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")


if __name__ == "__main__":
    main()
