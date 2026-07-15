"""Pydantic request models for the Zero memory service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field
from ..config import path


class SearchRequest(BaseModel):
    query: str | None = None
    top_k: int = 5
    include_deferred: bool = False
    statuses: list[str] | None = None
    after: str | None = None
    before: str | None = None
    tags: list[str] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    conversation_ids: list[str] = Field(default_factory=list)
    min_salience: float | None = None
    source_episode_id: str | None = None
    bm25_limit: int = 100
    fallback_limit: int = 200
    record_access: bool = True
    prompt_format: bool = False
    max_prompt_chars: int = 1200


class EntityInput(BaseModel):
    entity_id: str
    entity_type: str | None = None
    display_name: str | None = None
    confidence: float | None = None


class MemoryInsertRequest(BaseModel):
    memory_id: str | None = None
    summary: str
    memory_type: str = "manual_note"
    status: Literal["selected", "deferred"] = "selected"
    salience: float = 0.0
    tags: list[str] = Field(default_factory=list)
    entities: list[EntityInput] = Field(default_factory=list)
    claim_candidates: list[dict[str, Any]] = Field(default_factory=list)
    conversation_ids: list[str] = Field(default_factory=list)
    artifact_ids: list[str] = Field(default_factory=list)
    event_ids: list[str] = Field(default_factory=list)
    source_episode_id: str | None = None
    created_by: str | None = "external_api"
    confidence: float | None = 1.0
    canonical: bool = True
    started_at: str | None = None
    ended_at: str | None = None
    created_at: str | None = None


class AccessRequest(BaseModel):
    query: str | None = None
    score: float | None = None


class BackfillEmbeddingsRequest(BaseModel):
    batch_limit: int = 100
    embedding_model: str | None = None
    embed_url: str | None = None


class ImportSelectorOutputsRequest(BaseModel):
    selected_path: str = str(path("paths.selected_memories"))
    deferred_path: str = str(path("paths.deferred_memories"))
    decisions_path: str = str(path("paths.memory_decisions"))
    skip_embeddings: bool = False


class RunEncodingPassRequest(BaseModel):
    reason: str = "manual"
    skip_artifact_cleanup: bool = False
    skip_embeddings: bool = False
    force_full: bool = False
    dry_run: bool = False
