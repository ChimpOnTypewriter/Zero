#!/usr/bin/env python3
"""
episode_consolidator.py

Deterministic v1 episode consolidation for Zero.

Design rule:
    Episodes say what happened.
    Consolidation says what may be worth keeping.
    World model updates happen later and slower.

Inputs:
    episodes.jsonl
    optional events.jsonl

Outputs:
    memory_candidates.jsonl

V1 deliberately avoids:
    - LLM summaries
    - embeddings
    - belief updates
    - world-model mutation

It produces ground-truth-ish memory candidates:
    - deterministic summary
    - entities
    - tags
    - artifact ids
    - conversation ids
    - evidence links
    - salience
    - possible claim candidates
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
from ..config import get, path


# Event names duplicated intentionally so this file can run as an offline utility.
VISION_FACE_DETECTED = "vision.face_detected"
VISION_FACE_LOST = "vision.face_lost"
VISION_OBJECT_DETECTED = "vision.object_detected"
VISION_OBJECT_LOST = "vision.object_lost"

AUDIO_USER_STARTED_SPEAKING = "audio.user_started_speaking"
AUDIO_USER_STOPPED_SPEAKING = "audio.user_stopped_speaking"
AUDIO_USER_UTTERANCE_FINAL = "audio.user_utterance_final"
AUDIO_BARGE_IN_DETECTED = "audio.barge_in_detected"
AUDIO_UTTERANCE_ACCEPTED = "audio.utterance_accepted"
AUDIO_UTTERANCE_REJECTED = "audio.utterance_rejected"

DIALOGUE_USER_UTTERANCE_FINAL = "dialogue.user_utterance_final"
DIALOGUE_ZERO_THINKING = "dialogue.zero_thinking"
DIALOGUE_ZERO_STARTED_SPEAKING = "dialogue.zero_started_speaking"
DIALOGUE_ZERO_FINISHED_SPEAKING = "dialogue.zero_finished_speaking"
DIALOGUE_ZERO_RESPONSE_STARTED = "dialogue.zero_response_started"
DIALOGUE_ZERO_RESPONSE_FINAL = "dialogue.zero_response_final"
DIALOGUE_ZERO_RESPONSE_CANCELLED = "dialogue.zero_response_cancelled"
DIALOGUE_ZERO_RESPONSE_ERROR = "dialogue.zero_response_error"

TTS_SAY = "tts.say"
TTS_SYNTHESIS_STARTED = "tts.synthesis_started"
TTS_SYNTHESIS_FINISHED = "tts.synthesis_finished"
TTS_SYNTHESIS_ERROR = "tts.synthesis_error"

AUDIO_PLAY_REQUEST = "audio.play_request"
AUDIO_PLAYBACK_STARTED = "audio.playback_started"
AUDIO_PLAYBACK_FINISHED = "audio.playback_finished"
AUDIO_PLAYBACK_CANCELLED = "audio.playback_cancelled"


TEXT_EVENT_TYPES = {
    AUDIO_USER_UTTERANCE_FINAL,
    DIALOGUE_USER_UTTERANCE_FINAL,
    DIALOGUE_ZERO_RESPONSE_FINAL,
    DIALOGUE_ZERO_RESPONSE_ERROR,
    TTS_SAY,
}


@dataclass(slots=True)
class EventRecord:
    event_id: str
    event_type: str
    logged_at: str | None = None
    timestamp: float | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def t(self) -> float | None:
        if self.timestamp is not None:
            return self.timestamp
        return parse_time(self.logged_at)


@dataclass(slots=True)
class EpisodeRecord:
    episode_id: str
    started_at: str
    ended_at: str
    duration_s: float
    boundary_reason: str
    attention: dict[str, Any]
    prelude_event_ids: list[str] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)
    artifact_ids: list[str] = field(default_factory=list)
    conversation_ids: list[str] = field(default_factory=list)
    event_types: dict[str, int] = field(default_factory=dict)
    salience: float = 0.0
    summary: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "EpisodeRecord":
        return cls(
            episode_id=str(obj.get("episode_id") or f"ep_unknown_{uuid.uuid4().hex[:8]}"),
            started_at=str(obj.get("started_at") or ""),
            ended_at=str(obj.get("ended_at") or ""),
            duration_s=float(obj.get("duration_s") or 0.0),
            boundary_reason=str(obj.get("boundary_reason") or "unknown"),
            attention=dict(obj.get("attention") or {}),
            prelude_event_ids=[str(x) for x in obj.get("prelude_event_ids") or []],
            event_ids=[str(x) for x in obj.get("event_ids") or []],
            artifact_ids=[str(x) for x in obj.get("artifact_ids") or []],
            conversation_ids=[str(x) for x in obj.get("conversation_ids") or []],
            event_types=dict(obj.get("event_types") or {}),
            salience=float(obj.get("salience") or 0.0),
            summary=obj.get("summary"),
            metadata=dict(obj.get("metadata") or {}),
            raw=obj,
        )


@dataclass(slots=True)
class EntityRef:
    entity_id: str
    entity_type: str
    display_name: str | None = None
    confidence: float = 0.5
    evidence_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ClaimCandidate:
    subject: str
    predicate: str
    object: str | None = None
    value: Any | None = None
    confidence: float = 0.5
    evidence_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MemoryCandidate:
    memory_id: str
    memory_type: str
    created_at: str
    source_episode_id: str
    started_at: str
    ended_at: str
    summary: str
    canonical: bool = True
    salience: float = 0.0
    tags: list[str] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    claim_candidates: list[dict[str, Any]] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)
    artifact_ids: list[str] = field(default_factory=list)
    conversation_ids: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ConsolidatorConfig:
    min_salience: float = 0.0
    include_low_salience: bool = True
    max_quote_chars: int = 220
    max_text_events: int = 4
    max_entities: int = 12


class EpisodeConsolidator:
    def __init__(
        self,
        *,
        events_by_id: dict[str, EventRecord] | None = None,
        config: ConsolidatorConfig | None = None,
    ):
        self.events_by_id = events_by_id or {}
        self.cfg = config or ConsolidatorConfig()

    def consolidate(self, episode: EpisodeRecord) -> MemoryCandidate | None:
        if not self.cfg.include_low_salience and episode.salience < self.cfg.min_salience:
            return None

        events = self._episode_events(episode)

        artifact_ids = sorted(
            set(episode.artifact_ids)
            | set(extract_artifact_ids(episode.raw))
            | set().union(*(extract_artifact_ids(e.payload) for e in events)) if events else set(episode.artifact_ids)
        )

        conversation_ids = sorted(
            set(episode.conversation_ids)
            | set(extract_conversation_ids(episode.raw))
            | set().union(*(extract_conversation_ids(e.payload) for e in events)) if events else set(episode.conversation_ids)
        )

        entities = self._extract_entities(episode, events)
        tags = self._make_tags(episode, events, entities)
        claim_candidates = self._make_claim_candidates(episode, events, entities)

        summary = self._make_summary(
            episode=episode,
            events=events,
            entities=entities,
            tags=tags,
        )

        memory_id = f"mem_{uuid.uuid4().hex[:12]}"

        return MemoryCandidate(
            memory_id=memory_id,
            memory_type="episode_summary",
            created_at=utc_now_iso(),
            source_episode_id=episode.episode_id,
            started_at=episode.started_at,
            ended_at=episode.ended_at,
            summary=summary,
            canonical=True,
            salience=clamp(episode.salience, 0.0, 1.0),
            tags=tags,
            entities=[e.snapshot() for e in entities[: self.cfg.max_entities]],
            claim_candidates=[c.snapshot() for c in claim_candidates],
            event_ids=episode.event_ids,
            artifact_ids=artifact_ids,
            conversation_ids=conversation_ids,
            evidence={
                "episode_id": episode.episode_id,
                "event_count": len(episode.event_ids),
                "event_types": episode.event_types,
                "boundary_reason": episode.boundary_reason,
                "attention": episode.attention,
                "prelude_event_ids": episode.prelude_event_ids,
            },
            metadata={
                "consolidator": "deterministic_v1",
                "duration_s": episode.duration_s,
            },
        )

    def _episode_events(self, episode: EpisodeRecord) -> list[EventRecord]:
        events = []
        for event_id in episode.event_ids:
            event = self.events_by_id.get(event_id)
            if event is not None:
                events.append(event)
        return events

    def _extract_entities(
        self,
        episode: EpisodeRecord,
        events: list[EventRecord],
    ) -> list[EntityRef]:
        entities: dict[str, EntityRef] = {}

        def add(
            entity_id: str,
            entity_type: str,
            *,
            display_name: str | None = None,
            confidence: float = 0.5,
            evidence_id: str | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> None:
            existing = entities.get(entity_id)
            if existing is None:
                existing = EntityRef(
                    entity_id=entity_id,
                    entity_type=entity_type,
                    display_name=display_name,
                    confidence=confidence,
                    evidence_ids=[],
                    metadata=metadata or {},
                )
                entities[entity_id] = existing
            else:
                existing.confidence = max(existing.confidence, confidence)
                if display_name and not existing.display_name:
                    existing.display_name = display_name
                if metadata:
                    existing.metadata.update(metadata)

            if evidence_id and evidence_id not in existing.evidence_ids:
                existing.evidence_ids.append(evidence_id)

        add("self:zero", "self", display_name="Zero", confidence=1.0, evidence_id=episode.episode_id)

        att = episode.attention or {}
        target_kind = att.get("target_kind")
        target_id = att.get("target_id")
        target_name = att.get("target_name")

        if target_kind == "face" and target_id:
            if target_name:
                eid = person_entity_id(target_name)
                add(
                    eid,
                    "person",
                    display_name=str(target_name),
                    confidence=0.8,
                    evidence_id=episode.episode_id,
                    metadata={"track_id": target_id},
                )
            else:
                add(
                    f"person_track:{target_id}",
                    "person_track",
                    display_name=f"unknown face {target_id}",
                    confidence=0.45,
                    evidence_id=episode.episode_id,
                )

        for event in events:
            payload = event.payload or {}

            # Face/person evidence.
            name = (
                payload.get("recognized_name")
                or payload.get("speaker_recognized_name")
                or payload.get("target_name")
            )
            recognized_id = payload.get("recognized_id") or payload.get("speaker_recognized_id")
            track_id = payload.get("track_id") or payload.get("speaker_track_id")

            if name:
                add(
                    person_entity_id(str(name)),
                    "person",
                    display_name=str(name),
                    confidence=0.85,
                    evidence_id=event.event_id,
                    metadata={"recognized_id": recognized_id, "track_id": track_id},
                )
            elif track_id and event.event_type in {
                VISION_FACE_DETECTED,
                AUDIO_USER_STARTED_SPEAKING,
                AUDIO_USER_UTTERANCE_FINAL,
            }:
                add(
                    f"person_track:{track_id}",
                    "person_track",
                    display_name=f"unknown face {track_id}",
                    confidence=0.45,
                    evidence_id=event.event_id,
                )

            # Objects, when object events arrive later.
            label = payload.get("label") or payload.get("class")
            obj_id = payload.get("object_id") or payload.get("track_id")
            if label and event.event_type in {VISION_OBJECT_DETECTED, VISION_OBJECT_LOST}:
                add(
                    f"object:{slugify(str(label))}:{obj_id or 'unknown'}",
                    "object",
                    display_name=str(label),
                    confidence=0.55,
                    evidence_id=event.event_id,
                    metadata={"track_id": obj_id},
                )

            # Topic-ish entities from explicit text can be added later.
            # For v1, keep this conservative.

        return sorted(
            entities.values(),
            key=lambda e: (e.entity_type != "self", -e.confidence, e.entity_id),
        )

    def _make_tags(
        self,
        episode: EpisodeRecord,
        events: list[EventRecord],
        entities: list[EntityRef],
    ) -> list[str]:
        tags: set[str] = set()

        event_types = Counter(episode.event_types)
        for event in events:
            event_types[event.event_type] += 1

        att = episode.attention or {}
        mode = att.get("mode")
        if mode:
            tags.add(f"attention:{mode}")

        if att.get("target_kind"):
            tags.add(f"target:{att['target_kind']}")

        if any(et.startswith("vision.") for et in event_types):
            tags.add("vision")
        if any(et.startswith("audio.") for et in event_types):
            tags.add("audio")
        if any(et.startswith("dialogue.") for et in event_types):
            tags.add("dialogue")
        if any(et.startswith("tts.") for et in event_types):
            tags.add("tts")

        if event_types.get(VISION_FACE_DETECTED, 0):
            tags.add("face")
        if event_types.get(AUDIO_USER_UTTERANCE_FINAL, 0) or event_types.get(DIALOGUE_USER_UTTERANCE_FINAL, 0):
            tags.add("speech")
        if event_types.get(DIALOGUE_ZERO_RESPONSE_FINAL, 0):
            tags.add("zero_response")
        if event_types.get(AUDIO_BARGE_IN_DETECTED, 0):
            tags.add("barge_in")
        if episode.artifact_ids:
            tags.add("artifacts")

        if any(e.entity_type == "person" for e in entities):
            tags.add("known_person")
        if any(e.entity_type == "person_track" for e in entities):
            tags.add("unknown_person")

        return sorted(tags)

    def _make_claim_candidates(
        self,
        episode: EpisodeRecord,
        events: list[EventRecord],
        entities: list[EntityRef],
    ) -> list[ClaimCandidate]:
        claims: list[ClaimCandidate] = []

        people = [
            e for e in entities
            if e.entity_type in {"person", "person_track"}
        ]

        if people:
            for person in people:
                claims.append(ClaimCandidate(
                    subject=person.entity_id,
                    predicate="interacted_with",
                    object="self:zero",
                    confidence=0.45 + min(0.25, episode.salience * 0.25),
                    evidence_ids=[episode.episode_id],
                    metadata={"source": "episode_presence"},
                ))

        # Explicit teaching / future high-confidence claims can be added here.
        # V1 does not infer durable facts from casual speech.

        return claims

    def _make_summary(
        self,
        *,
        episode: EpisodeRecord,
        events: list[EventRecord],
        entities: list[EntityRef],
        tags: list[str],
    ) -> str:
        pieces: list[str] = []

        duration = human_duration(episode.duration_s)
        att = episode.attention or {}
        mode = att.get("mode") or "unknown"
        target_kind = att.get("target_kind")
        target_name = att.get("target_name")
        target_id = att.get("target_id")

        if target_name:
            pieces.append(f"Zero's attention was {mode} toward {target_name} for {duration}.")
        elif target_kind and target_id:
            pieces.append(f"Zero's attention was {mode} toward a {target_kind} target ({target_id}) for {duration}.")
        else:
            pieces.append(f"Zero spent {duration} in an {mode} attentional state.")

        event_types = Counter(episode.event_types)
        for event in events:
            event_types[event.event_type] += 1

        if event_types:
            pieces.append(event_type_sentence(event_types))

        face_sentence = summarize_faces(events, entities)
        if face_sentence:
            pieces.append(face_sentence)

        speech_sentence = summarize_speech(events, self.cfg.max_text_events, self.cfg.max_quote_chars)
        if speech_sentence:
            pieces.append(speech_sentence)

        dialogue_sentence = summarize_dialogue(events, self.cfg.max_text_events, self.cfg.max_quote_chars)
        if dialogue_sentence:
            pieces.append(dialogue_sentence)

        if episode.artifact_ids:
            pieces.append(f"{len(episode.artifact_ids)} sensory artifact(s) were linked to this episode.")

        if episode.boundary_reason:
            pieces.append(f"The episode ended because of {friendly_boundary(episode.boundary_reason)}.")

        return " ".join(pieces)


def summarize_faces(events: list[EventRecord], entities: list[EntityRef]) -> str | None:
    people = [e for e in entities if e.entity_type == "person"]
    unknown = [e for e in entities if e.entity_type == "person_track"]

    parts: list[str] = []

    if people:
        names = ", ".join(e.display_name or e.entity_id for e in people[:4])
        parts.append(f"Known person present: {names}.")
    elif unknown:
        parts.append("An unknown face/person track was present.")

    gaze_count = 0
    for event in events:
        if event.payload.get("gaze_at_camera"):
            gaze_count += 1
    if gaze_count:
        parts.append("Gaze toward Zero was detected.")

    return " ".join(parts) if parts else None


def summarize_speech(events: list[EventRecord], max_events: int, max_chars: int) -> str | None:
    utterances: list[str] = []

    for event in events:
        if event.event_type not in {AUDIO_USER_UTTERANCE_FINAL, DIALOGUE_USER_UTTERANCE_FINAL}:
            continue
        text = clean_text(event.payload.get("text"))
        if text:
            utterances.append(text)

    if not utterances:
        return None

    selected = utterances[:max_events]
    quoted = "; ".join(short_quote(t, max_chars) for t in selected)

    extra = ""
    if len(utterances) > len(selected):
        extra = f" {len(utterances) - len(selected)} additional utterance(s) were omitted."

    return f"User speech included: {quoted}.{extra}"


def summarize_dialogue(events: list[EventRecord], max_events: int, max_chars: int) -> str | None:
    responses: list[str] = []

    for event in events:
        if event.event_type != DIALOGUE_ZERO_RESPONSE_FINAL:
            continue
        text = clean_text(event.payload.get("text"))
        if text:
            responses.append(text)

    if not responses:
        return None

    selected = responses[:max_events]
    quoted = "; ".join(short_quote(t, max_chars) for t in selected)

    extra = ""
    if len(responses) > len(selected):
        extra = f" {len(responses) - len(selected)} additional response(s) were omitted."

    return f"Zero responded with: {quoted}.{extra}"


def event_type_sentence(event_types: Counter[str]) -> str:
    buckets = []

    face_events = event_types.get(VISION_FACE_DETECTED, 0)
    if face_events:
        buckets.append(f"{face_events} face detection event(s)")

    speech_events = (
        event_types.get(AUDIO_USER_STARTED_SPEAKING, 0)
        + event_types.get(AUDIO_USER_UTTERANCE_FINAL, 0)
        + event_types.get(DIALOGUE_USER_UTTERANCE_FINAL, 0)
    )
    if speech_events:
        buckets.append(f"{speech_events} speech/dialogue input event(s)")

    response_events = (
        event_types.get(DIALOGUE_ZERO_RESPONSE_STARTED, 0)
        + event_types.get(DIALOGUE_ZERO_RESPONSE_FINAL, 0)
    )
    if response_events:
        buckets.append(f"{response_events} Zero response event(s)")

    barge_events = event_types.get(AUDIO_BARGE_IN_DETECTED, 0)
    if barge_events:
        buckets.append(f"{barge_events} barge-in event(s)")

    if not buckets:
        common = event_types.most_common(3)
        buckets = [f"{count} {event_type} event(s)" for event_type, count in common]

    if not buckets:
        return "No detailed events were available."

    return "The episode contained " + ", ".join(buckets) + "."


def read_events_by_id(path: str | Path | None) -> dict[str, EventRecord]:
    if not path:
        return {}

    path = Path(path)
    if not path.exists():
        print(f"[episode_consolidator] event log not found: {path}")
        return {}

    events: dict[str, EventRecord] = {}

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                raw = json.loads(stripped)
            except Exception as exc:
                print(f"[episode_consolidator] bad event json line {line_no}: {exc!r}")
                continue

            event_type = raw.get("event_type") or raw.get("type")
            if not event_type:
                continue

            payload = raw.get("payload") or {}
            if not isinstance(payload, dict):
                payload = {"value": payload}

            event_id = str(raw.get("event_id") or raw.get("id") or f"line_{line_no}")

            events[event_id] = EventRecord(
                event_id=event_id,
                event_type=str(event_type),
                logged_at=raw.get("logged_at"),
                timestamp=coerce_float(raw.get("timestamp") or payload.get("timestamp")),
                payload=payload,
                raw=raw,
            )

    return events


def read_episodes(path: str | Path) -> list[EpisodeRecord]:
    path = Path(path)
    episodes: list[EpisodeRecord] = []

    if not path.exists():
        print(f"[episode_consolidator] episode log not found: {path}")
        return episodes

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                raw = json.loads(stripped)
            except Exception as exc:
                print(f"[episode_consolidator] bad episode json line {line_no}: {exc!r}")
                continue

            try:
                episodes.append(EpisodeRecord.from_dict(raw))
            except Exception as exc:
                print(f"[episode_consolidator] invalid episode line {line_no}: {exc!r}")

    return episodes


def consolidate_episodes(
    episodes: Iterable[EpisodeRecord],
    *,
    events_by_id: dict[str, EventRecord] | None = None,
    config: ConsolidatorConfig | None = None,
) -> list[MemoryCandidate]:
    consolidator = EpisodeConsolidator(events_by_id=events_by_id, config=config)
    memories: list[MemoryCandidate] = []

    for episode in episodes:
        memory = consolidator.consolidate(episode)
        if memory is not None:
            memories.append(memory)

    return memories


def write_memory_candidates(
    memories: Iterable[MemoryCandidate],
    path: str | Path,
    *,
    append: bool = False,
) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    mode = "a" if append else "w"
    count = 0

    with path.open(mode, encoding="utf-8") as f:
        for memory in memories:
            f.write(json.dumps(memory.to_dict(), ensure_ascii=False, separators=(",", ":")))
            f.write("\n")
            count += 1

    return count


def run_once(
    *,
    episodes_path: str | Path,
    output_path: str | Path,
    events_path: str | Path | None = None,
    config: ConsolidatorConfig | None = None,
    append: bool = False,
) -> int:
    events_by_id = read_events_by_id(events_path)
    episodes = read_episodes(episodes_path)
    memories = consolidate_episodes(
        episodes,
        events_by_id=events_by_id,
        config=config,
    )
    return write_memory_candidates(memories, output_path, append=append)


async def run_daemon(
    *,
    episodes_path: str | Path,
    output_path: str | Path,
    events_path: str | Path | None = None,
    config: ConsolidatorConfig | None = None,
    poll_s: float = 10.0,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    while True:
        try:
            events_by_id = read_events_by_id(events_path)
            episodes = read_episodes(episodes_path)
            memories = consolidate_episodes(
                episodes,
                events_by_id=events_by_id,
                config=config,
            )

            tmp = output_path.with_suffix(output_path.suffix + ".tmp")
            write_memory_candidates(memories, tmp, append=False)
            os.replace(tmp, output_path)

            print(f"[episode_consolidator] wrote {len(memories)} memory candidates to {output_path}")

        except Exception as exc:
            print(f"[episode_consolidator] daemon error: {exc!r}")

        time.sleep(poll_s)


def extract_artifact_ids(value: Any) -> set[str]:
    ids: set[str] = set()

    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered == "artifact_id" or lowered.endswith("_artifact_id"):
                if child:
                    ids.add(str(child))
            elif lowered == "artifact_ids" and isinstance(child, list):
                ids.update(str(item) for item in child if item)
            else:
                ids.update(extract_artifact_ids(child))

    elif isinstance(value, list):
        for item in value:
            ids.update(extract_artifact_ids(item))

    return ids


def extract_conversation_ids(value: Any) -> set[str]:
    ids: set[str] = set()

    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered == "conversation_id":
                if child:
                    ids.add(str(child))
            elif lowered == "conversation_ids" and isinstance(child, list):
                ids.update(str(item) for item in child if item)
            else:
                ids.update(extract_conversation_ids(child))

    elif isinstance(value, list):
        for item in value:
            ids.update(extract_conversation_ids(item))

    return ids


def person_entity_id(name: str) -> str:
    return f"person:{slugify(name)}"


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = value.strip("_")
    return value or "unknown"


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().split())


def short_quote(text: str, max_chars: int) -> str:
    text = clean_text(text)
    if len(text) > max_chars:
        text = text[: max(0, max_chars - 1)].rstrip() + "…"
    return f"“{text}”"


def human_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 1.0:
        return "less than a second"
    if seconds < 60.0:
        return f"{seconds:.1f} seconds"
    minutes = seconds / 60.0
    if minutes < 60.0:
        return f"{minutes:.1f} minutes"
    hours = minutes / 60.0
    return f"{hours:.1f} hours"


def friendly_boundary(boundary: str) -> str:
    if boundary == "attention_shift":
        return "an attention shift"
    if boundary == "time_gap":
        return "a time gap"
    return boundary.replace("_", " ")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_time(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except Exception:
        return None


def coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--episodes", default=path("paths.episodes"))
    parser.add_argument("--events", default=path("paths.events"))
    parser.add_argument("--output", default=path("paths.memory_candidates"))

    parser.add_argument("--daemon", action="store_true", default=False)
    parser.add_argument("--poll-s", type=float, default=get("memory.consolidator.poll_s"))

    parser.add_argument("--min-salience", type=float, default=get("memory.consolidator.min_salience"))
    parser.add_argument("--drop-low-salience", action="store_true", default=False)
    parser.add_argument("--max-quote-chars", type=int, default=get("memory.consolidator.max_quote_chars"))
    parser.add_argument("--max-text-events", type=int, default=get("memory.consolidator.max_text_events"))
    parser.add_argument("--max-entities", type=int, default=get("memory.consolidator.max_entities"))

    parser.add_argument("--append", action="store_true", default=False)

    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> ConsolidatorConfig:
    return ConsolidatorConfig(
        min_salience=args.min_salience,
        include_low_salience=not args.drop_low_salience,
        max_quote_chars=args.max_quote_chars,
        max_text_events=args.max_text_events,
        max_entities=args.max_entities,
    )


def main() -> None:
    args = parse_args()
    config = config_from_args(args)

    if args.daemon:
        import asyncio

        asyncio.run(run_daemon(
            episodes_path=args.episodes,
            events_path=args.events,
            output_path=args.output,
            config=config,
            poll_s=args.poll_s,
        ))
    else:
        count = run_once(
            episodes_path=args.episodes,
            events_path=args.events,
            output_path=args.output,
            config=config,
            append=args.append,
        )
        print(f"[episode_consolidator] wrote {count} memory candidates to {args.output}")


if __name__ == "__main__":
    main()
