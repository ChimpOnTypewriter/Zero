"""Lightweight payload schemas for event names defined in :mod:`core.event_types`.

These schemas describe the stable, useful portion of each payload.  Publishers
may add extra fields without making old logs invalid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias

from . import event_types as events


TypeSpec: TypeAlias = type | tuple[type, ...]
NUMBER: TypeSpec = (int, float)
NULLABLE_STRING: TypeSpec = (str, type(None))
NULLABLE_NUMBER: TypeSpec = (int, float, type(None))


@dataclass(frozen=True, slots=True)
class EventSchema:
    """Expected fields for one event payload.

    ``required`` fields must be present. ``optional`` fields are checked only
    when present. Unknown payload fields are accepted for forward compatibility.
    """

    required: dict[str, TypeSpec] = field(default_factory=dict)
    optional: dict[str, TypeSpec] = field(default_factory=dict)


def _schema(
    required: dict[str, TypeSpec] | None = None,
    optional: dict[str, TypeSpec] | None = None,
) -> EventSchema:
    return EventSchema(required=required or {}, optional=optional or {})


_REQUEST_CONTEXT = {
    "request_id": NULLABLE_STRING,
    "conversation_id": NULLABLE_STRING,
}

EVENT_SCHEMAS: dict[str, EventSchema] = {
    # Dialogue
    events.DIALOGUE_USER_UTTERANCE_FINAL: _schema(
        {"text": str},
        {**_REQUEST_CONTEXT, "utterance_id": str, "mode": str, "stream": bool},
    ),
    events.DIALOGUE_CANCEL_REQUESTED: _schema(optional=_REQUEST_CONTEXT),
    events.DIALOGUE_ZERO_RESPONSE_STARTED: _schema(
        {"request_id": NULLABLE_STRING, "conversation_id": str},
        {"frame": (dict, type(None))},
    ),
    events.DIALOGUE_ZERO_TOKEN: _schema(
        {"text": str, "index": int}, _REQUEST_CONTEXT
    ),
    events.DIALOGUE_ZERO_RESPONSE_CHUNK: _schema(
        {"text": str, "index": int}, _REQUEST_CONTEXT
    ),
    events.DIALOGUE_ZERO_RESPONSE_FINAL: _schema(
        {"text": str, "finish_reason": str},
        {**_REQUEST_CONTEXT, "frame": (dict, type(None))},
    ),
    events.DIALOGUE_ZERO_RESPONSE_ERROR: _schema(
        {"error": str}, _REQUEST_CONTEXT
    ),
    events.DIALOGUE_ZERO_RESPONSE_CANCELLED: _schema(optional=_REQUEST_CONTEXT),
    events.DIALOGUE_ZERO_THINKING: _schema(optional=_REQUEST_CONTEXT),
    events.DIALOGUE_ZERO_STARTED_SPEAKING: _schema(
        {"text": str}, {**_REQUEST_CONTEXT, "source": str}
    ),
    events.DIALOGUE_ZERO_FINISHED_SPEAKING: _schema(
        {"text": str}, {**_REQUEST_CONTEXT, "source": str}
    ),

    # Gateway operation names are included so every name in event_types has a
    # schema. They normally live outside the event ledger.
    events.OP_CONVERSATION_TURN: _schema(
        {"text": str},
        {**_REQUEST_CONTEXT, "stream": bool, "stream_granularity": str},
    ),
    events.OP_CONVERSATION_CANCEL: _schema(
        optional={**_REQUEST_CONTEXT, "target_request_id": str}
    ),
    events.OP_CONVERSATION_STARTED: _schema(optional=_REQUEST_CONTEXT),
    events.OP_CONVERSATION_DELTA: _schema(
        {"text": str}, {**_REQUEST_CONTEXT, "index": int}
    ),
    events.OP_CONVERSATION_CHUNK: _schema(
        {"text": str}, {**_REQUEST_CONTEXT, "index": int}
    ),
    events.OP_CONVERSATION_DONE: _schema(
        optional={**_REQUEST_CONTEXT, "text": str, "finish_reason": str}
    ),
    events.OP_CONVERSATION_ERROR: _schema(
        {"error": str}, _REQUEST_CONTEXT
    ),
    events.OP_CONVERSATION_CANCELLED: _schema(optional=_REQUEST_CONTEXT),

    # Vision and perception
    events.VISION_FRAME_CAPTURED: _schema(
        {
            "camera_id": str,
            "frame_id": str,
            "timestamp": NUMBER,
            "width": int,
            "height": int,
        }
    ),
    events.VISION_FACE_DETECTED: _schema(
        {
            "track_id": str,
            "center": list,
            "bbox": list,
            "size": NUMBER,
            "confidence": NUMBER,
        },
        {
            "first_seen": NUMBER,
            "last_seen": NUMBER,
            "hits": int,
            "total_hits": int,
            "missing_frames": int,
            "frame_id": str,
            "camera_id": str,
            "recognized_id": str,
            "recognized_name": str,
            "recognition_confidence": NUMBER,
        },
    ),
    events.VISION_FACE_LOST: _schema(
        {"track_id": str, "last_center": list, "last_bbox": list, "last_seen": NUMBER},
        {"hits": int, "total_hits": int, "frame_id": str, "camera_id": str},
    ),
    events.VISION_OBJECT_DETECTED: _schema(
        {"track_id": str, "label": str, "center": list, "confidence": NUMBER},
        {"bbox": list, "size": NUMBER, "frame_id": str, "camera_id": str},
    ),
    events.VISION_OBJECT_LOST: _schema(
        {"track_id": str},
        {"label": str, "last_center": list, "last_seen": NUMBER},
    ),
    events.VISION_SCENE_DESCRIBED: _schema(
        {"text": str}, {"frame_id": str, "camera_id": str, "timestamp": NUMBER}
    ),
    events.PERCEPTION_UPDATED: _schema(
        {"updated_at": NUMBER, "audio": dict, "faces": dict, "objects": dict},
        {
            "latest_frame_id": NULLABLE_STRING,
            "scene_summary": NULLABLE_STRING,
            "scene_summary_timestamp": NULLABLE_NUMBER,
            "metadata": dict,
        },
    ),
    events.CONTROL_SLEEP: _schema(optional={"reason": str, "timestamp": NUMBER}),
    events.CONTROL_WAKE: _schema(optional={"reason": str, "timestamp": NUMBER}),

    # Audio
    events.AUDIO_USER_STARTED_SPEAKING: _schema(
        {"utterance_id": str, "audio_start": NUMBER, "timestamp": NUMBER}
    ),
    events.AUDIO_USER_STOPPED_SPEAKING: _schema(
        {
            "utterance_id": str,
            "audio_start": NUMBER,
            "audio_end": NUMBER,
            "duration": NUMBER,
            "reason": str,
        }
    ),
    events.AUDIO_USER_UTTERANCE_FINAL: _schema(
        {"utterance_id": str, "text": str},
        {
            "request_id": str,
            "audio_start": NUMBER,
            "audio_end": NUMBER,
            "duration": NUMBER,
            "sample_rate": int,
            "vad_frames": int,
            "speech_frames": int,
            "asr": dict,
        },
    ),
    events.AUDIO_SERVICE_ERROR: _schema(
        {"error": str, "stage": str}, {"utterance_id": str}
    ),
    events.AUDIO_UTTERANCE_ACCEPTED: _schema(
        {"allow_dialogue": bool, "score": NUMBER, "threshold": NUMBER},
        {"reasons": dict, "text": str, "request_id": NULLABLE_STRING},
    ),
    events.AUDIO_UTTERANCE_REJECTED: _schema(
        {"allow_dialogue": bool, "score": NUMBER, "threshold": NUMBER},
        {"reasons": dict, "text": str, "request_id": NULLABLE_STRING},
    ),
    events.AUDIO_PLAY_REQUEST: _schema(
        {"request_id": str, "audio_b64": str, "format": str},
        {"text": str, "sample_rate": int, "metadata": dict, "conversation_id": NULLABLE_STRING},
    ),
    events.AUDIO_PLAYBACK_STARTED: _schema(
        {"request_id": str, "timestamp": NUMBER},
        {"text": str, "sample_rate": int, "duration": NUMBER, "conversation_id": NULLABLE_STRING},
    ),
    events.AUDIO_PLAYBACK_FINISHED: _schema(
        {"request_id": str, "timestamp": NUMBER, "duration": NUMBER},
        {"text": str, "conversation_id": NULLABLE_STRING},
    ),
    events.AUDIO_PLAYBACK_CANCELLED: _schema(
        {"reason": str, "timestamp": NUMBER},
        {"request_id": NULLABLE_STRING, "conversation_id": NULLABLE_STRING},
    ),
    events.AUDIO_BARGE_IN_DETECTED: _schema(
        {
            "timestamp": NUMBER,
            "vad_probability": NUMBER,
            "active_ms": NUMBER,
            "rms": NUMBER,
        },
        {"metadata": dict},
    ),

    # Memory service requests and results
    events.MEMORY_BACKFILL_REQUESTED: _schema(
        optional={"batch_limit": int, "embedding_model": NULLABLE_STRING, "embed_url": NULLABLE_STRING}
    ),
    events.MEMORY_REBUILD_FTS_REQUESTED: _schema(),
    events.MEMORY_PROMOTE_REQUESTED: _schema({"memory_id": str}),
    events.MEMORY_DEFER_REQUESTED: _schema({"memory_id": str}),
    events.MEMORY_INSERT_REQUESTED: _schema(
        {"summary": str},
        {"memory_id": NULLABLE_STRING, "memory_type": str, "tags": list, "entities": list},
    ),
    events.MEMORY_ENCODING_REQUESTED: _schema(
        optional={"reason": str, "skip_artifact_cleanup": bool, "skip_embeddings": bool, "force_full": bool, "dry_run": bool}
    ),
    events.MEMORY_BACKFILL_FINISHED: _schema({"ok": bool}, {"count": int}),
    events.MEMORY_REBUILD_FTS_FINISHED: _schema({"ok": bool}, {"count": int}),
    events.MEMORY_PROMOTE_FINISHED: _schema(
        {"ok": bool, "memory_id": str, "promoted": bool}
    ),
    events.MEMORY_DEFER_FINISHED: _schema(
        {"ok": bool, "memory_id": str, "deferred": bool}
    ),
    events.MEMORY_INSERT_FINISHED: _schema(
        {"ok": bool, "memory_id": str}, {"memory": dict}
    ),
    events.MEMORY_ENCODING_STARTED: _schema(
        {"ok": bool, "reason": str, "started_at": str}
    ),
    events.MEMORY_ENCODING_FINISHED: _schema({"ok": bool}),
    events.MEMORY_ENCODING_FAILED: _schema({"ok": bool}, {"error": str}),
    events.MEMORY_SERVICE_ERROR: _schema(
        {"ok": bool, "event_type": str, "error": str}
    ),

    # TTS
    events.TTS_SAY: _schema(
        {"text": str}, {"request_id": NULLABLE_STRING, "conversation_id": NULLABLE_STRING, "voice": str}
    ),
    events.TTS_SYNTHESIS_STARTED: _schema(
        {"request_id": str, "text": str, "timestamp": NUMBER},
        {"voice": NULLABLE_STRING, "conversation_id": NULLABLE_STRING},
    ),
    events.TTS_SYNTHESIS_FINISHED: _schema(
        {"request_id": str, "timestamp": NUMBER, "duration": NUMBER, "bytes": int},
        {"text": str, "conversation_id": NULLABLE_STRING},
    ),
    events.TTS_SYNTHESIS_ERROR: _schema(
        {"error": str, "stage": str},
        {"request_id": NULLABLE_STRING, "conversation_id": NULLABLE_STRING, "text": str},
    ),
}


def event_type_names() -> frozenset[str]:
    """Return all string constants exported by ``core.event_types``."""

    return frozenset(
        value
        for name, value in vars(events).items()
        if name.isupper() and isinstance(value, str)
    )


# Fail close during development if a new centralized event name lacks a schema.
assert EVENT_SCHEMAS.keys() == event_type_names(), "core.event_types and EVENT_SCHEMAS differ"

