"""
perception.py

Perception reducer for Zero.

Responsibilities:
- Listen for vision.* and audio.* events
- Update PerceptionState
- Expire stale face/object observations
- Optionally publish vision.perception_updated for debugging/observers

This module should NOT:
- choose attention targets
- move eyes
- call VLM/object detector/face detector
- write long-term memory

Detectors emit events.
Perception remembers current world.
Attention/policy decide what matters.
"""

from __future__ import annotations

import asyncio
from time import time
from typing import Any

from ..core.event_bus import Event, EventBus
from ..core.event_types import (
    AUDIO_USER_STARTED_SPEAKING,
    AUDIO_USER_STOPPED_SPEAKING,
    AUDIO_USER_UTTERANCE_FINAL,
    VISION_FACE_DETECTED,
    VISION_FACE_LOST,
    VISION_FRAME_CAPTURED,
    VISION_OBJECT_DETECTED,
    VISION_OBJECT_LOST,
    # PERCEPTION_UPDATED,  # Publication intentionally disabled.
    VISION_SCENE_DESCRIBED,
)
from ..perception.perception_state import FaceObservation, ObjectObservation, PerceptionState


DEFAULT_FACE_TIMEOUT_S = 5.0
DEFAULT_OBJECT_TIMEOUT_S = 5.0


def _as_xy(value: Any, default: tuple[float, float] = (0.5, 0.5)) -> tuple[float, float]:
    """Convert list/tuple-ish [x, y] into a normalized coordinate tuple."""
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return default

    try:
        x = float(value[0])
        y = float(value[1])
    except (TypeError, ValueError):
        return default

    return (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))


def _as_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any, default: float) -> float:
    parsed = _as_float_or_none(value)
    return default if parsed is None else parsed


def update_face_from_event(state: PerceptionState, event: Event) -> None:
    payload = event.payload or {}

    track_id = str(payload.get("track_id") or payload.get("id") or "face")
    center = _as_xy(payload.get("center"))
    now = event.timestamp or time()

    existing = state.faces.get(track_id)

    if existing is None:
        existing = FaceObservation(
            track_id=track_id,
            center=center,
            size=_as_float_or_none(payload.get("size")),
            confidence=_as_float(payload.get("confidence"), 1.0),
            first_seen=now,
            last_seen=now,
            recognized_name=payload.get("recognized_name"),
            recognized_id=payload.get("recognized_id"),
            recognition_confidence=_as_float_or_none(payload.get("recognition_confidence")),
            gaze_vector=payload.get("gaze_vector"),
            gaze_yaw=_as_float_or_none(payload.get("gaze_yaw")),
            gaze_pitch=_as_float_or_none(payload.get("gaze_pitch")),
            gaze_at_camera=payload.get("gaze_at_camera"),
            gaze_confidence=_as_float_or_none(payload.get("gaze_confidence")),
            gaze_raw=payload.get("gaze_raw"),
            speaking=bool(payload.get("speaking", False)),
            speaking_confidence=_as_float_or_none(payload.get("speaking_confidence")),
            metadata={
                k: v
                for k, v in payload.items()
                if k not in {
                    "track_id",
                    "id",
                    "center",
                    "size",
                    "confidence",
                    "recognized_name",
                    "recognized_id",
                    "recognition_confidence",
                    "speaking",
                    "speaking_confidence",
                }
            },
        )
        state.faces[track_id] = existing
    else:
        existing.center = center
        existing.size = _as_float_or_none(payload.get("size")) if "size" in payload else existing.size
        existing.confidence = _as_float(payload.get("confidence"), existing.confidence)
        existing.last_seen = now

        if "recognized_name" in payload:
            existing.recognized_name = payload.get("recognized_name")
        if "recognized_id" in payload:
            existing.recognized_id = payload.get("recognized_id")
        if "recognition_confidence" in payload:
            existing.recognition_confidence = _as_float_or_none(payload.get("recognition_confidence"))
        if payload.get("recognition_status") == "unknown":
            existing.recognized_name = None
            existing.recognized_id = None
            existing.recognition_confidence = None
        if "gaze_vector" in payload:
            existing.gaze_vector = payload.get("gaze_vector")
        if "gaze_yaw" in payload:
            existing.gaze_yaw = _as_float_or_none(payload.get("gaze_yaw"))
        if "gaze_pitch" in payload:
            existing.gaze_pitch = _as_float_or_none(payload.get("gaze_pitch"))
        if "gaze_at_camera" in payload:
            existing.gaze_at_camera = payload.get("gaze_at_camera")
        if "gaze_confidence" in payload:
            existing.gaze_confidence = _as_float_or_none(payload.get("gaze_confidence"))
        if "gaze_raw" in payload:
            existing.gaze_raw = payload.get("gaze_raw")
        if "speaking" in payload:
            existing.speaking = bool(payload.get("speaking"))
        if "speaking_confidence" in payload:
            existing.speaking_confidence = _as_float_or_none(payload.get("speaking_confidence"))

        for k, v in payload.items():
            if k not in {
                "track_id",
                "id",
                "center",
                "size",
                "confidence",
                "recognized_name",
                "recognized_id",
                "recognition_confidence",
                "speaking",
                "speaking_confidence",
            }:
                existing.metadata[k] = v

    if "frame_id" in payload:
        state.latest_frame_id = payload.get("frame_id")

    state.touch()


def update_object_from_event(state: PerceptionState, event: Event) -> None:
    payload = event.payload or {}

    label = str(payload.get("label") or payload.get("class") or "object")
    track_id = str(payload.get("track_id") or payload.get("id") or f"{label}:unknown")
    center = _as_xy(payload.get("center"))
    now = event.timestamp or time()

    existing = state.objects.get(track_id)

    if existing is None:
        existing = ObjectObservation(
            track_id=track_id,
            label=label,
            center=center,
            size=_as_float_or_none(payload.get("size")),
            confidence=_as_float(payload.get("confidence"), 1.0),
            first_seen=now,
            last_seen=now,
            motion=_as_float_or_none(payload.get("motion")),
            metadata={
                k: v
                for k, v in payload.items()
                if k not in {
                    "track_id",
                    "id",
                    "label",
                    "class",
                    "center",
                    "size",
                    "confidence",
                    "motion",
                }
            },
        )
        state.objects[track_id] = existing
    else:
        existing.label = label
        existing.center = center
        existing.size = _as_float_or_none(payload.get("size")) if "size" in payload else existing.size
        existing.confidence = _as_float(payload.get("confidence"), existing.confidence)
        existing.motion = _as_float_or_none(payload.get("motion")) if "motion" in payload else existing.motion
        existing.last_seen = now

        for k, v in payload.items():
            if k not in {
                "track_id",
                "id",
                "label",
                "class",
                "center",
                "size",
                "confidence",
                "motion",
            }:
                existing.metadata[k] = v

    if "frame_id" in payload:
        state.latest_frame_id = payload.get("frame_id")

    state.touch()


def clear_speaking_faces(state: PerceptionState) -> None:
    for face in state.faces.values():
        face.speaking = False
        face.speaking_confidence = None


def infer_probable_speaker(state: PerceptionState) -> tuple[FaceObservation | None, float]:
    """
    v1 soft speaker inference.

    No localization, no mouth classifier, no speaker embeddings yet.

    Priority:
    1. If exactly one face is visible, assume that face is the speaker.
    2. Otherwise prefer recognized, recent, confident faces.
    3. Otherwise unknown.
    """
    faces = list(state.faces.values())
    if not faces:
        return None, 0.0

    if len(faces) == 1:
        return faces[0], 0.75

    now = time()

    def score(face: FaceObservation) -> float:
        recency = max(0.0, 1.0 - ((now - face.last_seen) / DEFAULT_FACE_TIMEOUT_S))
        recognized = 0.35 if face.recognized_id or face.recognized_name else 0.0
        confidence = max(0.0, min(1.0, face.confidence)) * 0.25
        size = max(0.0, min(1.0, face.size or 0.0)) * 2.0
        return recency * 0.35 + recognized + confidence + size

    best = max(faces, key=score)
    best_score = score(best)

    # Conservative because multiple visible faces without localization is uncertain.
    if best_score < 0.45:
        return None, 0.0

    return best, min(0.65, best_score)


def update_audio_started_from_event(state: PerceptionState, event: Event) -> None:
    payload = event.payload or {}
    now = event.timestamp or time()

    clear_speaking_faces(state)

    speaker, confidence = infer_probable_speaker(state)

    state.audio.is_speech_active = True
    state.audio.last_speech_started_at = payload.get("audio_start") or payload.get("timestamp") or now
    state.audio.source_direction = payload.get("source_direction") or "unknown"
    state.audio.source_confidence = _as_float(payload.get("source_confidence"), 0.0)
    state.audio.metadata["last_started_payload"] = payload

    if speaker is not None:
        speaker.speaking = True
        speaker.speaking_confidence = confidence

        state.audio.speaker_track_id = speaker.track_id
        state.audio.speaker_recognized_id = speaker.recognized_id
        state.audio.speaker_recognized_name = speaker.recognized_name
        state.audio.speaker_confidence = confidence
    else:
        state.audio.clear_speaker()

    state.audio.touch()
    state.touch()


def update_audio_stopped_from_event(state: PerceptionState, event: Event) -> None:
    payload = event.payload or {}
    now = event.timestamp or time()

    state.audio.is_speech_active = False
    state.audio.last_speech_stopped_at = payload.get("audio_end") or payload.get("timestamp") or now
    state.audio.last_audio_start = _as_float_or_none(payload.get("audio_start")) or state.audio.last_audio_start
    state.audio.last_audio_end = _as_float_or_none(payload.get("audio_end")) or state.audio.last_audio_end
    state.audio.last_audio_duration = _as_float_or_none(payload.get("duration")) or state.audio.last_audio_duration
    state.audio.metadata["last_stopped_payload"] = payload

    clear_speaking_faces(state)

    state.audio.touch()
    state.touch()


def update_audio_utterance_from_event(state: PerceptionState, event: Event) -> None:
    payload = event.payload or {}
    now = event.timestamp or time()

    state.audio.last_utterance_id = payload.get("utterance_id") or payload.get("request_id")
    state.audio.last_utterance_text = payload.get("text")
    state.audio.last_utterance_at = now

    state.audio.last_audio_start = _as_float_or_none(payload.get("audio_start")) or state.audio.last_audio_start
    state.audio.last_audio_end = _as_float_or_none(payload.get("audio_end")) or state.audio.last_audio_end
    state.audio.last_audio_duration = _as_float_or_none(payload.get("duration")) or state.audio.last_audio_duration

    state.audio.metadata["last_utterance_payload"] = {
        k: v
        for k, v in payload.items()
        if k not in {"text"}
    }

    # Keep speaker assignment from speech-start if it exists.
    if state.audio.speaker_track_id in state.faces:
        face = state.faces[state.audio.speaker_track_id]
        state.audio.speaker_recognized_id = face.recognized_id
        state.audio.speaker_recognized_name = face.recognized_name

    state.audio.touch()
    state.touch()


def expire_stale_observations(
    state: PerceptionState,
    *,
    face_timeout_s: float = DEFAULT_FACE_TIMEOUT_S,
    object_timeout_s: float = DEFAULT_OBJECT_TIMEOUT_S,
) -> bool:
    """Remove stale faces/objects. Returns True if anything changed."""
    now = time()
    changed = False

    stale_faces = [
        track_id
        for track_id, obs in state.faces.items()
        if now - obs.last_seen > face_timeout_s
    ]
    for track_id in stale_faces:
        if state.audio.speaker_track_id == track_id:
            state.audio.clear_speaker()
        del state.faces[track_id]
        changed = True

    stale_objects = [
        track_id
        for track_id, obs in state.objects.items()
        if now - obs.last_seen > object_timeout_s
    ]
    for track_id in stale_objects:
        del state.objects[track_id]
        changed = True

    if changed:
        state.touch()

    return changed


async def perception_loop(
    bus: EventBus,
    state: PerceptionState,
    *,
    face_timeout_s: float = DEFAULT_FACE_TIMEOUT_S,
    object_timeout_s: float = DEFAULT_OBJECT_TIMEOUT_S,
    expire_interval_s: float = 0.25,
    publish_updates: bool = False,
) -> None:
    """Update PerceptionState from vision/audio events."""
    q = bus.subscribe("vision.*", "audio.*")

    async def expiration_loop() -> None:
        while True:
            changed = expire_stale_observations(
                state,
                face_timeout_s=face_timeout_s,
                object_timeout_s=object_timeout_s,
            )
            # perception.updated publication intentionally disabled.
            # if changed and publish_updates:
            #     await bus.publish(Event(
            #         type=PERCEPTION_UPDATED,
            #         source="perception",
            #         payload=state.snapshot(),
            #     ))
            await asyncio.sleep(expire_interval_s)

    expiration_task = asyncio.create_task(expiration_loop())

    try:
        while True:
            event = await q.get()
            changed = False
            payload = event.payload or {}

            if event.type == VISION_FRAME_CAPTURED:
                state.latest_frame_id = payload.get("frame_id")
                state.metadata["camera_id"] = payload.get("camera_id", state.metadata.get("camera_id"))
                state.touch()
                changed = True

            elif event.type == VISION_FACE_DETECTED:
                update_face_from_event(state, event)
                changed = True

            elif event.type == VISION_FACE_LOST:
                track_id = str(payload.get("track_id") or payload.get("id") or "face")
                if track_id in state.faces:
                    if state.audio.speaker_track_id == track_id:
                        state.audio.clear_speaker()
                    del state.faces[track_id]
                    state.touch()
                    changed = True

            elif event.type == VISION_OBJECT_DETECTED:
                update_object_from_event(state, event)
                changed = True

            elif event.type == VISION_OBJECT_LOST:
                track_id = str(payload.get("track_id") or payload.get("id") or payload.get("label") or "object")
                if track_id in state.objects:
                    del state.objects[track_id]
                    state.touch()
                    changed = True

            elif event.type == VISION_SCENE_DESCRIBED:
                state.scene_summary = payload.get("summary") or payload.get("description")
                state.scene_summary_timestamp = event.timestamp or time()
                if "frame_id" in payload:
                    state.latest_frame_id = payload.get("frame_id")
                state.touch()
                changed = True

            elif event.type == AUDIO_USER_STARTED_SPEAKING:
                update_audio_started_from_event(state, event)
                changed = True

            elif event.type == AUDIO_USER_STOPPED_SPEAKING:
                update_audio_stopped_from_event(state, event)
                changed = True

            elif event.type == AUDIO_USER_UTTERANCE_FINAL:
                update_audio_utterance_from_event(state, event)
                changed = True

            # perception.updated publication intentionally disabled.
            # if changed and publish_updates:
            #     await bus.publish(Event(
            #         type=PERCEPTION_UPDATED,
            #         source="perception",
            #         payload=state.snapshot(),
            #     ))

    finally:
        expiration_task.cancel()
