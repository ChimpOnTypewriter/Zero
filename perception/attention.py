"""
attention.py

Attention state + perception-driven attention loop for Zero.

PerceptionState says what exists.
AttentionState says what currently matters.
Policy/behavior reads AttentionState.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from time import time
from typing import Any

from ..core.event_bus import EventBus
from ..core.event_types import (
    AUDIO_USER_STARTED_SPEAKING,
    AUDIO_USER_STOPPED_SPEAKING,
    CONTROL_SLEEP,
    DIALOGUE_USER_UTTERANCE_FINAL,
    DIALOGUE_ZERO_FINISHED_SPEAKING,
    DIALOGUE_ZERO_STARTED_SPEAKING,
    DIALOGUE_ZERO_THINKING,
)
from .perception_state import FaceObservation, ObjectObservation, PerceptionState


@dataclass(slots=True)
class AttentionState:
    mode: str = "idle"  # idle, attending, listening, speaking, thinking
    target: dict[str, Any] | None = None
    last_face_seen: float | None = None
    social_engagement: float = 0.0
    updated_at: float = 0.0
    last_target_change: float | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "target": self.target,
            "last_face_seen": self.last_face_seen,
            "social_engagement": self.social_engagement,
            "updated_at": self.updated_at,
            "last_target_change": self.last_target_change,
        }


def face_to_target(face: FaceObservation, score: float) -> dict[str, Any]:
    target: dict[str, Any] = {
        "kind": "face",
        "id": face.track_id,
        "center": list(face.center),
        "size": face.size,
        "confidence": face.confidence,
        "score": score,
        "first_seen": face.first_seen,
        "last_seen": face.last_seen,
    }

    if face.recognized_id:
        target["recognized_id"] = face.recognized_id
    if face.recognized_name:
        target["recognized_name"] = face.recognized_name
    if face.recognition_confidence is not None:
        target["recognition_confidence"] = face.recognition_confidence
    if face.speaking:
        target["speaking"] = face.speaking

    if face.gaze_vector is not None:
        target["gaze_vector"] = face.gaze_vector
    if face.gaze_yaw is not None:
        target["gaze_yaw"] = face.gaze_yaw
    if face.gaze_pitch is not None:
        target["gaze_pitch"] = face.gaze_pitch
    if face.gaze_at_camera is not None:
        target["gaze_at_camera"] = face.gaze_at_camera
    if face.gaze_confidence is not None:
        target["gaze_confidence"] = face.gaze_confidence

    return target


def object_to_target(obj: ObjectObservation, score: float) -> dict[str, Any]:
    return {
        "kind": "object",
        "id": obj.track_id,
        "label": obj.label,
        "center": list(obj.center),
        "size": obj.size,
        "confidence": obj.confidence,
        "score": score,
        "first_seen": obj.first_seen,
        "last_seen": obj.last_seen,
    }


def score_face(face: FaceObservation, now: float) -> float:
    age_since_seen = max(0.0, now - face.last_seen)
    confidence = clamp(face.confidence, 0.0, 1.0)
    size = clamp(face.size or 0.0, 0.0, 1.0)

    distance_from_center = distance(face.center, (0.5, 0.5))
    center_bonus = clamp(1.0 - distance_from_center * 1.6, 0.0, 1.0)

    recognized_bonus = 0.15 if face.recognized_id or face.recognized_name else 0.0
    speaking_bonus = 0.35 if face.speaking else 0.0

    gaze_confidence = clamp(face.gaze_confidence or 0.0, 0.0, 1.0)
    gaze_at_camera_bonus = 0.18 * gaze_confidence if face.gaze_at_camera else 0.0

    freshness = clamp(1.0 - (age_since_seen / 3.0), 0.0, 1.0)

    return (
        confidence * 0.42
        + size * 0.23
        + center_bonus * 0.18
        + recognized_bonus
        + speaking_bonus
        + gaze_at_camera_bonus
    ) * freshness


def score_object(obj: ObjectObservation, now: float) -> float:
    age_since_seen = max(0.0, now - obj.last_seen)
    confidence = clamp(obj.confidence, 0.0, 1.0)
    size = clamp(obj.size or 0.0, 0.0, 1.0)
    motion = clamp(obj.motion or 0.0, 0.0, 1.0)

    distance_from_center = distance(obj.center, (0.5, 0.5))
    center_bonus = clamp(1.0 - distance_from_center * 1.6, 0.0, 1.0)
    freshness = clamp(1.0 - (age_since_seen / 4.0), 0.0, 1.0)

    return (
        confidence * 0.35
        + size * 0.15
        + center_bonus * 0.15
        + motion * 0.25
    ) * freshness


def select_attention_target(
    perception: PerceptionState,
    current_target: dict[str, Any] | None,
    *,
    switch_margin: float = 0.18,
    current_target_bonus: float = 0.22,
    min_score: float = 0.25,
) -> dict[str, Any] | None:
    now = time()
    candidates: list[dict[str, Any]] = []

    current_id = current_target.get("id") if current_target else None
    current_kind = current_target.get("kind") if current_target else None

    for face in perception.faces.values():
        score = score_face(face, now)

        if current_kind == "face" and face.track_id == current_id:
            score += current_target_bonus

        candidates.append(face_to_target(face, score))

    viable_faces = [
        c for c in candidates
        if c["kind"] == "face" and c["score"] >= min_score
    ]

    if viable_faces:
        candidates = viable_faces
    else:
        for obj in perception.objects.values():
            score = score_object(obj, now)

            if current_kind == "object" and obj.track_id == current_id:
                score += current_target_bonus

            candidates.append(object_to_target(obj, score))

    if not candidates:
        return None

    candidates.sort(key=lambda c: c["score"], reverse=True)
    best = candidates[0]

    if best["score"] < min_score:
        return None

    if current_target:
        current_score = float(current_target.get("score", 0.0))
        same_target = (
            current_target.get("kind") == best.get("kind")
            and current_target.get("id") == best.get("id")
        )

        if same_target:
            return best

        current_still_exists = target_exists(perception, current_target)
        if current_still_exists and best["score"] < current_score + switch_margin:
            return current_target

    return best




def speaker_target_from_perception(
    perception: PerceptionState,
) -> dict[str, Any] | None:
    """
    Convert inferred audio speaker into an attention target if possible.
    """
    speaker_track_id = perception.audio.speaker_track_id
    if not speaker_track_id:
        return None

    face = perception.faces.get(speaker_track_id)
    if face is None:
        return None

    score = score_face(face, time()) + 0.45
    return face_to_target(face, score)


def target_exists(perception: PerceptionState, target: dict[str, Any]) -> bool:
    kind = target.get("kind")
    target_id = target.get("id")

    if kind == "face":
        return target_id in perception.faces
    if kind == "object":
        return target_id in perception.objects
    return False


def selected_face_from_perception(
    perception: PerceptionState,
    target: dict[str, Any] | None,
) -> FaceObservation | None:
    if not target:
        return None
    if target.get("kind") != "face":
        return None
    target_id = target.get("id")
    if not target_id:
        return None
    return perception.faces.get(str(target_id))


def gaze_social_engagement_delta(face: FaceObservation | None) -> float:
    """
    Small social engagement adjustment from gaze.

    Looking toward Zero is socially meaningful.
    Looking away is only weakly meaningful; people talk and think while looking away.
    """
    if face is None:
        return 0.0

    confidence = clamp(face.gaze_confidence or 0.0, 0.0, 1.0)

    if face.gaze_at_camera:
        return 0.018 * confidence

    if face.gaze_at_camera is False and confidence >= 0.65:
        return -0.004 * confidence

    return 0.0


async def attention_loop(
    bus: EventBus,
    state: AttentionState,
    perception: PerceptionState,
    *,
    tick_s: float = 0.1,
    disengage_delay_s: float = 1.25,
) -> None:
    q = bus.subscribe("*")
    forced_mode: str | None = None
    last_target_present_at: float | None = None

    async def event_listener() -> None:
        nonlocal forced_mode

        while True:
            event = await q.get()

            if event.type == AUDIO_USER_STARTED_SPEAKING:
                forced_mode = "listening"
                state.mode = "listening"

                speaker_target = speaker_target_from_perception(perception)
                if speaker_target is not None:
                    if target_changed(state.target, speaker_target):
                        state.last_target_change = time()
                    state.target = speaker_target

            elif event.type == AUDIO_USER_STOPPED_SPEAKING:
                if forced_mode == "listening":
                    forced_mode = None

                if state.target is not None:
                    state.mode = "attending"
                else:
                    state.mode = "idle"

            elif event.type == DIALOGUE_USER_UTTERANCE_FINAL:
                forced_mode = "thinking"
                state.mode = "thinking"

            elif event.type == DIALOGUE_ZERO_THINKING:
                forced_mode = "thinking"
                state.mode = "thinking"

            elif event.type == DIALOGUE_ZERO_STARTED_SPEAKING:
                forced_mode = "speaking"
                state.mode = "speaking"

            elif event.type == DIALOGUE_ZERO_FINISHED_SPEAKING:
                forced_mode = None
                state.mode = "attending" if state.target else "idle"

            elif event.type == CONTROL_SLEEP:
                forced_mode = None
                state.mode = "idle"
                state.target = None
                state.social_engagement = 0.0
                state.last_face_seen = None
                state.last_target_change = time()
                state.updated_at = time()

    listener_task = asyncio.create_task(event_listener())

    try:
        while True:
            now = time()
            previous_target = state.target
            selected = select_attention_target(perception, state.target)

            if selected is not None:
                last_target_present_at = now

                if target_changed(previous_target, selected):
                    state.last_target_change = now

                state.target = selected

                if selected.get("kind") == "face":
                    state.last_face_seen = now

                    selected_face = selected_face_from_perception(
                        perception,
                        selected,
                    )
                    gaze_delta = gaze_social_engagement_delta(selected_face)

                    state.social_engagement = clamp(
                        state.social_engagement + 0.015 + gaze_delta,
                        0.0,
                        1.0,
                    )

                if forced_mode is None:
                    state.mode = "attending"

            else:
                if (
                    last_target_present_at is not None
                    and now - last_target_present_at < disengage_delay_s
                    and state.target is not None
                ):
                    if forced_mode is None:
                        state.mode = "attending"
                else:
                    if target_changed(state.target, None):
                        state.last_target_change = now
                    state.target = None
                    if forced_mode is None:
                        state.mode = "idle"

            if perception.audio.is_speech_active:
                state.social_engagement = min(
                    1.0,
                    state.social_engagement + 0.02,
                )
            elif state.last_face_seen is None or now - state.last_face_seen > 3.0:
                state.social_engagement = max(
                    0.0,
                    state.social_engagement - 0.01,
                )

            if forced_mode is not None:
                state.mode = forced_mode

            state.updated_at = now
            await asyncio.sleep(tick_s)

    finally:
        listener_task.cancel()


def target_changed(
    old: dict[str, Any] | None,
    new: dict[str, Any] | None,
) -> bool:
    if old is None and new is None:
        return False
    if old is None or new is None:
        return True
    return old.get("kind") != new.get("kind") or old.get("id") != new.get("id")


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
