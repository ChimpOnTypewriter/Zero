"""
perception_state.py

Structured present-tense world state for Zero.

PerceptionState should answer:
    "What is currently visible/audible/relevant right now?"

It should NOT:
- decide behavior
- choose attention targets
- call models
- store long-term memory

That belongs to:
- attention.py
- policy.py
- memory.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Any


@dataclass(slots=True)
class FaceObservation:
    track_id: str
    center: tuple[float, float]
    size: float | None = None
    confidence: float = 1.0
    first_seen: float = field(default_factory=time)
    last_seen: float = field(default_factory=time)

    recognized_name: str | None = None
    recognized_id: str | None = None
    recognition_confidence: float | None = None

    speaking: bool = False
    speaking_confidence: float | None = None

    # Optional gaze metadata from vision.
    gaze_vector: list[float] | None = None
    gaze_yaw: float | None = None
    gaze_pitch: float | None = None
    gaze_at_camera: bool | None = None
    gaze_confidence: float | None = None
    gaze_raw: list[float] | None = None

    metadata: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "center": self.center,
            "size": self.size,
            "confidence": self.confidence,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "recognized_name": self.recognized_name,
            "recognized_id": self.recognized_id,
            "recognition_confidence": self.recognition_confidence,
            "speaking": self.speaking,
            "speaking_confidence": self.speaking_confidence,
            "gaze_vector": self.gaze_vector,
            "gaze_yaw": self.gaze_yaw,
            "gaze_pitch": self.gaze_pitch,
            "gaze_at_camera": self.gaze_at_camera,
            "gaze_confidence": self.gaze_confidence,
            "gaze_raw": self.gaze_raw,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class ObjectObservation:
    track_id: str
    label: str
    center: tuple[float, float]
    size: float | None = None
    confidence: float = 1.0
    first_seen: float = field(default_factory=time)
    last_seen: float = field(default_factory=time)
    motion: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "center": self.center,
            "size": self.size,
            "confidence": self.confidence,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "motion": self.motion,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class AudioObservation:
    is_speech_active: bool = False

    speaker_track_id: str | None = None
    speaker_recognized_id: str | None = None
    speaker_recognized_name: str | None = None
    speaker_confidence: float = 0.0

    source_direction: str | None = "unknown"
    source_confidence: float = 0.0

    last_speech_started_at: float | None = None
    last_speech_stopped_at: float | None = None

    last_utterance_id: str | None = None
    last_utterance_text: str | None = None
    last_utterance_at: float | None = None

    last_audio_start: float | None = None
    last_audio_end: float | None = None
    last_audio_duration: float | None = None

    updated_at: float = field(default_factory=time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def touch(self) -> None:
        self.updated_at = time()

    def clear_speaker(self) -> None:
        self.speaker_track_id = None
        self.speaker_recognized_id = None
        self.speaker_recognized_name = None
        self.speaker_confidence = 0.0

    def snapshot(self) -> dict[str, Any]:
        return {
            "is_speech_active": self.is_speech_active,
            "speaker_track_id": self.speaker_track_id,
            "speaker_recognized_id": self.speaker_recognized_id,
            "speaker_recognized_name": self.speaker_recognized_name,
            "speaker_confidence": self.speaker_confidence,
            "source_direction": self.source_direction,
            "source_confidence": self.source_confidence,
            "last_speech_started_at": self.last_speech_started_at,
            "last_speech_stopped_at": self.last_speech_stopped_at,
            "last_utterance_id": self.last_utterance_id,
            "last_utterance_text": self.last_utterance_text,
            "last_utterance_at": self.last_utterance_at,
            "last_audio_start": self.last_audio_start,
            "last_audio_end": self.last_audio_end,
            "last_audio_duration": self.last_audio_duration,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class PerceptionState:
    latest_frame_id: str | None = None
    faces: dict[str, FaceObservation] = field(default_factory=dict)
    objects: dict[str, ObjectObservation] = field(default_factory=dict)
    audio: AudioObservation = field(default_factory=AudioObservation)
    updated_at: float = field(default_factory=time)
    scene_summary: str | None = None
    scene_summary_timestamp: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def touch(self) -> None:
        self.updated_at = time()

    def snapshot(self) -> dict[str, Any]:
        return {
            "latest_frame_id": self.latest_frame_id,
            "updated_at": self.updated_at,
            "scene_summary": self.scene_summary,
            "scene_summary_timestamp": self.scene_summary_timestamp,
            "audio": self.audio.snapshot(),
            "faces": {
                track_id: obs.snapshot()
                for track_id, obs in self.faces.items()
            },
            "objects": {
                track_id: obs.snapshot()
                for track_id, obs in self.objects.items()
            },
            "metadata": self.metadata,
        }
