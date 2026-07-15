"""
face_types.py

Shared face detection / tracking data types for Zero's vision worker.

These classes are intentionally lightweight and model-agnostic:
- FaceDetection represents one detector output for one frame.
- FaceTrack represents a temporally persistent tracked face.

Recognition is optional metadata layered onto FaceTrack.
Tracking embeddings are optional and used only when ArcFace is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class FaceDetection:
    bbox: tuple[float, float, float, float]  # normalized x1, y1, x2, y2
    confidence: float
    landmarks: list[tuple[float, float]] | None = None  # normalized 5-point landmarks
    embedding: np.ndarray | None = None  # optional temporary ArcFace embedding

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, (x2 - x1) * (y2 - y1))


@dataclass(slots=True)
class FaceTrack:
    track_id: str
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    confidence: float
    first_seen: float
    last_seen: float

    missing_frames: int = 0
    hits: int = 1
    total_hits: int = 1
    last_frame_id: str | None = None

    # Recognition/familiarity metadata.
    recognized_id: str | None = None
    recognized_name: str | None = None
    recognition_confidence: float | None = None
    recognition_status: str | None = None

    landmarks: list[tuple[float, float]] | None = None

    # Optional gaze metadata, populated by MobileGazeTRT.
    gaze_vector: list[float] | None = None
    gaze_yaw: float | None = None
    gaze_pitch: float | None = None
    gaze_at_camera: bool | None = None
    gaze_confidence: float | None = None
    gaze_raw: list[float] | None = None

    # Embedding used for tracking continuity, independent of final identity.
    track_embedding: np.ndarray | None = None
    last_embedding_at: float | None = None
    embedding_samples: int = 0

    # Ghost tracks can be reacquired briefly before deletion.
    ghosted_at: float | None = None
    lost_emitted: bool = False

    def update(
        self,
        detection: FaceDetection,
        *,
        timestamp: float,
        frame_id: str | None,
        monotonic_timestamp: float | None = None,
    ) -> None:
        self.bbox = detection.bbox
        self.center = detection.center
        self.confidence = detection.confidence
        self.landmarks = detection.landmarks
        self.last_seen = timestamp
        self.last_frame_id = frame_id
        self.missing_frames = 0
        self.ghosted_at = None
        self.lost_emitted = False
        self.hits += 1
        self.total_hits += 1

        if detection.embedding is not None:
            self.update_embedding(
                detection.embedding,
                timestamp=(
                    timestamp
                    if monotonic_timestamp is None
                    else monotonic_timestamp
                ),
            )

    def update_embedding(
        self,
        embedding: np.ndarray,
        *,
        timestamp: float | None = None,
    ) -> None:
        embedding = l2_normalize(embedding)

        if self.track_embedding is None:
            self.track_embedding = embedding
            self.embedding_samples = 1
        else:
            n = max(1, self.embedding_samples)
            self.track_embedding = l2_normalize(
                (self.track_embedding * n + embedding) / float(n + 1)
            )
            self.embedding_samples = n + 1

        self.last_embedding_at = timestamp

    def payload(
        self,
        *,
        frame_id: str | None,
        camera_id: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "track_id": self.track_id,
            "center": [self.center[0], self.center[1]],
            "bbox": list(self.bbox),
            "size": self.size,
            "confidence": self.confidence,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "hits": self.hits,
            "total_hits": self.total_hits,
            "missing_frames": self.missing_frames,
            "embedding_samples": self.embedding_samples,
        }

        if frame_id:
            payload["frame_id"] = frame_id
        if camera_id:
            payload["camera_id"] = camera_id
        if self.landmarks:
            payload["landmarks"] = [[x, y] for x, y in self.landmarks]

        if self.gaze_vector is not None:
            payload["gaze_vector"] = self.gaze_vector
        if self.gaze_yaw is not None:
            payload["gaze_yaw"] = self.gaze_yaw
        if self.gaze_pitch is not None:
            payload["gaze_pitch"] = self.gaze_pitch
        if self.gaze_at_camera is not None:
            payload["gaze_at_camera"] = self.gaze_at_camera
        if self.gaze_confidence is not None:
            payload["gaze_confidence"] = self.gaze_confidence
        if self.gaze_raw is not None:
            payload["gaze_raw"] = self.gaze_raw

        if self.recognized_id:
            payload["recognized_id"] = self.recognized_id
        if self.recognized_name:
            payload["recognized_name"] = self.recognized_name
        if self.recognition_confidence is not None:
            payload["recognition_confidence"] = self.recognition_confidence
        if self.recognition_status:
            payload["recognition_status"] = self.recognition_status

        return payload

    def lost_payload(
        self,
        *,
        frame_id: str | None,
        camera_id: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "track_id": self.track_id,
            "last_center": [self.center[0], self.center[1]],
            "last_bbox": list(self.bbox),
            "last_seen": self.last_seen,
            "hits": self.hits,
            "total_hits": self.total_hits,
        }

        if frame_id:
            payload["frame_id"] = frame_id
        if camera_id:
            payload["camera_id"] = camera_id
        if self.recognized_id:
            payload["recognized_id"] = self.recognized_id
        if self.recognized_name:
            payload["recognized_name"] = self.recognized_name
        if self.recognition_status:
            payload["recognition_status"] = self.recognition_status

        return payload

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, (x2 - x1) * (y2 - y1))


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return v
    return v / norm
