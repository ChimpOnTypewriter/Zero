"""
face_recognition.py

Anonymous familiarity + optional identity recognition for Zero's vision worker.

This module owns:
- JSON-backed known-face store
- ArcFace embedding buffers
- recognition hysteresis
- tentative anonymous auto-enrollment
- temporary detection embeddings for embedding-assisted tracking

Optimization:
- Recognition reuses fresh tracking embeddings when available.
- ArcFace falls back to a new track crop inference only when needed.

It should NOT contain:
- RetinaFace detector logic
- track matching logic
- transport/event emission
"""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .face_types import FaceDetection, FaceTrack, l2_normalize
from .vision_models import ArcFaceTRT


class KnownFaceDB:
    """JSON-backed known-face store with cached lookup and coalesced persistence."""

    def __init__(self, path: str, *, save_debounce_s: float = 0.5):
        self.path = Path(path)
        self.data = {
            "version": 1,
            "next_auto_index": 1,
            "people": {},
        }
        self.save_debounce_s = max(0.0, save_debounce_s)
        self._data_lock = threading.RLock()
        self._save_condition = threading.Condition()
        self._write_generation = 0
        self._completed_generation = 0
        self._immediate_generation = 0
        self._last_request_at = 0.0
        self._last_error: BaseException | None = None
        self._last_error_generation = 0
        self._closed = False
        self._centroid_cache_dirty = True
        self._centroid_cache: dict[
            int, tuple[list[str], list[dict[str, Any]], np.ndarray]
        ] = {}
        self.load()
        self._save_thread = threading.Thread(
            target=self._save_loop,
            name="known-face-db-writer",
            daemon=True,
        )
        self._save_thread.start()

    def load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            with self._data_lock:
                self.data.update(loaded)
                self.data.setdefault("people", {})
                self.data.setdefault("next_auto_index", 1)
                self._invalidate_centroid_cache_locked()

    def save(self) -> None:
        target = self._request_save(immediate=True)
        self.flush(target_generation=target)

    def flush(
        self,
        *,
        timeout_s: float = 5.0,
        target_generation: int | None = None,
    ) -> None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._save_condition:
            target = (
                self._write_generation
                if target_generation is None
                else target_generation
            )
            while self._completed_generation < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out saving known-face database")
                self._save_condition.wait(remaining)
            if (
                self._last_error is not None
                and self._last_error_generation >= target
            ):
                raise RuntimeError("failed to save known-face database") from self._last_error

    def close(self) -> None:
        with self._save_condition:
            if self._closed:
                return
            # Reject new mutations first, then force every already-requested
            # generation past the normal debounce window.
            self._closed = True
            target = self._write_generation
            self._immediate_generation = max(
                self._immediate_generation,
                target,
            )
            self._save_condition.notify_all()
        if target:
            self.flush(target_generation=target)
        self._save_thread.join(timeout=5.0)
        if self._save_thread.is_alive():
            raise RuntimeError("known-face database writer did not stop")

    def count(self) -> int:
        with self._data_lock:
            return len(self.data.get("people", {}))

    def people(self) -> dict[str, dict[str, Any]]:
        with self._data_lock:
            self._invalidate_centroid_cache_locked()
            return self.data.setdefault("people", {})

    def find_best(
        self, embedding: np.ndarray
    ) -> tuple[str | None, dict[str, Any] | None, float]:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        with self._data_lock:
            self._ensure_centroid_cache_locked()
            cached = self._centroid_cache.get(vector.size)
            if cached is None:
                return None, None, -1.0
            person_ids, people, matrix = cached
            scores = matrix @ vector
            index = int(np.argmax(scores))
            return person_ids[index], people[index], float(scores[index])

    def create_auto_identity(
        self, embedding: np.ndarray
    ) -> tuple[str, dict[str, Any]]:
        with self._data_lock:
            idx = int(self.data.get("next_auto_index", 1))
            person_id = f"auto_{idx:03d}"
            self.data["next_auto_index"] = idx + 1
            now = time.time()
            person = {
                "person_id": person_id,
                "name": None,
                "status": "tentative",
                "centroid": embedding.astype(float).tolist(),
                "sample_count": 1,
                "seen_count": 1,
                "first_seen": now,
                "last_seen": now,
            }
            self.data.setdefault("people", {})[person_id] = person
            self._invalidate_centroid_cache_locked()
        self.save()
        return person_id, person

    def update_seen(
        self,
        person_id: str,
        embedding: np.ndarray | None = None,
    ) -> None:
        with self._data_lock:
            person = self.data.setdefault("people", {}).get(person_id)
            if not person:
                return
            now = time.time()
            person["last_seen"] = now
            person["seen_count"] = int(person.get("seen_count", 0)) + 1
            if embedding is not None:
                old = l2_normalize(
                    np.asarray(person.get("centroid", []), dtype=np.float32)
                )
                count = max(1, int(person.get("sample_count", 1)))
                updated = l2_normalize(
                    (old * count + embedding) / float(count + 1)
                )
                person["centroid"] = updated.astype(float).tolist()
                person["sample_count"] = count + 1
                self._invalidate_centroid_cache_locked()
        self._request_save(immediate=False)

    def set_name(self, person_id: str, name: str) -> bool:
        with self._data_lock:
            person = self.data.setdefault("people", {}).get(person_id)
            if not person:
                return False
            person["name"] = name
            person["status"] = "named"
            person["updated_at"] = time.time()
        self.save()
        return True

    def _ensure_centroid_cache_locked(self) -> None:
        if not self._centroid_cache_dirty:
            return
        grouped: dict[
            int, tuple[list[str], list[dict[str, Any]], list[np.ndarray]]
        ] = {}
        for person_id, person in self.data.setdefault("people", {}).items():
            centroid = np.asarray(person.get("centroid", []), dtype=np.float32)
            if centroid.size == 0:
                continue
            centroid = l2_normalize(centroid.reshape(-1))
            ids, people, vectors = grouped.setdefault(
                centroid.size, ([], [], [])
            )
            ids.append(person_id)
            people.append(person)
            vectors.append(centroid)
        self._centroid_cache = {
            size: (ids, people, np.stack(vectors, axis=0))
            for size, (ids, people, vectors) in grouped.items()
        }
        self._centroid_cache_dirty = False

    def _invalidate_centroid_cache_locked(self) -> None:
        self._centroid_cache_dirty = True
        self._centroid_cache = {}

    def _request_save(self, *, immediate: bool) -> int:
        with self._save_condition:
            if self._closed:
                raise RuntimeError("known-face database is closed")
            self._write_generation += 1
            target = self._write_generation
            self._last_request_at = time.monotonic()
            if immediate:
                self._immediate_generation = target
            self._save_condition.notify_all()
            return target

    def _save_loop(self) -> None:
        while True:
            with self._save_condition:
                while (
                    self._completed_generation >= self._write_generation
                    and not self._closed
                ):
                    self._save_condition.wait()
                if (
                    self._closed
                    and self._completed_generation >= self._write_generation
                ):
                    return
                if self._immediate_generation > self._completed_generation:
                    target = self._immediate_generation
                else:
                    target = self._write_generation
                    due_at = self._last_request_at + self.save_debounce_s
                    remaining = due_at - time.monotonic()
                    if remaining > 0:
                        self._save_condition.wait(remaining)
                        continue

            with self._data_lock:
                snapshot = copy.deepcopy(self.data)
            error: BaseException | None = None
            try:
                self._write_snapshot(snapshot)
            except BaseException as exc:
                error = exc

            with self._save_condition:
                self._completed_generation = max(
                    self._completed_generation, target
                )
                if error is not None:
                    self._last_error = error
                    self._last_error_generation = target
                self._save_condition.notify_all()

    def _write_snapshot(self, snapshot: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2)
        os.replace(tmp, self.path)


class FaceRecognizer:
    def __init__(
        self,
        *,
        arcface: ArcFaceTRT,
        db: KnownFaceDB,
        recognition_threshold: float = 0.45,
        auto_enroll_max_similarity: float = 0.28,
        min_track_hits: int = 12,
        min_face_size: float = 0.015,
        min_face_confidence: float = 0.85,
        recognition_interval_s: float = 1.0,
        enroll_samples: int = 3,
        enrollment_consistency: float = 0.72,
        hysteresis_hits: int = 2,
        auto_enroll: bool = True,
        buffer_ttl_s: float = 8.0,
        prefer_tracking_embedding: bool = True,
        tracking_embedding_max_age_s: float = 0.25,
    ):
        self.arcface = arcface
        self.db = db
        self.recognition_threshold = recognition_threshold
        self.auto_enroll_max_similarity = auto_enroll_max_similarity
        self.min_track_hits = min_track_hits
        self.min_face_size = min_face_size
        self.min_face_confidence = min_face_confidence
        self.recognition_interval_s = recognition_interval_s
        self.enroll_samples = enroll_samples
        self.enrollment_consistency = enrollment_consistency
        self.hysteresis_hits = hysteresis_hits
        self.auto_enroll = auto_enroll
        self.buffer_ttl_s = buffer_ttl_s
        self.prefer_tracking_embedding = prefer_tracking_embedding
        self.tracking_embedding_max_age_s = tracking_embedding_max_age_s

        # Lightweight counters for tuning/debugging.
        self.embedding_reuse_count = 0
        self.embedding_inference_count = 0

        self.last_checked_by_track: dict[str, float] = {}
        self.last_seen_by_track: dict[str, float] = {}
        self.embedding_buffer_by_track: dict[str, list[np.ndarray]] = {}
        self.candidate_hits_by_track: dict[str, dict[str, int]] = {}

    def cleanup_stale_track_buffers(self, now: float | None = None) -> None:
        """
        TTL-based cleanup.

        Do NOT delete buffers just because a track was absent from active_tracks
        in a single frame. Ghost tracking and brief misses are normal.
        """
        now = time.monotonic() if now is None else now

        for track_id, last_seen in list(self.last_seen_by_track.items()):
            if now - last_seen <= self.buffer_ttl_s:
                continue

            self.last_seen_by_track.pop(track_id, None)
            self.last_checked_by_track.pop(track_id, None)
            self.embedding_buffer_by_track.pop(track_id, None)
            self.candidate_hits_by_track.pop(track_id, None)

    def embed_detections_for_tracking(
        self,
        frame_bgr: np.ndarray,
        detections: list[FaceDetection],
        *,
        min_confidence: float = 0.75,
        min_size: float = 0.006,
        max_detections: int = 4,
        candidate_indices: list[int] | None = None,
    ) -> None:
        """
        Give detections temporary embeddings before tracker matching.

        This helps the tracker reassociate briefly lost or shifted faces.
        """
        allowed = (
            set(candidate_indices)
            if candidate_indices is not None
            else set(range(len(detections)))
        )
        candidates = sorted(
            [
                (index, detection)
                for index, detection in enumerate(detections)
                if (
                    index in allowed
                    and detection.confidence >= min_confidence
                    and detection.size >= min_size
                )
            ],
            key=lambda item: item[1].confidence * max(item[1].size, 0.001),
            reverse=True,
        )[:max_detections]

        embeddings = self.arcface.embed_detections(
            frame_bgr, [detection for _, detection in candidates]
        )
        for (_, detection), embedding in zip(candidates, embeddings):
            detection.embedding = embedding

    def process_tracks(self, frame_bgr: np.ndarray, tracks: list[FaceTrack]) -> None:
        now = time.monotonic()
        self.cleanup_stale_track_buffers(now)

        for track in tracks:
            self.last_seen_by_track[track.track_id] = now

            if not self._track_quality_ok(track):
                continue

            last_checked = self.last_checked_by_track.get(track.track_id, 0.0)
            if now - last_checked < self.recognition_interval_s:
                continue

            self.last_checked_by_track[track.track_id] = now

            embedding, source = self._embedding_for_track(
                frame_bgr,
                track,
                now=now,
            )
            if embedding is None:
                continue

            # Only feed recognition embeddings back into track continuity if this
            # call produced a new embedding. If the tracker already updated the
            # embedding from the current detection, doing it again would overweight
            # the same observation and waste inference.
            if source == "arcface_inference":
                track.update_embedding(embedding, timestamp=now)

            self._recognize_or_enroll(track, embedding)

    def _embedding_for_track(
        self,
        frame_bgr: np.ndarray,
        track: FaceTrack,
        *,
        now: float,
    ) -> tuple[np.ndarray | None, str]:
        """
        Return a recognition embedding for this track.

        Preferred path:
            Reuse a fresh track.track_embedding already produced by the
            embedding-assisted tracker.

        Fallback path:
            Run ArcFace on the current track crop.

        This avoids doing ArcFace inference twice on the same face/frame when
        embed_detections_for_tracking() was already used before tracker.update().
        """
        if (
            self.prefer_tracking_embedding
            and track.track_embedding is not None
            and track.last_embedding_at is not None
            and now - track.last_embedding_at <= self.tracking_embedding_max_age_s
        ):
            self.embedding_reuse_count += 1
            return l2_normalize(track.track_embedding), "tracking_embedding"

        embedding = self.arcface.embed_track(frame_bgr, track)
        if embedding is None:
            return None, "none"

        self.embedding_inference_count += 1
        return l2_normalize(embedding), "arcface_inference"

    def _track_quality_ok(self, track: FaceTrack) -> bool:
        if track.hits < self.min_track_hits:
            return False
        if track.confidence < self.min_face_confidence:
            return False
        if track.size < self.min_face_size:
            return False

        x1, y1, x2, y2 = track.bbox
        if x1 <= 0.01 or y1 <= 0.01 or x2 >= 0.99 or y2 >= 0.99:
            return False

        return True

    def _recognize_or_enroll(self, track: FaceTrack, embedding: np.ndarray) -> None:
        best_id, best_person, best_score = self.db.find_best(embedding)

        if best_id and best_score >= self.recognition_threshold:
            self._apply_recognition(track, best_id, best_person, best_score, embedding)
            return

        track.recognized_id = None
        track.recognized_name = None
        track.recognition_confidence = None
        track.recognition_status = "unknown"

        if not self.auto_enroll:
            return

        buf = self.embedding_buffer_by_track.setdefault(track.track_id, [])
        buf.append(embedding)

        if len(buf) > self.enroll_samples:
            del buf[0 : len(buf) - self.enroll_samples]

        if len(buf) < self.enroll_samples:
            return

        centroid, consistency = mean_embedding_with_consistency(buf)

        if consistency < self.enrollment_consistency:
            return

        existing_id, _, existing_score = self.db.find_best(centroid)
        if existing_id and existing_score >= self.auto_enroll_max_similarity:
            return

        person_id, person = self.db.create_auto_identity(centroid)
        track.recognized_id = person_id
        track.recognized_name = person.get("name")
        track.recognition_confidence = 1.0
        track.recognition_status = person.get("status", "tentative")

    def _apply_recognition(
        self,
        track: FaceTrack,
        person_id: str,
        person: dict[str, Any] | None,
        score: float,
        embedding: np.ndarray,
    ) -> None:
        hits = self.candidate_hits_by_track.setdefault(track.track_id, {})
        hits[person_id] = hits.get(person_id, 0) + 1

        for other in list(hits.keys()):
            if other != person_id:
                hits[other] = max(0, hits[other] - 1)
                if hits[other] == 0:
                    del hits[other]

        current_id = track.recognized_id
        if current_id == person_id or hits[person_id] >= self.hysteresis_hits:
            track.recognized_id = person_id
            track.recognized_name = person.get("name") if person else None
            track.recognition_confidence = score
            track.recognition_status = (person or {}).get("status", "tentative")
            self.db.update_seen(person_id, embedding)


def mean_embedding_with_consistency(
    embeddings: list[np.ndarray],
) -> tuple[np.ndarray, float]:
    stack = np.stack([l2_normalize(e) for e in embeddings], axis=0)
    centroid = l2_normalize(np.mean(stack, axis=0))
    similarities = stack @ centroid
    consistency = float(np.mean(similarities))
    return centroid, consistency
