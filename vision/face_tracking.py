"""
face_tracking.py

Embedding-assisted face tracking for Zero's vision worker.

This module owns temporal continuity:
- Match detections to existing tracks
- Maintain stable track IDs
- Keep ghost tracks briefly for reacquisition
- Use geometry first, embeddings when available

It should NOT contain:
- TensorRT model code
- known-face DB logic
- websocket/event emission
"""

from __future__ import annotations

import math

import numpy as np

from .face_types import FaceDetection, FaceTrack


class FaceTracker:
    def __init__(
        self,
        *,
        match_distance: float = 0.18,
        max_missing_frames: int = 5,
        min_hits_to_emit: int = 1,
        iou_match_threshold: float = 0.20,
        embedding_match_threshold: float = 0.35,
        ghost_ttl_s: float = 1.5,
        spatial_weight: float = 0.45,
        iou_weight: float = 0.25,
        embedding_weight: float = 0.30,
        min_combined_score: float = 0.42,
    ):
        self.match_distance = match_distance
        self.max_missing_frames = max_missing_frames
        self.min_hits_to_emit = min_hits_to_emit

        self.iou_match_threshold = iou_match_threshold
        self.embedding_match_threshold = embedding_match_threshold
        self.ghost_ttl_s = ghost_ttl_s

        self.spatial_weight = spatial_weight
        self.iou_weight = iou_weight
        self.embedding_weight = embedding_weight
        self.min_combined_score = min_combined_score

        self.tracks: dict[str, FaceTrack] = {}
        self.next_id = 1
        self._association_detections: list[FaceDetection] | None = None
        self._association_track_signature: tuple[tuple[object, ...], ...] = ()
        self._association_geometry: dict[
            tuple[str, int], tuple[float, float, float]
        ] = {}

    def update(
        self,
        detections: list[FaceDetection],
        *,
        timestamp: float,
        frame_id: str | None,
        monotonic_timestamp: float | None = None,
    ) -> tuple[list[FaceTrack], list[FaceTrack]]:
        """
        Update tracks from current-frame detections.

        Returns:
            active_tracks_to_emit, lost_tracks_to_emit

        Lost tracks may remain as ghosts after being emitted lost, so they can
        still be reacquired briefly with the same track_id.
        """
        internal_now = timestamp if monotonic_timestamp is None else monotonic_timestamp
        self._purge_expired_ghosts(internal_now)

        unmatched_track_ids = set(self.tracks.keys())
        unmatched_detection_indices = set(range(len(detections)))
        possible: list[tuple[float, str, int]] = []
        geometry = self._association_geometry_for(detections)

        for track_id, track in self.tracks.items():
            for det_idx, det in enumerate(detections):
                score = self._match_score_from_geometry(
                    track,
                    det,
                    geometry[(track_id, det_idx)],
                )
                if score >= self.min_combined_score:
                    possible.append((score, track_id, det_idx))

        possible.sort(key=lambda item: item[0], reverse=True)

        used_tracks: set[str] = set()
        used_dets: set[int] = set()

        for _, track_id, det_idx in possible:
            if track_id in used_tracks or det_idx in used_dets:
                continue

            self.tracks[track_id].update(
                detections[det_idx],
                timestamp=timestamp,
                frame_id=frame_id,
                monotonic_timestamp=internal_now,
            )

            used_tracks.add(track_id)
            used_dets.add(det_idx)
            unmatched_track_ids.discard(track_id)
            unmatched_detection_indices.discard(det_idx)

        for det_idx in unmatched_detection_indices:
            det = detections[det_idx]
            track_id = f"face_{self.next_id:03d}"
            self.next_id += 1

            track = FaceTrack(
                track_id=track_id,
                bbox=det.bbox,
                center=det.center,
                confidence=det.confidence,
                first_seen=timestamp,
                last_seen=timestamp,
                landmarks=det.landmarks,
                last_frame_id=frame_id,
            )

            if det.embedding is not None:
                track.update_embedding(det.embedding, timestamp=internal_now)

            self.tracks[track_id] = track

        lost_tracks: list[FaceTrack] = []

        for track_id in list(unmatched_track_ids):
            track = self.tracks[track_id]
            track.missing_frames += 1

            if track.ghosted_at is None:
                track.ghosted_at = internal_now

            # Emit lost once after a short miss window, but keep the ghost alive
            # until ghost_ttl_s expires.
            if track.missing_frames > self.max_missing_frames and not track.lost_emitted:
                lost_tracks.append(track)
                track.lost_emitted = True
                track.ghosted_at = internal_now

        active_tracks = [
            track
            for track in self.tracks.values()
            if (
                track.hits >= self.min_hits_to_emit
                and track.missing_frames == 0
                and track.ghosted_at is None
            )
        ]

        self._clear_association_geometry()
        return active_tracks, lost_tracks

    def embedding_candidate_indices(
        self,
        detections: list[FaceDetection],
        *,
        ambiguity_margin: float = 0.12,
        max_detections: int = 4,
    ) -> list[int]:
        """Select detections whose association materially benefits from ArcFace.

        Clear, stable geometry matches reuse their track embedding and avoid a
        per-frame ArcFace call. New, ghosted, embedding-less, and ambiguous
        matches retain the existing embedding-assisted behavior.
        """
        selected: list[tuple[float, int]] = []
        geometry_cache = self._prepare_association_geometry(detections)
        for det_idx, det in enumerate(detections):
            geometric: list[tuple[float, FaceTrack]] = []
            for track_id, track in self.tracks.items():
                spatial, iou, iou_score = geometry_cache[(track_id, det_idx)]
                if spatial <= 0.0 and iou < self.iou_match_threshold:
                    continue
                score = (
                    spatial * self.spatial_weight
                    + iou_score * self.iou_weight
                )
                geometric.append((score, track))

            geometric.sort(key=lambda item: item[0], reverse=True)
            needs_embedding = not geometric
            if geometric:
                best_score, best_track = geometric[0]
                needs_embedding = (
                    best_score < self.min_combined_score
                    or best_track.track_embedding is None
                    or best_track.ghosted_at is not None
                    or best_track.missing_frames > 0
                    or (
                        len(geometric) > 1
                        and best_score - geometric[1][0] < ambiguity_margin
                    )
                )
            if needs_embedding:
                priority = det.confidence * max(det.size, 0.001)
                selected.append((priority, det_idx))

        selected.sort(reverse=True)
        return [index for _, index in selected[: max(0, max_detections)]]

    def match_score(self, track: FaceTrack, det: FaceDetection) -> float:
        """
        Combined matching score.

        Geometry:
            spatial_score: high when centers are close.
            iou_score: high when boxes overlap.

        Embedding:
            embedding_score: high when ArcFace embeddings agree.
            Only available if the recognizer supplied a temporary detection
            embedding and the track already has an embedding memory.
        """
        geometry = self._pair_geometry(track, det)
        return self._match_score_from_geometry(track, det, geometry)

    def _match_score_from_geometry(
        self,
        track: FaceTrack,
        det: FaceDetection,
        geometry: tuple[float, float, float],
    ) -> float:
        spatial_score, iou, iou_score = geometry
        embedding_score = 0.0
        has_embedding_match = False

        if track.track_embedding is not None and det.embedding is not None:
            sim = float(np.dot(track.track_embedding, det.embedding))
            embedding_score = clamp01(
                (sim - self.embedding_match_threshold)
                / max(1.0 - self.embedding_match_threshold, 1e-6)
            )
            has_embedding_match = sim >= self.embedding_match_threshold

        # Require at least one plausible matching signal.
        if spatial_score <= 0.0 and iou < self.iou_match_threshold and not has_embedding_match:
            return 0.0

        # Ghosts are allowed to reconnect, but slightly penalized unless the
        # embedding says "yes, that's the same face."
        ghost_penalty = 0.88 if track.ghosted_at is not None and not has_embedding_match else 1.0

        return (
            spatial_score * self.spatial_weight
            + iou_score * self.iou_weight
            + embedding_score * self.embedding_weight
        ) * ghost_penalty

    def _pair_geometry(
        self,
        track: FaceTrack,
        det: FaceDetection,
    ) -> tuple[float, float, float]:
        dist = center_distance(track.center, det.center)
        spatial_score = clamp01(
            1.0 - (dist / max(self.match_distance, 1e-6))
        )
        iou = bbox_iou(track.bbox, det.bbox)
        iou_score = clamp01(iou / max(self.iou_match_threshold, 1e-6))
        return spatial_score, iou, iou_score

    def _track_signature(self) -> tuple[tuple[object, ...], ...]:
        return tuple(
            (
                track_id,
                track.center,
                track.bbox,
                track.ghosted_at,
                track.missing_frames,
            )
            for track_id, track in self.tracks.items()
        )

    def _prepare_association_geometry(
        self,
        detections: list[FaceDetection],
    ) -> dict[tuple[str, int], tuple[float, float, float]]:
        signature = self._track_signature()
        self._association_detections = detections
        self._association_track_signature = signature
        self._association_geometry = {
            (track_id, det_idx): self._pair_geometry(track, det)
            for track_id, track in self.tracks.items()
            for det_idx, det in enumerate(detections)
        }
        return self._association_geometry

    def _association_geometry_for(
        self,
        detections: list[FaceDetection],
    ) -> dict[tuple[str, int], tuple[float, float, float]]:
        if (
            self._association_detections is detections
            and self._association_track_signature == self._track_signature()
        ):
            return self._association_geometry
        return self._prepare_association_geometry(detections)

    def _clear_association_geometry(self) -> None:
        self._association_detections = None
        self._association_track_signature = ()
        self._association_geometry = {}

    def _purge_expired_ghosts(self, now: float) -> None:
        for track_id in list(self.tracks.keys()):
            track = self.tracks[track_id]
            if track.ghosted_at is None:
                continue
            if track.lost_emitted and now - track.ghosted_at > self.ghost_ttl_s:
                del self.tracks[track_id]


def center_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def bbox_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
