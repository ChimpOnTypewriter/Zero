#!/usr/bin/env python3
"""
vision_worker.py

Slim orchestration layer for Zero's vision stack.
"""

from __future__ import annotations

import argparse
import asyncio
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from .vision_clients import GatewayEmitter, VisionClient
from .vision_models import RetinaFaceTRT, ArcFaceTRT, MobileGazeTRT
from .face_tracking import FaceTracker
from .face_recognition import FaceRecognizer, KnownFaceDB
from .frame_transport import DEFAULT_SHARED_FRAME_PATH
from ..config import get, path
from .metrics import StageMetrics

from ..core.event_types import VISION_FACE_DETECTED, VISION_FACE_LOST
from ..memory.sense_store import VisionSenseStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _encode_face_crop_jpeg(
    frame_bgr,
    bbox: tuple[float, float, float, float],
) -> bytes | None:
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    px1 = max(0, min(width, int(x1 * width)))
    py1 = max(0, min(height, int(y1 * height)))
    px2 = max(0, min(width, int(x2 * width + 0.999)))
    py2 = max(0, min(height, int(y2 * height + 0.999)))

    if px2 <= px1 or py2 <= py1:
        return None

    crop = frame_bgr[py1:py2, px1:px2]
    if crop.size == 0:
        return None

    ok, encoded = cv2.imencode(".jpg", crop)
    if not ok:
        return None
    return encoded.tobytes()


@dataclass(slots=True)
class _FaceCropJob:
    track_id: str
    jpeg: bytes
    metadata: dict[str, Any]


@dataclass(slots=True)
class _FaceCropResult:
    track_id: str
    artifact_id: str | None = None
    error: str | None = None
    duration_ms: float = 0.0


class FaceCropWriter:
    """Bounded single-writer queue for durable face-crop persistence."""

    def __init__(self, store: VisionSenseStore, *, queue_size: int = 16):
        self.store = store
        self._jobs: queue.Queue[_FaceCropJob | None] = queue.Queue(
            maxsize=max(1, queue_size)
        )
        self._results: queue.SimpleQueue[_FaceCropResult] = queue.SimpleQueue()
        self._completed: dict[str, list[_FaceCropResult]] = {}
        self._state_lock = threading.Lock()
        self._pending_tracks: set[str] = set()
        self._discard_results: set[str] = set()
        self._thread = threading.Thread(
            target=self._run,
            name="vision-face-crop-writer",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        *,
        track_id: str,
        jpeg: bytes,
        metadata: dict[str, Any],
    ) -> bool:
        with self._state_lock:
            if track_id in self._pending_tracks:
                return False
            self._pending_tracks.add(track_id)
        try:
            self._jobs.put_nowait(_FaceCropJob(track_id, jpeg, metadata))
            return True
        except queue.Full:
            with self._state_lock:
                self._pending_tracks.discard(track_id)
            return False

    def take_completed(self, track_id: str) -> _FaceCropResult | None:
        self._drain_results()
        results = self._completed.get(track_id)
        if not results:
            return None
        result = results.pop(0)
        if not results:
            self._completed.pop(track_id, None)
        return result

    def discard_track(self, track_id: str) -> None:
        self._drain_results()
        self._completed.pop(track_id, None)
        with self._state_lock:
            if track_id in self._pending_tracks:
                self._discard_results.add(track_id)

    async def close(self) -> None:
        await asyncio.to_thread(self._jobs.join)
        self._jobs.put_nowait(None)
        await asyncio.to_thread(self._thread.join, 5.0)

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            try:
                if job is None:
                    return
                started = time.perf_counter()
                try:
                    artifact = self.store.put_face_crop_jpeg(
                        job.jpeg,
                        **job.metadata,
                    )
                    result = _FaceCropResult(
                        track_id=job.track_id,
                        artifact_id=artifact.artifact_id,
                        duration_ms=(time.perf_counter() - started) * 1000.0,
                    )
                except Exception as exc:
                    result = _FaceCropResult(
                        track_id=job.track_id,
                        error=repr(exc),
                        duration_ms=(time.perf_counter() - started) * 1000.0,
                    )

                with self._state_lock:
                    self._pending_tracks.discard(job.track_id)
                    discard = job.track_id in self._discard_results
                    self._discard_results.discard(job.track_id)
                if not discard:
                    self._results.put(result)
            finally:
                self._jobs.task_done()

    def _drain_results(self) -> None:
        while True:
            try:
                result = self._results.get_nowait()
            except queue.Empty:
                return
            self._completed.setdefault(result.track_id, []).append(result)


async def face_worker_loop(
    *,
    vision: VisionClient,
    detector: RetinaFaceTRT,
    tracker: FaceTracker,
    emitter: GatewayEmitter,
    recognizer: FaceRecognizer | None = None,
    gaze: MobileGazeTRT | None = None,
    gaze_min_track_hits: int = 3,
    gaze_interval_s: float = 0.15,
    fps: float = 10.0,
    skip_duplicate_frames: bool = True,
    sense_store: VisionSenseStore | None = None,
    crop_writer: FaceCropWriter | None = None,
    save_face_crops: bool = False,
    save_unknown_faces: bool = False,
    save_face_crops_every_s: float = 0.0,
    frame_commit_timeout_s: float = 1.0,
    metrics_log_interval_s: float = 30.0,
) -> None:
    interval = 1.0 / max(0.1, fps)
    last_frame_key: tuple[str | None, float | None] | None = None
    last_transport_generation: int | None = None
    last_gaze_checked_by_track: dict[str, float] = {}
    last_identity_by_track: dict[str, tuple[str | None, str | None]] = {}
    last_crop_saved_by_track: dict[str, float] = {}
    crop_retry_tracks: set[str] = set()
    metrics = StageMetrics("vision_worker")

    while True:
        started = time.monotonic()

        try:
            fetch_started = time.perf_counter()
            if (
                getattr(vision, "shared_reader", None) is not None
                and hasattr(vision, "latest_frame_if_new")
            ):
                snapshot = await vision.latest_frame_if_new(
                    last_transport_generation
                )
                if snapshot is None:
                    await asyncio.sleep(interval)
                    continue
            else:
                snapshot = await vision.latest_frame()
            metrics.observe_ms(
                "frame_fetch", (time.perf_counter() - fetch_started) * 1000.0
            )
            if snapshot.transport_generation is not None:
                last_transport_generation = snapshot.transport_generation
            frame_key = (snapshot.frame_id, snapshot.timestamp)

            if (
                skip_duplicate_frames
                and snapshot.frame_id
                and frame_key == last_frame_key
            ):
                await asyncio.sleep(interval)
                continue

            last_frame_key = frame_key

            with metrics.timer("face_detect"):
                detections = detector.detect(snapshot.frame_bgr)
            metrics.gauge("detections", len(detections))

            if recognizer is not None:
                candidate_indices = tracker.embedding_candidate_indices(detections)
                metrics.gauge(
                    "tracking_embedding_candidates", len(candidate_indices)
                )
                with metrics.timer("tracking_embeddings"):
                    recognizer.embed_detections_for_tracking(
                        snapshot.frame_bgr,
                        detections,
                        candidate_indices=candidate_indices,
                    )

            if not await vision.wait_until_committed(
                snapshot, timeout_s=frame_commit_timeout_s
            ):
                metrics.increment("uncommitted_frames_discarded")
                continue

            observation_timestamp = (
                snapshot.timestamp if snapshot.timestamp is not None else time.time()
            )
            internal_now = time.monotonic()
            with metrics.timer("tracking"):
                active_tracks, lost_tracks = tracker.update(
                    detections,
                    timestamp=observation_timestamp,
                    monotonic_timestamp=internal_now,
                    frame_id=snapshot.frame_id,
                )

            if recognizer is not None:
                with metrics.timer("recognition"):
                    recognizer.process_tracks(
                        snapshot.frame_bgr,
                        active_tracks,
                    )

            if gaze is not None:
                now = time.monotonic()
                due_tracks = []
                for track in active_tracks:
                    if track.hits < gaze_min_track_hits:
                        continue

                    last_checked = last_gaze_checked_by_track.get(track.track_id, 0.0)
                    if now - last_checked < gaze_interval_s:
                        continue

                    last_gaze_checked_by_track[track.track_id] = now
                    due_tracks.append(track)

                with metrics.timer("gaze"):
                    gaze_results = gaze.estimate_tracks(
                        snapshot.frame_bgr, due_tracks
                    )
                metrics.gauge("gaze_batch_size", len(due_tracks))
                for track in due_tracks:
                    gaze_result = gaze_results.get(track.track_id)
                    if gaze_result is None:
                        continue

                    track.gaze_vector = gaze_result.get("gaze_vector")
                    track.gaze_yaw = gaze_result.get("gaze_yaw")
                    track.gaze_pitch = gaze_result.get("gaze_pitch")
                    track.gaze_at_camera = gaze_result.get("gaze_at_camera")
                    track.gaze_confidence = gaze_result.get("gaze_confidence")
                    track.gaze_raw = gaze_result.get("raw")

            for track in active_tracks:
                payload = track.payload(
                    frame_id=snapshot.frame_id,
                    camera_id=snapshot.camera_id,
                )
                retry_crop = track.track_id in crop_retry_tracks
                if crop_writer is not None:
                    completed_crop = crop_writer.take_completed(track.track_id)
                    if completed_crop is not None:
                        metrics.observe_ms(
                            "face_crop_store", completed_crop.duration_ms
                        )
                        if completed_crop.artifact_id is not None:
                            payload["face_crop_artifact_id"] = (
                                completed_crop.artifact_id
                            )
                            crop_retry_tracks.discard(track.track_id)
                            retry_crop = False
                        elif completed_crop.error is not None:
                            crop_retry_tracks.add(track.track_id)
                            retry_crop = True
                            print(
                                "[vision_worker] failed to save face crop "
                                f"track={track.track_id}: {completed_crop.error}"
                            )

                identity = (track.recognized_id, track.recognized_name)
                first_emission = track.track_id not in last_identity_by_track
                identity_changed = (
                    not first_emission
                    and last_identity_by_track[track.track_id] != identity
                )
                is_unknown = not track.recognized_id and not track.recognized_name
                now = time.monotonic()
                periodic_save_due = (
                    save_face_crops_every_s > 0
                    and now - last_crop_saved_by_track.get(track.track_id, 0.0)
                    >= save_face_crops_every_s
                )
                should_save_crop = sense_store is not None and (
                    (
                        save_face_crops
                        and (
                            first_emission
                            or identity_changed
                            or periodic_save_due
                            or retry_crop
                        )
                    )
                    or (
                        save_unknown_faces
                        and is_unknown
                        and (
                            first_emission
                            or identity_changed
                            or periodic_save_due
                            or retry_crop
                        )
                    )
                )

                if should_save_crop:
                    try:
                        with metrics.timer("face_crop_encode"):
                            jpeg = _encode_face_crop_jpeg(
                                snapshot.frame_bgr,
                                track.bbox,
                            )
                        if jpeg is not None:
                            crop_metadata = {
                                "track_id": track.track_id,
                                "frame_id": snapshot.frame_id,
                                "camera_id": snapshot.camera_id,
                                "bbox": track.bbox,
                                "recognized_id": track.recognized_id,
                                "recognized_name": track.recognized_name,
                                "gaze_at_camera": track.gaze_at_camera,
                                "gaze_confidence": track.gaze_confidence,
                            }
                            if crop_writer is not None:
                                if crop_writer.submit(
                                    track_id=track.track_id,
                                    jpeg=jpeg,
                                    metadata=crop_metadata,
                                ):
                                    last_crop_saved_by_track[track.track_id] = now
                                    crop_retry_tracks.discard(track.track_id)
                                else:
                                    crop_retry_tracks.add(track.track_id)
                                    metrics.increment("face_crop_queue_full")
                            else:
                                with metrics.timer("face_crop_store"):
                                    artifact = sense_store.put_face_crop_jpeg(
                                        jpeg,
                                        **crop_metadata,
                                    )
                                payload["face_crop_artifact_id"] = artifact.artifact_id
                                last_crop_saved_by_track[track.track_id] = now
                                crop_retry_tracks.discard(track.track_id)
                    except Exception as exc:
                        crop_retry_tracks.add(track.track_id)
                        print(
                            "[vision_worker] failed to save face crop "
                            f"track={track.track_id}: {exc!r}"
                        )

                last_identity_by_track[track.track_id] = identity
                with metrics.timer("event_enqueue"):
                    await emitter.emit(
                        VISION_FACE_DETECTED,
                        payload,
                        priority=0.7,
                    )

            for track in lost_tracks:
                last_gaze_checked_by_track.pop(track.track_id, None)
                last_identity_by_track.pop(track.track_id, None)
                last_crop_saved_by_track.pop(track.track_id, None)
                crop_retry_tracks.discard(track.track_id)
                if crop_writer is not None:
                    crop_writer.discard_track(track.track_id)
                with metrics.timer("event_enqueue"):
                    await emitter.emit(
                        VISION_FACE_LOST,
                        track.lost_payload(
                            frame_id=snapshot.frame_id,
                            camera_id=snapshot.camera_id,
                        ),
                        priority=0.6,
                    )

        except Exception as exc:
            metrics.increment("loop_errors")
            print(f"[vision_worker] error: {exc!r}")

        metrics.observe_ms("loop", (time.monotonic() - started) * 1000.0)
        metrics.gauge("event_queue_depth", emitter.delivery_metrics()["queue_depth"])
        metrics.maybe_log(metrics_log_interval_s)
        vision.metrics.maybe_log(metrics_log_interval_s)
        emitter.stage_metrics.maybe_log(metrics_log_interval_s)
        elapsed = time.monotonic() - started
        await asyncio.sleep(max(0.0, interval - elapsed))


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--vision-url", default=get("services.vision.base_url"))
    parser.add_argument("--shared-frame-path", default=DEFAULT_SHARED_FRAME_PATH)
    parser.add_argument("--no-shared-frame", action="store_true", default=not get("vision_transport.enabled"))
    parser.add_argument("--max-frame-age", type=float, default=get("vision_transport.max_frame_age_s"))
    parser.add_argument("--gateway", default=get("services.gateway.ws_url"))

    parser.add_argument("--engine", default=path("models.vision.detector_engine"))
    parser.add_argument("--input-name", default=get("models.vision.detector_input"))

    parser.add_argument("--input-width", type=int, default=get("vision_inference.input_width"))
    parser.add_argument("--input-height", type=int, default=get("vision_inference.input_height"))

    parser.add_argument("--fps", type=float, default=get("vision_inference.fps"))
    parser.add_argument("--frame-commit-timeout", type=float, default=get("vision_transport.commit_timeout_s"))
    parser.add_argument("--metrics-log-interval", type=float, default=30.0)
    parser.add_argument("--confidence", type=float, default=get("vision_inference.confidence"))
    parser.add_argument("--nms", type=float, default=get("vision_inference.nms"))

    parser.add_argument("--match-distance", type=float, default=get("vision_inference.match_distance"))
    parser.add_argument("--max-missing-frames", type=int, default=get("vision_inference.max_missing_frames"))
    parser.add_argument("--min-hits-to-emit", type=int, default=get("vision_inference.min_hits_to_emit"))

    parser.add_argument("--iou-match-threshold", type=float, default=get("vision_inference.iou_match_threshold"))
    parser.add_argument("--embedding-match-threshold", type=float, default=get("vision_inference.embedding_match_threshold"))
    parser.add_argument("--ghost-ttl", type=float, default=get("vision_inference.ghost_ttl_s"))

    parser.add_argument("--spatial-weight", type=float, default=get("vision_inference.spatial_weight"))
    parser.add_argument("--iou-weight", type=float, default=get("vision_inference.iou_weight"))
    parser.add_argument("--embedding-weight", type=float, default=get("vision_inference.embedding_weight"))
    parser.add_argument("--min-combined-score", type=float, default=get("vision_inference.min_combined_score"))

    parser.add_argument("--arcface-engine", default=path("models.vision.arcface_engine"))
    parser.add_argument("--arcface-input-name", default=get("models.vision.arcface_input"))
    parser.add_argument("--arcface-layout", choices=["nhwc", "chw"], default="chw")

    parser.add_argument("--known-faces", default=path("paths.known_faces"))

    parser.add_argument("--gaze-engine", default=path("models.vision.gaze_engine"))
    parser.add_argument("--gaze-input-name", default=get("models.vision.gaze_input"))
    parser.add_argument("--gaze-input-width", type=int, default=get("vision_inference.gaze_input_width"))
    parser.add_argument("--gaze-input-height", type=int, default=get("vision_inference.gaze_input_height"))
    parser.add_argument("--gaze-layout", choices=["nhwc", "chw"], default="chw")
    parser.add_argument("--gaze-color-order", choices=["rgb", "bgr"], default="rgb")
    parser.add_argument(
        "--gaze-normalize",
        choices=["imagenet", "zero_one", "minus_one_one", "none"],
        default="imagenet",
    )
    parser.add_argument(
        "--gaze-output-mode", choices=["auto", "yaw_pitch", "vector"], default="auto"
    )
    parser.add_argument("--gaze-at-camera-yaw-threshold", type=float, default=get("vision_inference.gaze_yaw_threshold"))
    parser.add_argument("--gaze-at-camera-pitch-threshold", type=float, default=get("vision_inference.gaze_pitch_threshold"))
    parser.add_argument("--gaze-crop-scale", type=float, default=1.25)
    parser.add_argument("--gaze-min-track-hits", type=int, default=3)
    parser.add_argument("--gaze-interval", type=float, default=get("vision_inference.gaze_interval_s"))

    parser.add_argument("--recognition-threshold", type=float, default=get("vision_inference.recognition_threshold"))
    parser.add_argument("--auto-enroll-max-similarity", type=float, default=0.3)

    parser.add_argument("--recognition-min-track-hits", type=int, default=3)
    parser.add_argument("--recognition-min-face-size", type=float, default=0.015)
    parser.add_argument("--recognition-min-face-confidence", type=float, default=0.75)

    parser.add_argument("--recognition-interval", type=float, default=get("vision_inference.recognition_interval_s"))

    parser.add_argument("--enroll-samples", type=int, default=get("vision_inference.enroll_samples"))
    parser.add_argument("--enrollment-consistency", type=float, default=get("vision_inference.enrollment_consistency"))
    parser.add_argument("--recognition-hysteresis-hits", type=int, default=2)

    parser.add_argument("--recognition-buffer-ttl", type=float, default=8.0)

    parser.add_argument("--no-auto-enroll", action="store_true", default=True)

    parser.add_argument("--sense-store-root", default=path("paths.sense_root"))
    parser.add_argument("--enable-sense-store", action="store_true", default=True)
    parser.add_argument("--sense-store-ttl-s", type=float, default=600.0)
    parser.add_argument("--save-face-crops", action="store_true", default=get("vision_inference.save_face_crops"))
    parser.add_argument("--save-unknown-faces", action="store_true", default=get("vision_inference.save_unknown_faces"))
    parser.add_argument(
        "--save-face-crops-every-s",
        type=float,
        default=0.0,
        help="debug: save at most one crop per track every N seconds",
    )

    return parser.parse_args()


async def main_async():
    args = parse_args()

    vision = VisionClient(
        args.vision_url,
        shared_frame_path=None if args.no_shared_frame else args.shared_frame_path,
        max_frame_age_s=args.max_frame_age,
    )

    emitter = GatewayEmitter(
        args.gateway,
        source="vision_worker",
    )

    detector = RetinaFaceTRT(
        engine_path=args.engine,
        input_name=args.input_name,
        input_width=args.input_width,
        input_height=args.input_height,
        confidence_threshold=args.confidence,
        nms_threshold=args.nms,
    )

    tracker = FaceTracker(
        match_distance=args.match_distance,
        max_missing_frames=args.max_missing_frames,
        min_hits_to_emit=args.min_hits_to_emit,
        iou_match_threshold=args.iou_match_threshold,
        embedding_match_threshold=args.embedding_match_threshold,
        ghost_ttl_s=args.ghost_ttl,
        spatial_weight=args.spatial_weight,
        iou_weight=args.iou_weight,
        embedding_weight=args.embedding_weight,
        min_combined_score=args.min_combined_score,
    )

    recognizer = None

    if args.arcface_engine:
        if not args.arcface_input_name:
            raise ValueError(
                "--arcface-input-name is required when --arcface-engine is set"
            )

        arcface = ArcFaceTRT(
            engine_path=args.arcface_engine,
            input_name=args.arcface_input_name,
            input_layout=args.arcface_layout,
        )

        known_faces = KnownFaceDB(args.known_faces)

        print(f"[vision_worker] loaded {known_faces.count()} known faces")

        recognizer = FaceRecognizer(
            arcface=arcface,
            db=known_faces,
            recognition_threshold=args.recognition_threshold,
            auto_enroll_max_similarity=args.auto_enroll_max_similarity,
            min_track_hits=args.recognition_min_track_hits,
            min_face_size=args.recognition_min_face_size,
            min_face_confidence=args.recognition_min_face_confidence,
            recognition_interval_s=args.recognition_interval,
            enroll_samples=args.enroll_samples,
            enrollment_consistency=args.enrollment_consistency,
            hysteresis_hits=args.recognition_hysteresis_hits,
            auto_enroll=not args.no_auto_enroll,
            buffer_ttl_s=args.recognition_buffer_ttl,
        )

    gaze = None

    if args.gaze_engine:
        if not args.gaze_input_name:
            raise ValueError("--gaze-input-name is required when --gaze-engine is set")

        gaze = MobileGazeTRT(
            engine_path=args.gaze_engine,
            input_name=args.gaze_input_name,
            input_width=args.gaze_input_width,
            input_height=args.gaze_input_height,
            input_layout=args.gaze_layout,
            color_order=args.gaze_color_order,
            normalize=args.gaze_normalize,
            output_mode=args.gaze_output_mode,
            gaze_at_camera_yaw_threshold=args.gaze_at_camera_yaw_threshold,
            gaze_at_camera_pitch_threshold=args.gaze_at_camera_pitch_threshold,
            crop_scale=args.gaze_crop_scale,
        )

        print("[vision_worker] loaded gaze model")

    sense_store = None
    if args.enable_sense_store:
        try:
            sense_store = VisionSenseStore(
                args.sense_store_root,
                default_ttl_s=args.sense_store_ttl_s,
            )
        except Exception as exc:
            print(f"[vision_worker] failed to initialize sense store: {exc!r}")

    crop_writer = (
        FaceCropWriter(sense_store)
        if (
            sense_store is not None
            and (args.save_face_crops or args.save_unknown_faces)
        )
        else None
    )

    try:
        await face_worker_loop(
            vision=vision,
            detector=detector,
            tracker=tracker,
            emitter=emitter,
            recognizer=recognizer,
            gaze=gaze,
            gaze_min_track_hits=args.gaze_min_track_hits,
            gaze_interval_s=args.gaze_interval,
            fps=args.fps,
            sense_store=sense_store,
            crop_writer=crop_writer,
            save_face_crops=args.save_face_crops,
            save_unknown_faces=args.save_unknown_faces,
            save_face_crops_every_s=args.save_face_crops_every_s,
            frame_commit_timeout_s=args.frame_commit_timeout,
            metrics_log_interval_s=args.metrics_log_interval,
        )
    finally:
        await vision.close()
        await emitter.close()
        if crop_writer is not None:
            await crop_writer.close()
        if recognizer is not None:
            recognizer.db.close()
        if sense_store is not None:
            sense_store.close()


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
