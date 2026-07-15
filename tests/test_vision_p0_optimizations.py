import asyncio
import json
import multiprocessing
import sqlite3
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero.core.gateway import ExternalEventDeduplicator
from zero.memory.sense_store import SenseStore
from zero.vision.face_tracking import FaceTracker
from zero.vision.face_types import FaceDetection, FaceTrack
from zero.vision.frame_transport import SharedFrameReader, SharedFrameWriter
from zero.vision.metrics import StageMetrics
from zero.vision.vision_clients import GatewayEmitter, VisionClient
from zero.vision.vision_service import FrameStore
from zero.vision.vision_models import ArcFaceTRT, MobileGazeTRT


def _shared_frame_reader_process(path, stop, results):
    reader = SharedFrameReader(path)
    reads = 0
    error = None
    deadline = time.monotonic() + 3.0
    try:
        while (not stop.is_set() or reads == 0) and time.monotonic() < deadline:
            shared = reader.read()
            if shared is None:
                time.sleep(0.0005)
                continue
            expected = int(shared.frame_id.rsplit(":", 1)[1]) % 256
            if not np.all(shared.frame_bgr == expected):
                error = f"torn frame {shared.frame_id}"
                break
            reads += 1
    except Exception as exc:
        error = repr(exc)
    finally:
        reader.close()
    results.put((reads, error))


def test_shared_frame_commit_marker_and_double_buffer(tmp_path):
    path = tmp_path / "frame.mmap"
    writer = SharedFrameWriter(str(path), max_width=2, max_height=2)
    reader = SharedFrameReader(str(path))
    frame = np.full((2, 2, 3), 7, dtype=np.uint8)

    generation = writer.write(
        frame,
        frame_id="cam0:1",
        camera_id="cam0",
        timestamp=time.time(),
        monotonic_timestamp=time.monotonic(),
        committed=False,
    )
    shared = reader.read()
    assert shared is not None
    assert shared.generation == generation
    assert shared.committed is False
    assert reader.commit_status("cam0:1", generation) is False

    assert writer.mark_committed("cam0:1", generation=generation)
    assert reader.commit_status("cam0:1", generation) is True
    assert reader.read().committed is True

    for value in (8, 9):
        writer.write(
            np.full((2, 2, 3), value, dtype=np.uint8),
            frame_id=f"cam0:{value}",
            camera_id="cam0",
            timestamp=time.time(),
        )
    latest = reader.read()
    assert latest is not None
    assert latest.frame_id == "cam0:9"
    np.testing.assert_array_equal(
        latest.frame_bgr, np.full((2, 2, 3), 9, dtype=np.uint8)
    )
    assert reader.commit_status("cam0:1", generation) is None

    reader.close()
    writer.close()


def test_shared_frame_transport_has_no_cross_process_tearing_or_deadlock(tmp_path):
    path = tmp_path / "stress.mmap"
    writer = SharedFrameWriter(str(path), max_width=32, max_height=24)
    writer.write(
        np.zeros((24, 32, 3), dtype=np.uint8),
        frame_id="cam0:0",
        camera_id="cam0",
        timestamp=time.time(),
    )
    context = multiprocessing.get_context("fork")
    stop = context.Event()
    results = context.Queue()
    process = context.Process(
        target=_shared_frame_reader_process,
        args=(str(path), stop, results),
    )
    process.start()
    for sequence in range(1, 200):
        value = sequence % 256
        writer.write(
            np.full((24, 32, 3), value, dtype=np.uint8),
            frame_id=f"cam0:{sequence}",
            camera_id="cam0",
            timestamp=time.time(),
        )
        if sequence % 10 == 0:
            time.sleep(0.0005)
    stop.set()
    process.join(timeout=4.0)
    assert not process.is_alive(), "shared-frame reader deadlocked"
    reads, error = results.get(timeout=1.0)
    assert reads > 0
    assert error is None
    writer.close()


def test_vision_client_waits_for_private_commit_marker(tmp_path):
    path = tmp_path / "frame.mmap"
    writer = SharedFrameWriter(str(path), max_width=2, max_height=2)
    generation = writer.write(
        np.zeros((2, 2, 3), dtype=np.uint8),
        frame_id="cam0:pending",
        camera_id="cam0",
        timestamp=time.time(),
        monotonic_timestamp=time.monotonic(),
        committed=False,
    )

    async def exercise():
        client = VisionClient(
            "http://unused",
            shared_frame_path=str(path),
            max_frame_age_s=1.0,
        )
        snapshot = await client.latest_frame()
        assert snapshot.committed is False

        def commit():
            time.sleep(0.02)
            writer.mark_committed("cam0:pending", generation=generation)

        thread = threading.Thread(target=commit)
        thread.start()
        assert await client.wait_until_committed(snapshot, timeout_s=0.5)
        thread.join()
        await client.close()

    asyncio.run(exercise())
    writer.close()


def test_frame_store_exposes_raw_before_jpeg_but_commits_ring_first(
    tmp_path, monkeypatch
):
    path = tmp_path / "frame.mmap"
    writer = SharedFrameWriter(str(path), max_width=2, max_height=2)
    reader = SharedFrameReader(str(path))
    store = FrameStore(shared_writer=writer)
    encode_started = threading.Event()
    release_encode = threading.Event()

    def delayed_encode(*_args, **_kwargs):
        encode_started.set()
        release_encode.wait(timeout=1.0)
        return True, np.array([1, 2, 3], dtype=np.uint8)

    monkeypatch.setattr("zero.vision.vision_service.cv2.imencode", delayed_encode)
    pending = store.prepare_frame(np.zeros((2, 2, 3), dtype=np.uint8))
    result = {}

    thread = threading.Thread(
        target=lambda: result.setdefault("record", store.encode_and_commit(pending))
    )
    thread.start()
    assert encode_started.wait(timeout=1.0)

    shared = reader.read()
    assert shared is not None
    assert shared.frame_id == pending.frame_id
    assert shared.committed is False
    assert store.get(pending.frame_id) is None

    release_encode.set()
    thread.join(timeout=1.0)
    assert result["record"] is not None
    assert store.get(pending.frame_id) is result["record"]
    assert reader.commit_status(pending.frame_id, shared.generation) is True

    reader.close()
    writer.close()


def test_tracker_selects_embeddings_only_for_new_or_ambiguous_faces():
    tracker = FaceTracker(
        match_distance=0.5,
        spatial_weight=0.45,
        iou_weight=0.30,
        embedding_weight=0.25,
        min_combined_score=0.42,
    )
    left = FaceDetection(
        bbox=(0.20, 0.20, 0.40, 0.40),
        confidence=0.9,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )
    assert tracker.embedding_candidate_indices([left]) == [0]
    tracker.update([left], timestamp=1.0, frame_id="f1")

    stable = FaceDetection(bbox=(0.21, 0.20, 0.41, 0.40), confidence=0.9)
    assert tracker.embedding_candidate_indices([stable]) == []

    right = FaceDetection(
        bbox=(0.60, 0.20, 0.80, 0.40),
        confidence=0.9,
        embedding=np.array([0.0, 1.0], dtype=np.float32),
    )
    tracker.update([left, right], timestamp=2.0, frame_id="f2")
    middle = FaceDetection(bbox=(0.40, 0.20, 0.60, 0.40), confidence=0.9)
    assert tracker.embedding_candidate_indices([middle]) == [0]


def test_arcface_and_gaze_use_dynamic_batches():
    class ArcModel:
        def __init__(self):
            self.shapes = []

        def supports_input_shape(self, _name, _shape):
            return True

        def infer(self, _name, batch):
            self.shapes.append(batch.shape)
            return {
                "embedding": np.array(
                    [[1.0, 0.0], [0.0, 1.0]], dtype=np.float32
                )[: batch.shape[0]]
            }

    arcface = ArcFaceTRT.__new__(ArcFaceTRT)
    arcface.model = ArcModel()
    arcface.input_name = "input"
    arcface.input_layout = "chw"
    arcface.input_width = 112
    arcface.input_height = 112
    arcface._aligned_or_cropped_face = (
        lambda _frame, _bbox, _landmarks: np.zeros(
            (112, 112, 3), dtype=np.uint8
        )
    )
    detections = [
        FaceDetection(bbox=(0.1, 0.1, 0.3, 0.3), confidence=0.9),
        FaceDetection(bbox=(0.6, 0.1, 0.8, 0.3), confidence=0.9),
    ]
    embeddings = arcface.embed_detections(
        np.zeros((32, 32, 3), dtype=np.uint8), detections
    )
    assert arcface.model.shapes == [(2, 3, 112, 112)]
    np.testing.assert_array_equal(embeddings[0], [1.0, 0.0])
    np.testing.assert_array_equal(embeddings[1], [0.0, 1.0])

    class GazeModel:
        def __init__(self):
            self.shapes = []

        def supports_input_shape(self, _name, _shape):
            return True

        def infer(self, _name, batch):
            self.shapes.append(batch.shape)
            return {
                "gaze": np.tile(
                    np.array([[0.1, -0.1]], dtype=np.float32),
                    (batch.shape[0], 1),
                )
            }

    gaze = MobileGazeTRT.__new__(MobileGazeTRT)
    gaze.model = GazeModel()
    gaze.input_name = "input"
    gaze.input_width = 8
    gaze.input_height = 8
    gaze.input_layout = "chw"
    gaze.color_order = "rgb"
    gaze.normalize = "zero_one"
    gaze.output_mode = "yaw_pitch"
    gaze.gaze_at_camera_yaw_threshold = 0.18
    gaze.gaze_at_camera_pitch_threshold = 0.18
    gaze.crop_scale = 1.0
    tracks = [
        FaceTrack(
            track_id=f"face_{index}",
            bbox=detection.bbox,
            center=detection.center,
            confidence=detection.confidence,
            first_seen=1.0,
            last_seen=1.0,
        )
        for index, detection in enumerate(detections)
    ]
    results = gaze.estimate_tracks(
        np.zeros((32, 32, 3), dtype=np.uint8), tracks
    )
    assert gaze.model.shapes == [(2, 3, 8, 8)]
    assert set(results) == {"face_0", "face_1"}
    assert all(result["gaze_at_camera"] for result in results.values())


def test_sense_store_uses_transactional_index_and_compacts_on_close(tmp_path):
    store = SenseStore(
        tmp_path,
        modality="vision",
        compaction_interval_s=60.0,
        compaction_mutations=1000,
    )
    first = store.put_bytes(b"one", kind="face_crop", suffix=".jpg")
    second = store.put_bytes(b"two", kind="face_crop", suffix=".jpg")

    assert (tmp_path / "index.sqlite3").exists()
    assert not (tmp_path / "index.json").exists()
    with sqlite3.connect(tmp_path / "index.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 2

    concurrent_reader = SenseStore(
        tmp_path,
        modality="vision",
        compaction_interval_s=60.0,
        compaction_mutations=1000,
    )
    assert concurrent_reader.get(first.artifact_id) is not None
    assert concurrent_reader.get(second.artifact_id) is not None
    concurrent_reader.close()
    store.close()

    compacted = json.loads((tmp_path / "index.json").read_text())
    assert set(compacted["artifacts"]) == {first.artifact_id, second.artifact_id}


def test_gateway_retries_ack_timeout_with_stable_event_id(monkeypatch):
    class NoAckWebSocket:
        def __init__(self):
            self.sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        async def recv(self):
            await asyncio.sleep(10)

        async def close(self):
            return None

    class AckWebSocket:
        def __init__(self):
            self.sent = []
            self.replies = asyncio.Queue()

        async def send(self, raw):
            message = json.loads(raw)
            self.sent.append(message)
            await self.replies.put(json.dumps({
                "op": "ack",
                "request_id": message["request_id"],
                "ok": True,
            }))

        async def recv(self):
            return await self.replies.get()

        async def close(self):
            return None

    first = NoAckWebSocket()
    second = AckWebSocket()
    connections = iter([first, second])

    async def connect(_url, **_kwargs):
        return next(connections)

    monkeypatch.setattr("zero.vision.vision_clients.websockets.connect", connect)

    async def exercise():
        emitter = GatewayEmitter(
            "ws://gateway",
            ack_timeout_s=0.01,
            critical_retries=1,
            retry_backoff_s=0.0,
        )
        await emitter.emit("vision.face_lost", {"track_id": "face_001"})
        assert await emitter.flush(timeout_s=1.0)
        metrics = emitter.delivery_metrics()
        await emitter.close()
        return metrics

    metrics = asyncio.run(exercise())
    assert first.sent[0]["event"]["id"] == second.sent[0]["event"]["id"]
    assert first.sent[0]["request_id"] == second.sent[0]["request_id"]
    assert metrics["ack_timeouts"] == 1
    assert metrics["retried"] == 1
    assert metrics["sent"] == 1


def test_gateway_identity_state_changes_only_after_ack(monkeypatch):
    class WebSocket:
        def __init__(self, ack):
            self.ack = ack
            self.replies = asyncio.Queue()

        async def send(self, raw):
            message = json.loads(raw)
            if self.ack:
                await self.replies.put(json.dumps({
                    "op": "ack",
                    "request_id": message["request_id"],
                    "ok": True,
                }))

        async def recv(self):
            if not self.ack:
                await asyncio.sleep(10)
            return await self.replies.get()

        async def close(self):
            return None

    connections = iter([WebSocket(False), WebSocket(True)])

    async def connect(_url, **_kwargs):
        return next(connections)

    monkeypatch.setattr("zero.vision.vision_clients.websockets.connect", connect)

    async def exercise():
        emitter = GatewayEmitter(
            "ws://gateway",
            ack_timeout_s=0.01,
            critical_retries=0,
        )
        payload = {
            "track_id": "face_001",
            "recognized_id": "person_1",
            "recognition_status": "named",
        }
        await emitter.emit("vision.face_detected", payload)
        assert await emitter.flush(timeout_s=1.0)
        assert "face_001" not in emitter._delivered_identity_by_track
        await emitter.emit("vision.face_detected", payload)
        assert await emitter.flush(timeout_s=1.0)
        assert emitter._delivered_identity_by_track["face_001"] == (
            "person_1",
            None,
            "named",
        )
        await emitter.close()

    asyncio.run(exercise())


def test_external_event_deduplicator_is_bounded():
    deduplicator = ExternalEventDeduplicator(maxsize=2)
    deduplicator.add("one")
    deduplicator.add("two")
    assert deduplicator.contains("one")
    deduplicator.add("three")
    assert deduplicator.contains("one")
    assert not deduplicator.contains("two")
    assert deduplicator.contains("three")


def test_stage_metrics_reports_percentiles_without_touching_events():
    metrics = StageMetrics("test", sample_limit=16)
    for value in (1.0, 2.0, 3.0, 4.0):
        metrics.observe_ms("stage", value)
    metrics.increment("frames", 2)
    snapshot = metrics.snapshot()
    assert snapshot["counters"]["frames"] == 2
    assert snapshot["timings"]["stage"]["p50_ms"] == 2.0
    assert snapshot["timings"]["stage"]["p95_ms"] == 4.0
