import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero.vision.face_recognition import KnownFaceDB
from zero.vision.face_tracking import FaceTracker
from zero.vision.face_types import FaceDetection
from zero.vision.frame_transport import SharedFrameReader, SharedFrameWriter
from zero.vision.vision_clients import GatewayEmitter, VisionClient, jpeg_dimensions
from zero.vision.vision_models import ArcFaceTRT, MobileGazeTRT, RetinaFaceTRT
from zero.vision.vision_service import CameraCapture, FrameStore, gstreamer_pipeline
from zero.vision.vision_worker import FaceCropWriter
import zero.vision.vision_models as vision_models


def test_retinaface_decodes_only_confident_priors(monkeypatch):
    detector = RetinaFaceTRT.__new__(RetinaFaceTRT)
    detector.confidence_threshold = 0.6
    detector.nms_threshold = 0.4
    detector.priors = np.array(
        [
            [0.5, 0.5, 0.2, 0.2],
            [0.2, 0.2, 0.1, 0.1],
            [0.8, 0.8, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    outputs = {
        "loc": np.zeros((1, 3, 4), dtype=np.float32),
        "conf": np.array(
            [[[0.1, 0.9], [0.9, 0.1], [0.8, 0.2]]], dtype=np.float32
        ),
        "landmarks": np.zeros((1, 3, 10), dtype=np.float32),
    }

    exp_batch_sizes = []
    original_exp = np.exp

    def tracked_exp(values):
        exp_batch_sizes.append(values.shape[0])
        return original_exp(values)

    monkeypatch.setattr(vision_models.np, "exp", tracked_exp)
    detections = detector._postprocess_retinaface(outputs, {})

    assert len(detections) == 1
    assert exp_batch_sizes == [1]


def test_model_preprocessing_matches_previous_normalization():
    arcface = ArcFaceTRT.__new__(ArcFaceTRT)
    arcface.model = object()
    arcface.input_name = "input"
    arcface.input_layout = "chw"
    arcface.input_width = 1
    arcface.input_height = 1
    face = np.array([[[0, 127, 255]]], dtype=np.uint8)

    tensor = arcface._preprocess(face)
    expected = np.array(
        [[[(255.0 - 127.5) / 128.0]], [[(127.0 - 127.5) / 128.0]], [[(0.0 - 127.5) / 128.0]]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(tensor[0], expected, rtol=0, atol=1e-6)

    gaze = MobileGazeTRT.__new__(MobileGazeTRT)
    gaze.model = object()
    gaze.input_name = "input"
    gaze.input_layout = "chw"
    gaze.input_width = 1
    gaze.input_height = 1
    gaze.color_order = "rgb"
    gaze.normalize = "imagenet"
    gaze_tensor = gaze._preprocess(face)
    rgb = np.array([255.0, 127.0, 0.0], dtype=np.float32) / 255.0
    gaze_expected = (
        rgb - np.asarray(gaze.IMAGENET_MEAN, dtype=np.float32)
    ) / np.asarray(gaze.IMAGENET_STD, dtype=np.float32)
    np.testing.assert_allclose(
        gaze_tensor[0, :, 0, 0], gaze_expected, rtol=0, atol=1e-6
    )


def test_shared_reader_skips_generation_and_reuses_destination(tmp_path):
    path = tmp_path / "frames.mmap"
    writer = SharedFrameWriter(str(path), max_width=2, max_height=2)
    reader = SharedFrameReader(str(path))
    first_generation = writer.write(
        np.full((2, 2, 3), 1, dtype=np.uint8),
        frame_id="cam0:1",
        camera_id="cam0",
        timestamp=time.time(),
    )
    first = reader.read(reuse_buffer=True)
    assert first is not None
    assert reader.read(after_generation=first_generation, reuse_buffer=True) is None

    second_generation = writer.write(
        np.full((2, 2, 3), 2, dtype=np.uint8),
        frame_id="cam0:2",
        camera_id="cam0",
        timestamp=time.time(),
    )
    second = reader.read(
        after_generation=first_generation,
        reuse_buffer=True,
    )
    assert second is not None
    assert second.generation == second_generation
    assert np.shares_memory(first.frame_bgr, second.frame_bgr)
    assert np.all(second.frame_bgr == 2)

    reader.close()
    writer.close()


def test_pipeline_rate_limit_precedes_bgr_conversion():
    pipeline = gstreamer_pipeline(
        framerate=30,
        output_framerate=10,
    )
    assert "videorate drop-only=true" in pipeline
    assert "framerate=(fraction)10/1" in pipeline
    assert pipeline.index("videorate") < pipeline.index("videoconvert")


def test_encoder_queue_replaces_pending_frame():
    store = FrameStore()
    capture = CameraCapture(
        store=store,
        pipeline="unused",
        encoder_queue_size=2,
    )
    capture.running = True
    first = store.prepare_frame(np.zeros((2, 2, 3), dtype=np.uint8))
    second = store.prepare_frame(np.ones((2, 2, 3), dtype=np.uint8))
    capture.encoder_queue.put_nowait(first)

    capture._submit_latest(second)

    queued = capture.encoder_queue.get_nowait()
    capture.encoder_queue.task_done()
    assert queued is second
    assert capture.metrics.snapshot()["counters"]["encoder_frames_replaced"] == 1


def test_jpeg_prompt_frame_avoids_pixel_decode():
    image = np.zeros((7, 11, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    jpeg = encoded.tobytes()
    assert jpeg_dimensions(jpeg) == (11, 7)

    def handler(_request):
        return httpx.Response(
            200,
            content=jpeg,
            headers={
                "X-Frame-Id": "cam0:1",
                "X-Camera-Id": "cam0",
                "X-Timestamp": str(time.time()),
            },
        )

    async def exercise():
        client = VisionClient("http://vision")
        await client.client.aclose()
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        frame = await client.latest_prompt_frame()
        await client.close()
        return frame

    frame = asyncio.run(exercise())
    assert frame.width == 11
    assert frame.height == 7
    assert frame.jpeg == jpeg
    assert not hasattr(frame, "frame_bgr")


def test_face_crop_writer_reports_only_durable_results():
    class Store:
        def __init__(self):
            self.calls = []

        def put_face_crop_jpeg(self, jpeg, **metadata):
            self.calls.append((jpeg, metadata))
            return SimpleNamespace(artifact_id="vision_face_crop_1")

    async def exercise():
        store = Store()
        writer = FaceCropWriter(store, queue_size=1)
        assert writer.submit(
            track_id="face_001",
            jpeg=b"jpeg",
            metadata={"frame_id": "cam0:1"},
        )
        await writer.close()
        return store, writer.take_completed("face_001")

    store, result = asyncio.run(exercise())
    assert len(store.calls) == 1
    assert result is not None
    assert result.artifact_id == "vision_face_crop_1"
    assert result.error is None


def test_known_face_lookup_cache_invalidates_and_updates_are_coalesced(tmp_path):
    db = KnownFaceDB(tmp_path / "known.json", save_debounce_s=0.02)
    people = db.people()
    people["person_a"] = {
        "person_id": "person_a",
        "centroid": [1.0, 0.0],
        "sample_count": 1,
        "seen_count": 1,
    }
    db.save()

    person_id, _, initial_score = db.find_best(
        np.array([1.0, 0.0], dtype=np.float32)
    )
    assert person_id == "person_a"
    assert initial_score == 1.0

    writes = []
    write_snapshot = db._write_snapshot

    def tracked_write(snapshot):
        writes.append(snapshot)
        write_snapshot(snapshot)

    db._write_snapshot = tracked_write
    for _ in range(5):
        db.update_seen(
            "person_a",
            np.array([0.0, 1.0], dtype=np.float32),
        )
    db.flush(timeout_s=1.0)

    _, _, updated_score = db.find_best(
        np.array([1.0, 0.0], dtype=np.float32)
    )
    assert updated_score < initial_score
    assert len(writes) == 1
    db.close()


def test_tracker_reuses_candidate_geometry_during_update():
    tracker = FaceTracker(
        match_distance=0.5,
        spatial_weight=0.45,
        iou_weight=0.30,
        embedding_weight=0.25,
        min_combined_score=0.42,
    )
    initial = FaceDetection(
        bbox=(0.2, 0.2, 0.4, 0.4),
        confidence=0.9,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )
    tracker.update([initial], timestamp=1.0, frame_id="f1")

    calls = 0
    pair_geometry = tracker._pair_geometry

    def counted_geometry(track, detection):
        nonlocal calls
        calls += 1
        return pair_geometry(track, detection)

    tracker._pair_geometry = counted_geometry
    current = [
        FaceDetection(
            bbox=(0.21, 0.2, 0.41, 0.4),
            confidence=0.9,
        )
    ]
    tracker.embedding_candidate_indices(current)
    assert calls == 1
    tracker.update(current, timestamp=2.0, frame_id="f2")
    assert calls == 1


def test_gateway_emitter_uses_async_queue_without_to_thread(monkeypatch):
    class WebSocket:
        def __init__(self):
            self.replies = asyncio.Queue()
            self.sent = []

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

    websocket = WebSocket()

    async def connect(_url, **_kwargs):
        return websocket

    async def forbidden_to_thread(*_args, **_kwargs):
        raise AssertionError("GatewayEmitter must not use asyncio.to_thread")

    monkeypatch.setattr(
        "zero.vision.vision_clients.websockets.connect",
        connect,
    )
    monkeypatch.setattr(asyncio, "to_thread", forbidden_to_thread)

    async def exercise():
        emitter = GatewayEmitter("ws://gateway")
        await emitter.emit(
            "vision.face_detected",
            {"track_id": "face_001", "sequence": 1},
        )
        assert await emitter.flush(timeout_s=1.0)
        await emitter.close()

    asyncio.run(exercise())
    assert len(websocket.sent) == 1


def test_gateway_identity_state_expires_and_clears_on_terminal_lost():
    emitter = GatewayEmitter(
        "ws://gateway",
        identity_state_ttl_s=1.0,
    )
    emitter._delivered_identity_by_track["face_old"] = (
        "person_old",
        None,
        "named",
    )
    emitter._identity_touched_at_by_track["face_old"] = time.monotonic() - 2.0
    emitter.delivery_metrics()
    assert "face_old" not in emitter._delivered_identity_by_track

    emitter._delivered_identity_by_track["face_001"] = (
        "person_1",
        None,
        "named",
    )
    emitter._identity_touched_at_by_track["face_001"] = time.monotonic()
    item = SimpleNamespace(
        event_type="vision.face_lost",
        payload={"track_id": "face_001"},
    )
    emitter._finalize_terminal_failure(item)
    assert "face_001" not in emitter._delivered_identity_by_track


def test_worker_service_has_no_redundant_unknown_crop_flag():
    service = (
        Path(__file__).resolve().parents[1]
        / "services"
        / "zero-vision-worker.service"
    ).read_text()
    assert "--save-face-crops" in service
    assert "--save-unknown-faces" not in service


def test_known_face_close_forces_pending_debounced_write(tmp_path):
    path = tmp_path / "known-close.json"
    db = KnownFaceDB(path, save_debounce_s=60.0)
    db.people()["person_a"] = {
        "person_id": "person_a",
        "centroid": [1.0, 0.0],
        "sample_count": 1,
        "seen_count": 1,
    }
    db.save()

    db.update_seen(
        "person_a",
        np.array([0.0, 1.0], dtype=np.float32),
    )
    db.close()

    persisted = json.loads(path.read_text())
    assert persisted["people"]["person_a"]["seen_count"] == 2
    assert not db._save_thread.is_alive()
