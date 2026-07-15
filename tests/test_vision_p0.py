import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero.core.event_bus import Event
from zero.perception.perception import update_face_from_event
from zero.perception.perception_state import PerceptionState
from zero.vision.face_tracking import FaceTracker
from zero.vision.face_types import FaceDetection
from zero.vision.frame_transport import SharedFrameReader, SharedFrameWriter
from zero.vision.vision_clients import GatewayEmitter
from zero.vision.vision_service import CameraCapture, FrameStore


def test_shared_frame_round_trip(tmp_path):
    path = tmp_path / "frame.mmap"
    writer = SharedFrameWriter(str(path), max_width=4, max_height=3)
    reader = SharedFrameReader(str(path))
    frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)

    writer.write(
        frame,
        frame_id="cam0:00000001",
        camera_id="cam0",
        timestamp=123.5,
    )
    shared = reader.read()

    assert shared is not None
    assert shared.frame_id == "cam0:00000001"
    assert shared.camera_id == "cam0"
    assert shared.timestamp == 123.5
    np.testing.assert_array_equal(shared.frame_bgr, frame)

    reader.close()
    writer.close()
    assert not path.exists()


def test_tracker_emits_lost_before_purging_at_low_frame_rate():
    tracker = FaceTracker(max_missing_frames=2, ghost_ttl_s=0.5)
    detection = FaceDetection(bbox=(0.2, 0.2, 0.4, 0.4), confidence=0.9)

    active, lost = tracker.update([detection], timestamp=0.0, frame_id="f0")
    assert len(active) == 1
    assert lost == []

    for timestamp in (1.0, 2.0):
        _, lost = tracker.update([], timestamp=timestamp, frame_id=f"f{timestamp}")
        assert lost == []
        assert tracker.tracks

    _, lost = tracker.update([], timestamp=3.0, frame_id="f3")
    assert [track.track_id for track in lost] == [active[0].track_id]
    assert tracker.tracks

    tracker.update([], timestamp=3.4, frame_id="f4")
    assert tracker.tracks
    tracker.update([], timestamp=3.6, frame_id="f5")
    assert tracker.tracks == {}


def test_perception_propagates_gaze_and_clears_stale_identity():
    state = PerceptionState()
    update_face_from_event(
        state,
        Event(
            type="vision.face_detected",
            source="test",
            payload={
                "track_id": "face_001",
                "center": [0.5, 0.5],
                "recognized_id": "person_1",
                "recognized_name": "Ada",
                "recognition_confidence": 0.9,
            },
        ),
    )

    update_face_from_event(
        state,
        Event(
            type="vision.face_detected",
            source="test",
            payload={
                "track_id": "face_001",
                "center": [0.55, 0.45],
                "recognition_status": "unknown",
                "gaze_vector": [0.0, 0.0, -1.0],
                "gaze_yaw": 0.1,
                "gaze_pitch": -0.05,
                "gaze_at_camera": True,
                "gaze_confidence": 0.8,
                "gaze_raw": [0.0, 0.0, -1.0],
            },
        ),
    )

    face = state.faces["face_001"]
    assert face.recognized_id is None
    assert face.recognized_name is None
    assert face.recognition_confidence is None
    assert face.gaze_vector == [0.0, 0.0, -1.0]
    assert face.gaze_yaw == 0.1
    assert face.gaze_pitch == -0.05
    assert face.gaze_at_camera is True
    assert face.gaze_confidence == 0.8


def test_gateway_emitter_preserves_order_and_correlates_acks(monkeypatch):
    class FakeWebSocket:
        def __init__(self):
            self.sent = []
            self.replies = asyncio.Queue()

        async def send(self, raw):
            message = json.loads(raw)
            self.sent.append(message)
            await self.replies.put(json.dumps({
                "op": "ack",
                "request_id": "stale-request",
                "ok": True,
            }))
            await self.replies.put(json.dumps({
                "op": "ack",
                "request_id": message["request_id"],
                "ok": True,
            }))

        async def recv(self):
            return await self.replies.get()

        async def close(self):
            return None

    ws = FakeWebSocket()

    async def connect(_url, **_kwargs):
        return ws

    monkeypatch.setattr("zero.vision.vision_clients.websockets.connect", connect)

    async def exercise():
        emitter = GatewayEmitter("ws://gateway", queue_size=2, ack_timeout_s=1.0)
        await emitter.emit("vision.face_detected", {"sequence": 1})
        await emitter.emit("vision.face_lost", {"sequence": 2})
        assert await emitter.flush(timeout_s=1.0)
        await emitter.close()

    asyncio.run(exercise())
    assert [message["event"]["payload"]["sequence"] for message in ws.sent] == [1, 2]

def test_shared_frame_reader_rejects_stale_frames(tmp_path):
    path = tmp_path / "stale-frame.mmap"
    writer = SharedFrameWriter(str(path), max_width=2, max_height=2)
    reader = SharedFrameReader(str(path), max_age_s=0.1)
    writer.write(
        np.zeros((2, 2, 3), dtype=np.uint8),
        frame_id="cam0:stale",
        camera_id="cam0",
        timestamp=time.time() - 5.0,
    )

    assert reader.read() is None
    assert reader.stale_reads == 1

    reader.close()
    writer.close()


def test_gateway_emitter_coalesces_pending_face_updates(monkeypatch):
    class FakeWebSocket:
        def __init__(self):
            self.sent = []
            self.replies = asyncio.Queue()
            self.send_started = threading.Event()
            self.release_first = threading.Event()

        async def send(self, raw):
            message = json.loads(raw)
            self.sent.append(message)
            if len(self.sent) == 1:
                self.send_started.set()
                self.release_first.wait(timeout=1.0)
            await self.replies.put(json.dumps({
                "op": "ack",
                "request_id": message["request_id"],
                "ok": True,
            }))

        async def recv(self):
            return await self.replies.get()

        async def close(self):
            return None

    ws = FakeWebSocket()

    async def connect(_url, **_kwargs):
        return ws

    monkeypatch.setattr("zero.vision.vision_clients.websockets.connect", connect)

    async def exercise():
        emitter = GatewayEmitter("ws://gateway", queue_size=4, ack_timeout_s=1.0)
        await emitter.emit(
            "vision.face_detected",
            {"track_id": "face_001", "sequence": 1},
        )
        assert await asyncio.to_thread(ws.send_started.wait, 1.0)
        await emitter.emit(
            "vision.face_detected",
            {"track_id": "face_001", "sequence": 2},
        )
        await emitter.emit(
            "vision.face_detected",
            {"track_id": "face_001", "sequence": 3},
        )
        ws.release_first.set()
        assert await emitter.flush(timeout_s=1.0)
        metrics = emitter.delivery_metrics()
        await emitter.close()
        return metrics

    metrics = asyncio.run(exercise())
    assert [message["event"]["payload"]["sequence"] for message in ws.sent] == [1, 3]
    assert metrics["coalesced"] == 1


def test_gateway_emitter_retries_face_lost(monkeypatch):
    class FakeWebSocket:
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

    ws = FakeWebSocket()
    connection_attempts = 0

    async def connect(_url, **_kwargs):
        nonlocal connection_attempts
        connection_attempts += 1
        if connection_attempts == 1:
            raise OSError("gateway unavailable")
        return ws

    monkeypatch.setattr("zero.vision.vision_clients.websockets.connect", connect)

    async def exercise():
        emitter = GatewayEmitter(
            "ws://gateway",
            critical_retries=2,
            retry_backoff_s=0.0,
        )
        await emitter.emit("vision.face_lost", {"track_id": "face_001"})
        assert await emitter.flush(timeout_s=1.0)
        metrics = emitter.delivery_metrics()
        await emitter.close()
        return metrics

    metrics = asyncio.run(exercise())
    assert connection_attempts == 2
    assert len(ws.sent) == 1
    assert metrics["retried"] == 1
    assert metrics["sent"] == 1


def test_camera_capture_stops_after_bounded_read_failures(monkeypatch):
    class FakeCapture:
        def isOpened(self):
            return True

        def read(self):
            return False, None

        def release(self):
            return None

    monkeypatch.setattr(
        "zero.vision.vision_service.cv2.VideoCapture",
        lambda *_args, **_kwargs: FakeCapture(),
    )
    capture = CameraCapture(
        store=FrameStore(),
        pipeline="test",
        max_consecutive_failures=2,
    )
    capture.running = True

    capture._run()

    assert capture.running is False
    assert capture.last_error == "Camera read failed (2/2)"

