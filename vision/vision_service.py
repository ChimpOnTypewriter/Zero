#!/usr/bin/env python3
"""
vision_service.py

Camera-owning frame service for Zero.

Responsibilities:
- Own the CSI camera connection
- Capture frames through GStreamer/nvarguscamerasrc
- Maintain latest frame + small in-memory JPEG ring buffer
- Serve frames over HTTP:
    GET /health
    GET /metadata/latest
    GET /frame/latest.jpg
    GET /frame/{frame_id}.jpg
- Optionally emit vision.frame_captured events to Zero's WebSocket gateway

Install:
    pip install fastapi uvicorn opencv-python websockets

Run:
    python vision_service.py \
        --host 0.0.0.0 \
        --port 9100 \
        --gateway ws://localhost:9000 \
        --emit-frame-events

Notes:
- This service should be the only process that touches the CSI camera.
- Other workers should pull frames from this service or, later, share memory
  internally if they live in this same process.
- Keep pixels out of the event bus. Events carry metadata only.
"""

from __future__ import annotations

import argparse
import asyncio
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException, Response, Request
import uvicorn

from .frame_transport import DEFAULT_SHARED_FRAME_PATH, SharedFrameWriter
from ..config import get
from .metrics import StageMetrics
from .vision_clients import GatewayEmitter


def gstreamer_pipeline(
    *,
    sensor_id: int = 0,
    capture_width: int = 1280,
    capture_height: int = 720,
    display_width: int = 640,
    display_height: int = 480,
    framerate: int = 30,
    flip_method: int = 0,
    output_framerate: float | None = None,
) -> str:
    """Return a Jetson CSI camera pipeline using nvarguscamerasrc."""
    rate_filter = ""
    if output_framerate is not None:
        rate = Fraction(str(max(0.1, output_framerate))).limit_denominator(1000)
        rate_filter = (
            "videorate drop-only=true ! "
            f"video/x-raw, framerate=(fraction){rate.numerator}/{rate.denominator} ! "
        )
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), "
        f"width=(int){capture_width}, height=(int){capture_height}, "
        f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, "
        f"format=(string)BGRx ! "
        f"{rate_filter}"
        f"videoconvert ! "
        f"video/x-raw, format=(string)BGR ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


@dataclass(slots=True)
class FrameRecord:
    frame_id: str
    camera_id: str
    timestamp: float
    width: int
    height: int
    jpeg: bytes


@dataclass(slots=True)
class _PendingFrame:
    frame_bgr: Any
    frame_id: str
    camera_id: str
    timestamp: float
    monotonic_timestamp: float
    width: int
    height: int


@dataclass
class FrameStore:
    camera_id: str = "cam0"
    max_frames: int = 32
    jpeg_quality: int = 85

    latest_frame_id: str | None = None
    frames: OrderedDict[str, FrameRecord] = field(default_factory=OrderedDict)
    frame_counter: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    shared_writer: SharedFrameWriter | None = None
    metrics: StageMetrics = field(
        default_factory=lambda: StageMetrics("vision_frame_store")
    )

    def prepare_frame(self, frame_bgr) -> _PendingFrame:
        height, width = frame_bgr.shape[:2]
        timestamp = time.time()
        monotonic_timestamp = time.monotonic()

        with self.lock:
            self.frame_counter += 1
            frame_id = f"{self.camera_id}:{self.frame_counter:08d}"

        return _PendingFrame(
            frame_bgr=frame_bgr,
            frame_id=frame_id,
            camera_id=self.camera_id,
            timestamp=timestamp,
            monotonic_timestamp=monotonic_timestamp,
            width=width,
            height=height,
        )

    def encode_and_commit(self, pending: _PendingFrame) -> FrameRecord | None:
        generation = None
        if self.shared_writer is not None:
            try:
                with self.metrics.timer("shared_publish"):
                    generation = self.shared_writer.write(
                        pending.frame_bgr,
                        frame_id=pending.frame_id,
                        camera_id=pending.camera_id,
                        timestamp=pending.timestamp,
                        monotonic_timestamp=pending.monotonic_timestamp,
                        committed=False,
                    )
            except Exception as exc:
                self.metrics.increment("shared_publish_failures")
                print(f"[vision_service] shared frame write failed: {exc!r}")

        with self.metrics.timer("jpeg_encode"):
            ok, encoded = cv2.imencode(
                ".jpg",
                pending.frame_bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)],
            )
        if not ok:
            self.metrics.increment("jpeg_encode_failures")
            return None

        record = FrameRecord(
            frame_id=pending.frame_id,
            camera_id=pending.camera_id,
            timestamp=pending.timestamp,
            width=pending.width,
            height=pending.height,
            jpeg=encoded.tobytes(),
        )

        with self.lock:
            self.frames[record.frame_id] = record
            self.latest_frame_id = record.frame_id

            while len(self.frames) > self.max_frames:
                self.frames.popitem(last=False)

        if self.shared_writer is not None and generation is not None:
            try:
                self.shared_writer.mark_committed(
                    record.frame_id,
                    generation=generation,
                )
            except Exception as exc:
                self.metrics.increment("shared_commit_failures")
                print(f"[vision_service] shared frame commit failed: {exc!r}")

        self.metrics.observe_ms(
            "capture_to_commit",
            (time.monotonic() - pending.monotonic_timestamp) * 1000.0,
        )
        return record

    def put_frame(self, frame_bgr) -> FrameRecord | None:
        return self.encode_and_commit(self.prepare_frame(frame_bgr))

    def get_latest(self) -> FrameRecord | None:
        with self.lock:
            if not self.latest_frame_id:
                return None
            return self.frames.get(self.latest_frame_id)

    def get(self, frame_id: str) -> FrameRecord | None:
        with self.lock:
            return self.frames.get(frame_id)

    def metadata_latest(self) -> dict[str, Any] | None:
        with self.lock:
            if not self.latest_frame_id:
                return None
            record = self.frames.get(self.latest_frame_id)
            if not record:
                return None
            return {
                "camera_id": record.camera_id,
                "frame_id": record.frame_id,
                "timestamp": record.timestamp,
                "width": record.width,
                "height": record.height,
                "ring_size": len(self.frames),
            }


class CameraCapture:
    def __init__(
        self,
        *,
        store: FrameStore,
        pipeline: str,
        target_fps: float = 10.0,
        emit_frame_events: bool = False,
        emitter: GatewayEmitter | None = None,
        emit_every_n: int = 1,
        max_consecutive_failures: int = 20,
        encoder_queue_size: int = 2,
        metrics_log_interval_s: float = 30.0,
        pipeline_rate_limited: bool = False,
    ):
        self.store = store
        self.pipeline = pipeline
        self.target_fps = max(0.1, target_fps)
        self.emit_frame_events = emit_frame_events
        self.emitter = emitter
        self.emit_every_n = max(1, emit_every_n)
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self.metrics_log_interval_s = max(0.0, metrics_log_interval_s)
        self.pipeline_rate_limited = pipeline_rate_limited

        self.running = False
        self.thread: threading.Thread | None = None
        self.encoder_thread: threading.Thread | None = None
        self.encoder_queue: queue.Queue[_PendingFrame | None] = queue.Queue(
            maxsize=max(1, encoder_queue_size)
        )
        self.loop: asyncio.AbstractEventLoop | None = None
        self.last_error: str | None = None
        self.frames_captured = 0
        self.metrics = StageMetrics("vision_capture")
        self._encode_failures = 0

    def start(self, loop: asyncio.AbstractEventLoop):
        if self.running:
            return
        self.loop = loop
        self.running = True
        self.encoder_thread = threading.Thread(
            target=self._encode_loop,
            name="vision-jpeg-encoder",
            daemon=True,
        )
        self.encoder_thread.start()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.encoder_thread and self.encoder_thread.is_alive():
            while True:
                try:
                    self.encoder_queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if not self.encoder_thread.is_alive():
                        break
            self.encoder_thread.join(timeout=5.0)
            if self.encoder_thread.is_alive():
                print("[vision_service] encoder thread did not stop within timeout")

    def _schedule_emit(self, record: FrameRecord):
        if not self.loop or not self.emitter:
            return

        payload = {
            "camera_id": record.camera_id,
            "frame_id": record.frame_id,
            "timestamp": record.timestamp,
            "width": record.width,
            "height": record.height,
        }

        fut = asyncio.run_coroutine_threadsafe(
            self.emitter.emit("vision.frame_captured", payload, priority=0.1),
            self.loop,
        )

        def consume_exception(f):
            try:
                f.exception()
            except Exception:
                pass

        fut.add_done_callback(consume_exception)

    def _encode_loop(self) -> None:
        while True:
            pending = self.encoder_queue.get()
            try:
                if pending is None:
                    return
                try:
                    with self.metrics.timer("encode_commit"):
                        record = self.store.encode_and_commit(pending)
                except Exception as exc:
                    self.metrics.increment("encoder_errors")
                    self.last_error = f"Frame encode/commit failed: {exc!r}"
                    self.running = False
                    print(f"[vision_service] {self.last_error}")
                    continue
                if record is None:
                    self._encode_failures += 1
                    self.last_error = (
                        "JPEG encoding failed "
                        f"({self._encode_failures}/{self.max_consecutive_failures})"
                    )
                    if self._encode_failures >= self.max_consecutive_failures:
                        self.running = False
                    continue

                self._encode_failures = 0
                if self.last_error and self.last_error.startswith(
                    "JPEG encoding failed"
                ):
                    self.last_error = None
                self.frames_captured += 1
                self.metrics.increment("frames_committed")
                self.metrics.gauge("encoder_queue_depth", self.encoder_queue.qsize())
                if (
                    self.emit_frame_events
                    and self.frames_captured % self.emit_every_n == 0
                ):
                    self._schedule_emit(record)
            finally:
                self.encoder_queue.task_done()

    def _run(self):
        cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)

        if not cap.isOpened():
            self.last_error = "Failed to open CSI camera with GStreamer pipeline"
            self.running = False
            return

        min_interval = 1.0 / self.target_fps
        last_capture_time = 0.0
        read_failures = 0

        try:
            while self.running:
                started = time.perf_counter()
                ok, frame = cap.read()
                self.metrics.observe_ms(
                    "camera_read", (time.perf_counter() - started) * 1000.0
                )
                now = time.monotonic()

                if not ok or frame is None:
                    read_failures += 1
                    self.last_error = (
                        "Camera read failed "
                        f"({read_failures}/{self.max_consecutive_failures})"
                    )
                    if read_failures >= self.max_consecutive_failures:
                        break
                    time.sleep(0.05)
                    continue

                if self.last_error and self.last_error.startswith(
                    "Camera read failed"
                ):
                    self.last_error = None

                if (
                    not self.pipeline_rate_limited
                    and now - last_capture_time < min_interval
                ):
                    continue

                last_capture_time = now
                pending = self.store.prepare_frame(frame)
                self._submit_latest(pending)
                read_failures = 0
                self.metrics.increment("frames_submitted")
                self.metrics.gauge("encoder_queue_depth", self.encoder_queue.qsize())
                self.metrics.maybe_log(self.metrics_log_interval_s)
                self.store.metrics.maybe_log(self.metrics_log_interval_s)

        finally:
            self.running = False
            cap.release()

    def _submit_latest(self, pending: _PendingFrame) -> None:
        """Keep only the newest frame waiting behind the active encoder job."""
        dropped = 0
        while True:
            try:
                queued = self.encoder_queue.get_nowait()
            except queue.Empty:
                break
            if queued is not None:
                dropped += 1
            self.encoder_queue.task_done()

        while self.running:
            try:
                self.encoder_queue.put_nowait(pending)
                break
            except queue.Full:
                # The encoder raced us and a newer pending item won. Remove it
                # and retry so the queue always converges on this latest frame.
                try:
                    queued = self.encoder_queue.get_nowait()
                except queue.Empty:
                    continue
                if queued is not None:
                    dropped += 1
                self.encoder_queue.task_done()

        if dropped:
            self.metrics.increment("encoder_frames_replaced", dropped)


def create_app(store: FrameStore, capture: CameraCapture) -> FastAPI:
    app = FastAPI(title="Zero Vision Frame Service")

    @app.get("/health")
    async def health():
        latest = store.metadata_latest()
        return {
            "ok": capture.running and latest is not None,
            "camera_running": capture.running,
            "frames_captured": capture.frames_captured,
            "last_error": capture.last_error,
            "latest": latest,
        }

    @app.get("/metadata/latest")
    async def metadata_latest():
        metadata = store.metadata_latest()
        if metadata is None:
            raise HTTPException(status_code=503, detail="No frames captured yet")
        return metadata

    @app.get("/frame/latest.jpg")
    async def frame_latest(request: Request):
        client_ip = request.client.host
        if client_ip != "127.0.0.1":
            print(f"Frame requested from {client_ip}")
        record = store.get_latest()
        if record is None:
            raise HTTPException(status_code=503, detail="No frames captured yet")
        return Response(
            content=record.jpeg,
            media_type="image/jpeg",
            headers={
                "X-Frame-Id": record.frame_id,
                "X-Camera-Id": record.camera_id,
                "X-Timestamp": str(record.timestamp),
                "X-Frame-Width": str(record.width),
                "X-Frame-Height": str(record.height),
            },
        )

    @app.get("/frame/{frame_id}.jpg")
    async def frame_by_id(frame_id: str):
        record = store.get(frame_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Frame not found: {frame_id}")
        return Response(
            content=record.jpeg,
            media_type="image/jpeg",
            headers={
                "X-Frame-Id": record.frame_id,
                "X-Camera-Id": record.camera_id,
                "X-Timestamp": str(record.timestamp),
                "X-Frame-Width": str(record.width),
                "X-Frame-Height": str(record.height),
            },
        )

    return app


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--host", default=get("services.vision.host"))
    parser.add_argument("--port", type=int, default=get("services.vision.port"))

    parser.add_argument("--camera-id", default=get("hardware.camera_id"))
    parser.add_argument("--sensor-id", type=int, default=get("hardware.camera_sensor_id"))

    parser.add_argument("--capture-width", type=int, default=get("vision_transport.capture_width"))
    parser.add_argument("--capture-height", type=int, default=get("vision_transport.capture_height"))
    parser.add_argument("--display-width", type=int, default=get("vision_transport.display_width"))
    parser.add_argument("--display-height", type=int, default=get("vision_transport.display_height"))
    parser.add_argument("--framerate", type=int, default=get("vision_transport.capture_fps"))
    parser.add_argument("--target-fps", type=float, default=get("vision_transport.target_fps"))
    parser.add_argument("--flip-method", type=int, default=get("vision_transport.flip_method"))
    parser.add_argument("--max-consecutive-failures", type=int, default=20)
    parser.add_argument("--encoder-queue-size", type=int, default=get("vision_transport.encoder_queue_size"))
    parser.add_argument("--metrics-log-interval", type=float, default=30.0)

    parser.add_argument("--jpeg-quality", type=int, default=get("vision_transport.jpeg_quality"))
    parser.add_argument("--ring-size", type=int, default=get("vision_transport.ring_size"))
    parser.add_argument("--shared-frame-path", default=DEFAULT_SHARED_FRAME_PATH)
    parser.add_argument("--no-shared-frame", action="store_true", default=not get("vision_transport.enabled"))

    parser.add_argument("--gateway", default=get("services.gateway.ws_url"), help="Zero gateway websocket URL")
    parser.add_argument("--emit-frame-events", action="store_true", default=get("vision_transport.emit_frame_events"))
    parser.add_argument("--emit-every-n", type=int, default=get("vision_transport.emit_every_n"))

    return parser.parse_args()


async def main_async():
    args = parse_args()

    shared_writer = None
    if not args.no_shared_frame:
        try:
            shared_writer = SharedFrameWriter(
                args.shared_frame_path,
                max_width=args.display_width,
                max_height=args.display_height,
            )
        except Exception as exc:
            print(f"[vision_service] shared frame transport unavailable: {exc!r}")

    store = FrameStore(
        camera_id=args.camera_id,
        max_frames=args.ring_size,
        jpeg_quality=args.jpeg_quality,
        shared_writer=shared_writer,
    )

    pipeline = gstreamer_pipeline(
        sensor_id=args.sensor_id,
        capture_width=args.capture_width,
        capture_height=args.capture_height,
        display_width=args.display_width,
        display_height=args.display_height,
        framerate=args.framerate,
        flip_method=args.flip_method,
        output_framerate=min(args.target_fps, float(args.framerate)),
    )

    emitter = GatewayEmitter(args.gateway, source="vision_service")

    capture = CameraCapture(
        store=store,
        pipeline=pipeline,
        target_fps=args.target_fps,
        emit_frame_events=args.emit_frame_events,
        emitter=emitter,
        emit_every_n=args.emit_every_n,
        max_consecutive_failures=args.max_consecutive_failures,
        encoder_queue_size=args.encoder_queue_size,
        metrics_log_interval_s=args.metrics_log_interval,
        pipeline_rate_limited=True,
    )

    loop = asyncio.get_running_loop()
    capture.start(loop)

    app = create_app(store, capture)

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    capture_failed = False

    async def monitor_capture() -> None:
        nonlocal capture_failed
        while not server.should_exit:
            if not capture.running:
                if capture.last_error:
                    capture_failed = True
                    print(f"[vision_service] fatal capture failure: {capture.last_error}")
                    server.should_exit = True
                return
            await asyncio.sleep(0.25)

    monitor_task = asyncio.create_task(monitor_capture())
    try:
        await server.serve()
    finally:
        monitor_task.cancel()
        await asyncio.gather(monitor_task, return_exceptions=True)
        capture.stop()
        await emitter.close()
        if shared_writer is not None:
            store.shared_writer = None
            shared_writer.close()

    if capture_failed:
        raise RuntimeError(capture.last_error or "Vision capture failed")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
