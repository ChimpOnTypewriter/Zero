"""
vision_clients.py

Transport clients for Zero's vision stack.

This module owns communication edges:
- VisionClient talks to vision_service over HTTP.
- GatewayEmitter emits semantic events to Zero's websocket gateway.

It should NOT contain:
- detector logic
- tracking logic
- recognition logic
- policy decisions
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import httpx
import numpy as np
import websockets

from .frame_transport import SharedFrameReader
from .metrics import StageMetrics


@dataclass(slots=True)
class FrameSnapshot:
    jpeg: bytes
    frame_bgr: np.ndarray
    frame_id: str | None
    camera_id: str | None
    timestamp: float | None
    width: int
    height: int
    headers: dict[str, str]
    monotonic_timestamp: float | None = None
    transport_generation: int | None = None
    committed: bool = True

    def ref(self) -> dict[str, Any]:
        """Return lightweight metadata suitable for conversation turn metadata."""
        return {
            "frame_id": self.frame_id,
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "width": self.width,
            "height": self.height,
        }


@dataclass(slots=True)
class JpegFrameSnapshot:
    """Lightweight prompt frame that does not allocate a decoded BGR image."""

    jpeg: bytes
    frame_id: str | None
    camera_id: str | None
    timestamp: float | None
    width: int
    height: int
    headers: dict[str, str]

    def ref(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "width": self.width,
            "height": self.height,
        }


class VisionClient:
    """HTTP client for the live vision_service frame API."""

    def __init__(
        self,
        base_url: str,
        *,
        shared_frame_path: str | None = None,
        max_frame_age_s: float | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(timeout=5.0)
        self.max_frame_age_s = max_frame_age_s
        self.metrics = StageMetrics("vision_client")
        self.shared_reader = (
            SharedFrameReader(shared_frame_path, max_age_s=max_frame_age_s)
            if shared_frame_path
            else None
        )

    async def close(self) -> None:
        if self.shared_reader is not None:
            self.shared_reader.close()
        await self.client.aclose()

    async def latest_metadata(self) -> dict[str, Any]:
        response = await self.client.get(f"{self.base_url}/metadata/latest")
        response.raise_for_status()
        return response.json()

    async def latest_frame_jpeg(self) -> tuple[bytes, dict[str, str]]:
        started = time.perf_counter()
        response = await self.client.get(f"{self.base_url}/frame/latest.jpg")
        self.metrics.observe_ms(
            "http_frame_fetch", (time.perf_counter() - started) * 1000.0
        )
        response.raise_for_status()

        headers = {
            "frame_id": response.headers.get("x-frame-id", ""),
            "camera_id": response.headers.get("x-camera-id", ""),
            "timestamp": response.headers.get("x-timestamp", ""),
        }

        return response.content, headers

    async def latest_prompt_frame(self) -> JpegFrameSnapshot:
        """Fetch the latest JPEG without decoding pixels that dialogue never uses."""
        started = time.perf_counter()
        response = await self.client.get(f"{self.base_url}/frame/latest.jpg")
        self.metrics.observe_ms(
            "http_prompt_frame_fetch", (time.perf_counter() - started) * 1000.0
        )
        response.raise_for_status()

        jpeg = response.content
        headers = {
            "frame_id": response.headers.get("x-frame-id", ""),
            "camera_id": response.headers.get("x-camera-id", ""),
            "timestamp": response.headers.get("x-timestamp", ""),
        }
        width = _int_or_none(response.headers.get("x-frame-width"))
        height = _int_or_none(response.headers.get("x-frame-height"))
        if width is None or height is None:
            width, height = jpeg_dimensions(jpeg)

        timestamp = _float_or_none(headers.get("timestamp"))
        if (
            self.max_frame_age_s is not None
            and timestamp is not None
            and time.time() - timestamp > self.max_frame_age_s
        ):
            raise RuntimeError("Latest vision frame is stale")

        return JpegFrameSnapshot(
            jpeg=jpeg,
            frame_id=_none_if_empty(headers.get("frame_id")),
            camera_id=_none_if_empty(headers.get("camera_id")),
            timestamp=timestamp,
            width=width,
            height=height,
            headers=headers,
        )

    async def latest_frame(self) -> FrameSnapshot:
        if self.shared_reader is not None:
            started = time.perf_counter()
            shared = self.shared_reader.read()
            self.metrics.observe_ms(
                "shared_frame_read", (time.perf_counter() - started) * 1000.0
            )
            if shared is not None:
                self.metrics.increment("shared_frame_hits")
                return self._snapshot_from_shared(shared)
            self.metrics.increment("shared_frame_misses")
        jpeg, headers = await self.latest_frame_jpeg()
        started = time.perf_counter()
        frame_bgr = decode_jpeg(jpeg)
        self.metrics.observe_ms(
            "jpeg_decode", (time.perf_counter() - started) * 1000.0
        )

        if frame_bgr is None:
            raise RuntimeError("Failed to decode latest frame JPEG")

        height, width = frame_bgr.shape[:2]
        timestamp = _float_or_none(headers.get("timestamp"))
        if (
            self.max_frame_age_s is not None
            and timestamp is not None
            and time.time() - timestamp > self.max_frame_age_s
        ):
            raise RuntimeError("Latest vision frame is stale")

        return FrameSnapshot(
            jpeg=jpeg,
            frame_bgr=frame_bgr,
            frame_id=_none_if_empty(headers.get("frame_id")),
            camera_id=_none_if_empty(headers.get("camera_id")),
            timestamp=timestamp,
            width=width,
            height=height,
            headers=headers,
        )

    async def latest_frame_if_new(
        self,
        after_generation: int | None,
    ) -> FrameSnapshot | None:
        """Return a new shared frame without allocating for unchanged generations."""
        if self.shared_reader is None:
            return await self.latest_frame()

        started = time.perf_counter()
        shared = self.shared_reader.read(
            after_generation=after_generation,
            reuse_buffer=True,
        )
        self.metrics.observe_ms(
            "shared_frame_read", (time.perf_counter() - started) * 1000.0
        )
        if shared is not None:
            self.metrics.increment("shared_frame_hits")
            return self._snapshot_from_shared(shared)

        if (
            after_generation is not None
            and self.shared_reader.current_generation == after_generation
        ):
            self.metrics.increment("shared_frame_unchanged")
            return None

        # Preserve the existing HTTP fallback for missing/recreated mappings and
        # transient read contention.
        self.metrics.increment("shared_frame_misses")
        return await self.latest_frame()

    @staticmethod
    def _snapshot_from_shared(shared: Any) -> FrameSnapshot:
        height, width = shared.frame_bgr.shape[:2]
        return FrameSnapshot(
            jpeg=b"",
            frame_bgr=shared.frame_bgr,
            frame_id=shared.frame_id,
            camera_id=shared.camera_id,
            timestamp=shared.timestamp,
            width=width,
            height=height,
            headers={},
            monotonic_timestamp=shared.monotonic_timestamp,
            transport_generation=shared.generation,
            committed=shared.committed,
        )

    async def wait_until_committed(
        self,
        snapshot: FrameSnapshot,
        *,
        timeout_s: float = 1.0,
        poll_interval_s: float = 0.002,
    ) -> bool:
        """Wait for the HTTP/ring record corresponding to an early raw frame.

        A committed snapshot is returned immediately. For shared-memory frames,
        the private slot commit marker is polled without changing public frame
        metadata or event payloads.
        """
        if snapshot.committed or not snapshot.frame_id:
            return True
        if self.shared_reader is None:
            return True

        started = time.monotonic()
        deadline = started + max(0.0, timeout_s)
        shared_poll_deadline = min(deadline, started + 0.05)
        while time.monotonic() <= shared_poll_deadline:
            status = self.shared_reader.commit_status(
                snapshot.frame_id, snapshot.transport_generation
            )
            if status is True:
                snapshot.committed = True
                self.metrics.observe_ms(
                    "frame_commit_wait", (time.monotonic() - started) * 1000.0
                )
                return True
            if status is None:
                break
            await asyncio.sleep(max(0.0005, poll_interval_s))

        remaining = max(0.05, deadline - time.monotonic())
        try:
            response = await asyncio.wait_for(
                self.client.get(
                    f"{self.base_url}/frame/{snapshot.frame_id}.jpg"
                ),
                timeout=remaining,
            )
            if response.status_code == 200:
                snapshot.committed = True
                self.metrics.increment("frame_commit_http_fallbacks")
                self.metrics.observe_ms(
                    "frame_commit_wait", (time.monotonic() - started) * 1000.0
                )
                return True
        except Exception:
            pass

        self.metrics.increment("frame_commit_timeouts")
        self.metrics.observe_ms(
            "frame_commit_wait", (time.monotonic() - started) * 1000.0
        )
        return False

    async def frame_by_id_jpeg(self, frame_id: str) -> tuple[bytes, dict[str, str]]:
        response = await self.client.get(f"{self.base_url}/frame/{frame_id}.jpg")
        response.raise_for_status()

        headers = {
            "frame_id": response.headers.get("x-frame-id", frame_id),
            "camera_id": response.headers.get("x-camera-id", ""),
            "timestamp": response.headers.get("x-timestamp", ""),
        }

        return response.content, headers


@dataclass(slots=True)
class _QueuedEvent:
    event_id: str
    event_type: str
    payload: dict[str, Any]
    priority: float
    ttl_ms: int | None
    created_at: float
    max_age_s: float | None
    critical: bool = False

    @property
    def track_key(self) -> str | None:
        if self.event_type != "vision.face_detected":
            return None
        track_id = self.payload.get("track_id")
        return str(track_id) if track_id else None


class _EventBuffer:
    def __init__(self, maxsize: int):
        self.maxsize = max(1, maxsize)
        self._condition = asyncio.Condition()
        self._items: deque[_QueuedEvent] = deque()
        self._latest_by_track: dict[str, _QueuedEvent] = {}
        self._unfinished = 0
        self._closed = False

    async def put(self, item: _QueuedEvent) -> bool:
        async with self._condition:
            if self._closed:
                raise RuntimeError("event buffer is closed")

            track_key = item.track_key
            if track_key:
                existing = self._latest_by_track.get(track_key)
                if existing is not None:
                    existing.payload = item.payload
                    existing.event_id = item.event_id
                    existing.priority = item.priority
                    existing.ttl_ms = item.ttl_ms
                    existing.created_at = item.created_at
                    existing.max_age_s = item.max_age_s
                    existing.critical = existing.critical or item.critical
                    return True
            elif item.event_type == "vision.face_lost":
                track_id = item.payload.get("track_id")
                if track_id:
                    self._latest_by_track.pop(str(track_id), None)

            while len(self._items) >= self.maxsize and not self._closed:
                await self._condition.wait()
            if self._closed:
                raise RuntimeError("event buffer is closed")

            self._items.append(item)
            self._unfinished += 1
            if track_key:
                self._latest_by_track[track_key] = item
            self._condition.notify_all()
            return False

    async def get(self) -> _QueuedEvent | None:
        async with self._condition:
            while not self._items and not self._closed:
                await self._condition.wait()
            if not self._items:
                return None
            item = self._items.popleft()
            track_key = item.track_key
            if track_key and self._latest_by_track.get(track_key) is item:
                self._latest_by_track.pop(track_key, None)
            self._condition.notify_all()
            return item

    async def get_available(self, limit: int) -> list[_QueuedEvent]:
        items: list[_QueuedEvent] = []
        async with self._condition:
            while self._items and len(items) < max(0, limit):
                item = self._items.popleft()
                track_key = item.track_key
                if track_key and self._latest_by_track.get(track_key) is item:
                    self._latest_by_track.pop(track_key, None)
                items.append(item)
            if items:
                self._condition.notify_all()
        return items

    async def task_done(self, count: int = 1) -> None:
        async with self._condition:
            self._unfinished -= count
            if self._unfinished < 0:
                raise ValueError("task_done() called too many times")
            self._condition.notify_all()

    async def wait_empty(self, timeout_s: float) -> bool:
        deadline = asyncio.get_running_loop().time() + max(0.0, timeout_s)
        async with self._condition:
            while self._unfinished:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    return False
                try:
                    await asyncio.wait_for(
                        self._condition.wait(),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    return False
            return True

    async def close(self) -> None:
        async with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def depth(self) -> int:
        return len(self._items)


class GatewayEmitter:
    """Bounded async sender isolated from inference by a coalescing queue."""

    def __init__(
        self,
        gateway_url: str | None,
        *,
        source: str = "vision_worker",
        ack_timeout_s: float = 0.2,
        queue_size: int = 256,
        detection_ttl_s: float = 1.0,
        critical_retries: int = 3,
        retry_backoff_s: float = 0.1,
        connect_timeout_s: float = 2.0,
        max_in_flight: int = 8,
        identity_state_ttl_s: float = 300.0,
    ):
        self.gateway_url = gateway_url
        self.source = source
        self.ack_timeout_s = ack_timeout_s
        self.detection_ttl_s = detection_ttl_s
        self.critical_retries = max(0, critical_retries)
        self.retry_backoff_s = max(0.0, retry_backoff_s)
        self.connect_timeout_s = connect_timeout_s
        self.max_in_flight = max(1, int(max_in_flight))
        self.identity_state_ttl_s = max(0.0, identity_state_ttl_s)
        self.ws = None
        self.queue = _EventBuffer(queue_size)
        self.closed = False
        self._sender_task: asyncio.Task[None] | None = None
        self._delivered_identity_by_track: dict[str, tuple[Any, ...]] = {}
        self._identity_touched_at_by_track: dict[str, float] = {}
        self.stage_metrics = StageMetrics("vision_gateway_emitter")
        self._metrics_lock = threading.Lock()
        self._metrics = {
            "enqueued": 0,
            "coalesced": 0,
            "sent": 0,
            "failed_attempts": 0,
            "retried": 0,
            "dropped_stale": 0,
            "dropped_failed": 0,
            "ack_timeouts": 0,
        }

    async def connect(self):
        if not self.gateway_url:
            return None
        if self.ws is None:
            self.ws = await websockets.connect(
                self.gateway_url,
                open_timeout=self.connect_timeout_s,
            )
        return self.ws

    async def _disconnect(self) -> None:
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass
        self.ws = None

    def _start_sender(self) -> None:
        if self._sender_task is not None and not self._sender_task.done():
            return
        self._sender_task = asyncio.create_task(
            self._sender_loop(),
            name="vision-event-sender",
        )

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._sender_task is None:
            await self.queue.close()
            return
        await self.queue.wait_empty(2.0)
        await self.queue.close()
        done, _ = await asyncio.wait({self._sender_task}, timeout=2.0)
        if not done:
            self._sender_task.cancel()
        await asyncio.gather(self._sender_task, return_exceptions=True)

    async def flush(self, timeout_s: float = 2.0) -> bool:
        return await self.queue.wait_empty(timeout_s)

    async def emit(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        priority: float = 0.6,
        ttl_ms: int | None = None,
    ) -> None:
        if not self.gateway_url:
            return
        if self.closed:
            raise RuntimeError("gateway emitter is closed")

        self._start_sender()
        payload = dict(payload)
        critical = self._is_critical(event_type, payload)
        max_age_s = self.detection_ttl_s if event_type == "vision.face_detected" else None
        if ttl_ms is None and max_age_s is not None:
            ttl_ms = max(1, int(max_age_s * 1000))

        item = _QueuedEvent(
            event_id=uuid.uuid4().hex,
            event_type=event_type,
            payload=payload,
            priority=priority,
            ttl_ms=ttl_ms,
            created_at=time.monotonic(),
            max_age_s=max_age_s,
            critical=critical,
        )
        coalesced = await self.queue.put(item)
        self._bump("coalesced" if coalesced else "enqueued")

    def _is_critical(self, event_type: str, payload: dict[str, Any]) -> bool:
        self._prune_identity_state()
        track_id = payload.get("track_id")
        if event_type == "vision.face_lost":
            return True
        if event_type != "vision.face_detected" or not track_id:
            return False
        if not any(
            key in payload
            for key in ("recognized_id", "recognized_name", "recognition_status")
        ):
            return False
        identity = (
            payload.get("recognized_id"),
            payload.get("recognized_name"),
            payload.get("recognition_status"),
        )
        key = str(track_id)
        previous = self._delivered_identity_by_track.get(key)
        return previous != identity

    async def _sender_loop(self) -> None:
        try:
            while True:
                first = await self.queue.get()
                if first is None:
                    return
                items = [first]
                items.extend(
                    await self.queue.get_available(self.max_in_flight - 1)
                )
                try:
                    await self._deliver_window(items)
                finally:
                    await self.queue.task_done(len(items))
        finally:
            await self._disconnect()

    async def _deliver_window(self, items: list[_QueuedEvent]) -> None:
        pending: list[tuple[_QueuedEvent, int]] = []
        for item in items:
            self.stage_metrics.observe_ms(
                "queue_delay", (time.monotonic() - item.created_at) * 1000.0
            )
            if self._is_stale(item):
                self._bump("dropped_stale")
            else:
                pending.append((item, 0))

        while pending:
            current_items = [item for item, _ in pending]
            try:
                succeeded, failed = await self._send_window(current_items)
            except Exception:
                succeeded, failed = [], current_items

            for item in succeeded:
                self._bump("sent")
                self._mark_delivered(item)

            attempt_by_id = {item.event_id: attempt for item, attempt in pending}
            retry: list[tuple[_QueuedEvent, int]] = []
            for item in failed:
                attempt = attempt_by_id[item.event_id]
                self._bump("failed_attempts")
                if (
                    not item.critical
                    or attempt >= self.critical_retries
                    or self._is_stale(item)
                ):
                    self._bump("dropped_failed")
                    self._finalize_terminal_failure(item)
                    continue
                self._bump("retried")
                retry.append((item, attempt + 1))

            if failed:
                await self._disconnect()
            if not retry:
                return
            delay = max(
                self.retry_backoff_s * (2 ** max(0, attempt))
                for _, attempt in retry
            )
            if delay:
                await asyncio.sleep(delay)
            pending = retry

    @staticmethod
    def _is_stale(item: _QueuedEvent) -> bool:
        return (
            item.max_age_s is not None
            and time.monotonic() - item.created_at > item.max_age_s
        )

    async def _send_window(
        self, items: list[_QueuedEvent]
    ) -> tuple[list[_QueuedEvent], list[_QueuedEvent]]:
        ws = await self.connect()
        pending = {item.event_id: item for item in items}
        for item in items:
            await ws.send(json.dumps({
                "op": "emit",
                "request_id": item.event_id,
                "event": {
                    "id": item.event_id,
                    "type": item.event_type,
                    "source": self.source,
                    "priority": item.priority,
                    "ttl_ms": item.ttl_ms,
                    "payload": item.payload,
                },
            }))

        started = time.monotonic()
        deadline = asyncio.get_running_loop().time() + self.ack_timeout_s
        succeeded: list[_QueuedEvent] = []
        failed: list[_QueuedEvent] = []
        while pending:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                self._bump("ack_timeouts", len(pending))
                failed.extend(pending.values())
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                self._bump("ack_timeouts", len(pending))
                failed.extend(pending.values())
                break
            reply = json.loads(raw)
            request_id = reply.get("request_id")
            item = pending.pop(str(request_id), None)
            if item is None:
                continue
            if reply.get("op") == "error" or reply.get("ok") is False:
                failed.append(item)
            else:
                succeeded.append(item)
        self.stage_metrics.observe_ms(
            "ack_window", (time.monotonic() - started) * 1000.0
        )
        return succeeded, failed

    def _mark_delivered(self, item: _QueuedEvent) -> None:
        track_id = item.payload.get("track_id")
        if not track_id:
            return
        key = str(track_id)
        if item.event_type == "vision.face_lost":
            self._forget_identity_state(key)
            return
        if item.event_type != "vision.face_detected":
            return
        if any(
            field in item.payload
            for field in ("recognized_id", "recognized_name", "recognition_status")
        ):
            self._delivered_identity_by_track[key] = (
                item.payload.get("recognized_id"),
                item.payload.get("recognized_name"),
                item.payload.get("recognition_status"),
            )
            self._identity_touched_at_by_track[key] = time.monotonic()

    def _finalize_terminal_failure(self, item: _QueuedEvent) -> None:
        if item.event_type != "vision.face_lost":
            return
        track_id = item.payload.get("track_id")
        if track_id:
            self._forget_identity_state(str(track_id))

    def _forget_identity_state(self, track_id: str) -> None:
        self._delivered_identity_by_track.pop(track_id, None)
        self._identity_touched_at_by_track.pop(track_id, None)

    def _prune_identity_state(self, now: float | None = None) -> None:
        if not self._identity_touched_at_by_track:
            return
        now = time.monotonic() if now is None else now
        stale = [
            track_id
            for track_id, touched_at in self._identity_touched_at_by_track.items()
            if now - touched_at > self.identity_state_ttl_s
        ]
        for track_id in stale:
            self._forget_identity_state(track_id)

    def _bump(self, key: str, amount: int = 1) -> None:
        with self._metrics_lock:
            self._metrics[key] += amount

    def delivery_metrics(self) -> dict[str, int]:
        self._prune_identity_state()
        with self._metrics_lock:
            metrics = dict(self._metrics)
        metrics["queue_depth"] = self.queue.depth
        return metrics


def decode_jpeg(jpeg: bytes) -> np.ndarray | None:
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def jpeg_dimensions(jpeg: bytes) -> tuple[int, int]:
    """Read JPEG SOF dimensions without decoding the image."""
    if len(jpeg) < 4 or jpeg[:2] != b"\xff\xd8":
        return 0, 0
    sof_markers = {
        0xC0, 0xC1, 0xC2, 0xC3,
        0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB,
        0xCD, 0xCE, 0xCF,
    }
    offset = 2
    while offset + 3 < len(jpeg):
        if jpeg[offset] != 0xFF:
            offset += 1
            continue
        while offset < len(jpeg) and jpeg[offset] == 0xFF:
            offset += 1
        if offset >= len(jpeg):
            break
        marker = jpeg[offset]
        offset += 1
        if marker in {0xD8, 0xD9}:
            continue
        if marker == 0xDA or offset + 2 > len(jpeg):
            break
        length = int.from_bytes(jpeg[offset : offset + 2], "big")
        if length < 2 or offset + length > len(jpeg):
            break
        if marker in sof_markers and length >= 7:
            height = int.from_bytes(jpeg[offset + 3 : offset + 5], "big")
            width = int.from_bytes(jpeg[offset + 5 : offset + 7], "big")
            return width, height
        offset += length
    return 0, 0


def _int_or_none(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _none_if_empty(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def _float_or_none(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
