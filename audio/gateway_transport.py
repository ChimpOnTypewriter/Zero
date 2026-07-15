from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from typing import Any

import websockets


@dataclass(slots=True)
class _QueuedEvent:
    request_id: str
    event_type: str
    payload: dict[str, Any]
    priority: float
    ttl_ms: int | None


class GatewayEmitter:
    """FIFO gateway sender with bounded buffering and one ACK reader."""

    def __init__(
        self,
        gateway_url: str | None,
        *,
        source: str = "audio_service",
        queue_size: int = 32,
        ack_timeout_s: float = 0.2,
        close_timeout_s: float = 2.0,
    ):
        self.gateway_url = gateway_url
        self.source = source
        self.ack_timeout_s = max(0.01, ack_timeout_s)
        self.close_timeout_s = max(0.0, close_timeout_s)
        self.ws = None
        self.queue: asyncio.Queue[_QueuedEvent] = asyncio.Queue(
            maxsize=max(1, queue_size)
        )
        self.closed = False
        self._sender_task: asyncio.Task[None] | None = None
        self._state_lock = asyncio.Lock()

    async def connect(self):
        if not self.gateway_url:
            return None
        if self.ws is None:
            self.ws = await websockets.connect(self.gateway_url)
        return self.ws

    def _start_sender(self) -> None:
        if self._sender_task is not None and not self._sender_task.done():
            return
        self._sender_task = asyncio.create_task(
            self._sender_loop(),
            name=f"{self.source}-gateway-sender",
        )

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
        item = _QueuedEvent(
            request_id=uuid.uuid4().hex[:8],
            event_type=event_type,
            payload=dict(payload),
            priority=priority,
            ttl_ms=ttl_ms,
        )
        async with self._state_lock:
            if self.closed:
                raise RuntimeError("gateway emitter is closed")
            self._start_sender()
            await self.queue.put(item)

    async def flush(self, timeout_s: float | None = None) -> bool:
        if self._sender_task is None:
            return True
        timeout_s = self.close_timeout_s if timeout_s is None else timeout_s
        try:
            await asyncio.wait_for(
                self.queue.join(),
                timeout=max(0.0, timeout_s),
            )
            return True
        except asyncio.TimeoutError:
            return False

    async def close(self) -> None:
        async with self._state_lock:
            if self.closed:
                return
            self.closed = True

        if self._sender_task is not None:
            await self.flush()
            self._sender_task.cancel()
            await asyncio.gather(self._sender_task, return_exceptions=True)
            self._sender_task = None
        await self._disconnect()

    async def _disconnect(self) -> None:
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass
        self.ws = None

    async def _sender_loop(self) -> None:
        while True:
            item = await self.queue.get()
            try:
                await self._deliver(item)
            finally:
                self.queue.task_done()

    async def _deliver(self, item: _QueuedEvent) -> None:
        event = {
            "type": item.event_type,
            "source": self.source,
            "priority": item.priority,
            "payload": item.payload,
        }
        if item.ttl_ms is not None:
            event["ttl_ms"] = item.ttl_ms

        try:
            ws = await self.connect()
            await ws.send(json.dumps({
                "op": "emit",
                "request_id": item.request_id,
                "event": event,
            }))
            await self._wait_for_ack(ws, item.request_id)
        except Exception:
            await self._disconnect()

    async def _wait_for_ack(self, ws, request_id: str) -> None:
        deadline = asyncio.get_running_loop().time() + self.ack_timeout_s
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            reply = json.loads(raw)
            if str(reply.get("request_id")) == request_id:
                return


class GatewayListener:
    """Shared reconnecting listener for one gateway event pattern."""

    def __init__(
        self,
        gateway_url: str | None,
        *,
        pattern: str = "audio.play_request",
        source: str = "audio_service",
        reconnect_delay_s: float = 0.5,
    ):
        self.gateway_url = gateway_url
        self.pattern = pattern
        self.source = source
        self.reconnect_delay_s = max(0.0, reconnect_delay_s)
        self.ws = None

    async def connect(self):
        if not self.gateway_url:
            return None
        if self.ws is None:
            self.ws = await websockets.connect(self.gateway_url)
            await self.ws.send(json.dumps({
                "op": "subscribe",
                "request_id": uuid.uuid4().hex[:8],
                "topics": [self.pattern],
                "source": self.source,
            }))
        return self.ws

    async def close(self) -> None:
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass
        self.ws = None

    async def events(self):
        if not self.gateway_url:
            while True:
                await asyncio.sleep(3600)
        while True:
            try:
                ws = await self.connect()
                raw = await ws.recv()
                msg = json.loads(raw)
                event = msg.get("event", msg)
                if (
                    isinstance(event, dict)
                    and event.get("type") == self.pattern
                ):
                    yield event
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(
                    f"[{self.source}] gateway listener reconnecting after: "
                    f"{exc!r}"
                )
                await self.close()
                await asyncio.sleep(self.reconnect_delay_s)
