import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero.audio.gateway_transport import GatewayEmitter
from zero.audio.playback import (
    GatewayEmitter as PlaybackGatewayEmitter,
    PlaybackJob,
    PlaybackManager,
)
from zero.audio.tts_service import GatewayEmitter as TtsGatewayEmitter


class AckingWebSocket:
    def __init__(self):
        self.sent = []
        self.replies = asyncio.Queue()
        self.closed = False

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
        self.closed = True


class ManualAckWebSocket:
    def __init__(self):
        self.sent = []
        self.acks = asyncio.Queue()
        self.closed = False

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    async def recv(self):
        request_id = await self.acks.get()
        return json.dumps({
            "op": "ack",
            "request_id": request_id,
            "ok": True,
        })

    async def close(self):
        self.closed = True


async def wait_for_sends(ws, count):
    async def wait():
        while len(ws.sent) < count:
            await asyncio.sleep(0)

    await asyncio.wait_for(wait(), timeout=1.0)


def playback_job(request_id, *, samples=20, sample_rate=20):
    return PlaybackJob(
        request_id=request_id,
        audio=np.zeros((samples, 1), dtype=np.float32),
        sample_rate=sample_rate,
    )


def test_audio_and_tts_export_the_shared_gateway_transport():
    assert PlaybackGatewayEmitter is GatewayEmitter
    assert issubclass(TtsGatewayEmitter, GatewayEmitter)
    assert TtsGatewayEmitter(None).source == "tts_service"


def test_gateway_emitter_preserves_fifo_order_and_event_contract():
    async def run():
        ws = AckingWebSocket()
        with patch(
            "zero.audio.gateway_transport.websockets.connect",
            new=AsyncMock(return_value=ws),
        ):
            emitter = GatewayEmitter(
                "ws://gateway",
                source="test_source",
                queue_size=2,
                ack_timeout_s=1.0,
            )
            await emitter.emit("audio.one", {"index": 1}, priority=0.7)
            await emitter.emit(
                "audio.two",
                {"index": 2},
                priority=0.8,
                ttl_ms=1234,
            )
            assert await emitter.flush(timeout_s=1.0)
            await emitter.close()

        events = [message["event"] for message in ws.sent]
        assert [event["type"] for event in events] == [
            "audio.one",
            "audio.two",
        ]
        assert events[0] == {
            "type": "audio.one",
            "source": "test_source",
            "priority": 0.7,
            "payload": {"index": 1},
        }
        assert events[1]["ttl_ms"] == 1234

    asyncio.run(run())


def test_gateway_emitter_queue_applies_backpressure_without_dropping():
    async def run():
        ws = ManualAckWebSocket()
        with patch(
            "zero.audio.gateway_transport.websockets.connect",
            new=AsyncMock(return_value=ws),
        ):
            emitter = GatewayEmitter(
                "ws://gateway",
                queue_size=1,
                ack_timeout_s=1.0,
            )
            await emitter.emit("audio.one", {"index": 1})
            await wait_for_sends(ws, 1)
            await emitter.emit("audio.two", {"index": 2})
            third = asyncio.create_task(
                emitter.emit("audio.three", {"index": 3})
            )
            await asyncio.sleep(0)
            assert not third.done()

            await ws.acks.put(ws.sent[0]["request_id"])
            await asyncio.wait_for(third, timeout=1.0)
            await wait_for_sends(ws, 2)
            await ws.acks.put(ws.sent[1]["request_id"])
            await wait_for_sends(ws, 3)
            await ws.acks.put(ws.sent[2]["request_id"])

            assert await emitter.flush(timeout_s=1.0)
            await emitter.close()

        assert [
            message["event"]["type"] for message in ws.sent
        ] == ["audio.one", "audio.two", "audio.three"]

    asyncio.run(run())


def test_playback_byte_budget_backpressures_until_memory_is_released():
    async def run():
        manager = PlaybackManager(
            audio_io=object(),
            emitter=object(),
            max_queue_bytes=100,
            max_queue_duration_s=10.0,
        )
        first = playback_job("first")
        second = playback_job("second")
        assert first.audio.nbytes == 80

        await manager.enqueue(first)
        pending = asyncio.create_task(manager.enqueue(second))
        await asyncio.sleep(0)
        assert not pending.done()
        assert manager.buffered_bytes == 80

        assert manager.queue.get_nowait() is first
        manager.queue.task_done()
        await manager._release_budget(first)
        await asyncio.wait_for(pending, timeout=1.0)
        assert manager.buffered_bytes == 80

    asyncio.run(run())


def test_playback_duration_budget_and_oversized_single_job():
    async def run():
        manager = PlaybackManager(
            audio_io=object(),
            emitter=object(),
            max_queue_bytes=1024,
            max_queue_duration_s=1.5,
        )
        first = playback_job("first", samples=20, sample_rate=20)
        second = playback_job("second", samples=20, sample_rate=20)

        await manager.enqueue(first)
        pending = asyncio.create_task(manager.enqueue(second))
        await asyncio.sleep(0)
        assert not pending.done()
        assert manager.buffered_duration_s == 1.0

        assert manager.queue.get_nowait() is first
        manager.queue.task_done()
        await manager._release_budget(first)
        await asyncio.wait_for(pending, timeout=1.0)

        oversized = PlaybackManager(
            audio_io=object(),
            emitter=object(),
            max_queue_bytes=1,
            max_queue_duration_s=0.01,
        )
        await asyncio.wait_for(
            oversized.enqueue(playback_job("oversized")),
            timeout=1.0,
        )

    asyncio.run(run())


def test_playback_byte_budget_counts_retained_base_array():
    base = np.zeros((20, 2), dtype=np.float32)
    view = base[:, :1]
    job = PlaybackJob(
        request_id="view",
        audio=view,
        sample_rate=20,
    )

    assert view.nbytes == 80
    assert PlaybackManager._job_bytes(job) == 160
