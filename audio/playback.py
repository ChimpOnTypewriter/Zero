from __future__ import annotations

import asyncio
import base64
import io
import struct
import time
import uuid
import wave
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.event_types import (
    AUDIO_PLAYBACK_CANCELLED,
    AUDIO_PLAYBACK_FINISHED,
    AUDIO_PLAYBACK_STARTED,
    DIALOGUE_ZERO_FINISHED_SPEAKING,
    DIALOGUE_ZERO_STARTED_SPEAKING,
)
from .audio_io import FullDuplexAudioIO, ensure_channels, resample_audio
from .gateway_transport import GatewayEmitter, GatewayListener
from .metrics import StageMetrics


@dataclass(slots=True)
class PlaybackJob:
    request_id: str
    audio: np.ndarray
    sample_rate: int
    conversation_id: str | None = None
    text: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class PlaybackManager:
    def __init__(
        self,
        *,
        audio_io: FullDuplexAudioIO,
        emitter: GatewayEmitter,
        max_queue_jobs: int = 16,
        max_queue_bytes: int = 32 * 1024 * 1024,
        max_queue_duration_s: float = 30.0,
        metrics: StageMetrics | None = None,
    ):
        self.audio_io = audio_io
        self.emitter = emitter
        self.max_queue_jobs = max(1, int(max_queue_jobs))
        self.max_queue_bytes = max(1, int(max_queue_bytes))
        self.max_queue_duration_s = max(0.001, float(max_queue_duration_s))
        self.queue: asyncio.Queue[PlaybackJob] = asyncio.Queue(
            maxsize=self.max_queue_jobs
        )
        self._budget_condition = asyncio.Condition()
        self._buffered_jobs = 0
        self._buffered_bytes = 0
        self._buffered_duration_s = 0.0
        self._enqueued_at: dict[int, float] = {}
        self.metrics = metrics or StageMetrics("playback")
        self.current_job: PlaybackJob | None = None

    async def enqueue(self, job: PlaybackJob) -> None:
        wait_started = time.perf_counter()
        job_bytes = self._job_bytes(job)
        job_duration_s = self._job_duration(job)
        async with self._budget_condition:
            await self._budget_condition.wait_for(
                lambda: self._can_buffer(job_bytes, job_duration_s)
            )
            self.queue.put_nowait(job)
            self._buffered_jobs += 1
            self._buffered_bytes += job_bytes
            self._buffered_duration_s += job_duration_s
            self._enqueued_at[id(job)] = time.perf_counter()
            self._update_budget_metrics()
        self.metrics.observe_ms(
            "playback_enqueue_wait_ms",
            (time.perf_counter() - wait_started) * 1000.0,
        )

    @property
    def buffered_bytes(self) -> int:
        return self._buffered_bytes

    @property
    def buffered_duration_s(self) -> float:
        return self._buffered_duration_s

    def _can_buffer(self, job_bytes: int, job_duration_s: float) -> bool:
        if self._buffered_jobs >= self.max_queue_jobs:
            return False
        if self._buffered_jobs == 0:
            return True
        return (
            self._buffered_bytes + job_bytes <= self.max_queue_bytes
            and self._buffered_duration_s + job_duration_s
            <= self.max_queue_duration_s
        )

    @staticmethod
    def _job_duration(job: PlaybackJob) -> float:
        if job.sample_rate <= 0:
            raise ValueError("playback sample_rate must be positive")
        return len(job.audio) / float(job.sample_rate)

    @staticmethod
    def _job_bytes(job: PlaybackJob) -> int:
        retained_bytes = int(job.audio.nbytes)
        base = job.audio.base
        seen: set[int] = set()
        while isinstance(base, np.ndarray) and id(base) not in seen:
            seen.add(id(base))
            retained_bytes = max(retained_bytes, int(base.nbytes))
            base = base.base
        return retained_bytes

    async def _release_budget(self, job: PlaybackJob) -> None:
        async with self._budget_condition:
            self._buffered_jobs -= 1
            self._buffered_bytes -= self._job_bytes(job)
            self._buffered_duration_s -= self._job_duration(job)
            if self._buffered_jobs == 0:
                self._buffered_bytes = 0
                self._buffered_duration_s = 0.0
            self._update_budget_metrics()
            self._budget_condition.notify_all()

    def _update_budget_metrics(self) -> None:
        self.metrics.gauge("playback_queue_jobs", self._buffered_jobs)
        self.metrics.gauge("playback_queue_bytes", self._buffered_bytes)
        self.metrics.gauge(
            "playback_queue_duration_s",
            self._buffered_duration_s,
        )

    async def _get_next_job(self) -> PlaybackJob:
        job = await self.queue.get()
        release_task = asyncio.create_task(self._release_budget(job))
        try:
            await asyncio.shield(release_task)
        except asyncio.CancelledError:
            await release_task
            self.queue.task_done()
            raise
        return job

    async def cancel_current(self, *, request_id: str | None = None, reason: str = "barge_in") -> None:
        self.audio_io.clear_playback()
        job = self.current_job
        payload = {
            "request_id": request_id or (job.request_id if job else None),
            "reason": reason,
            "timestamp": time.time(),
        }
        add_conversation_id(payload, job.conversation_id if job else None)
        await self.emitter.emit(
            AUDIO_PLAYBACK_CANCELLED,
            payload,
            priority=0.8,
            ttl_ms=30000,
        )

    async def run(self) -> None:
        print("[audio_service] playback worker started")
        while True:
            job = await self._get_next_job()
            self.current_job = job
            try:
                await self._play_job(job)
            finally:
                self.current_job = None
                self._enqueued_at.pop(id(job), None)
                self.queue.task_done()

    async def _play_job(self, job: PlaybackJob) -> None:
        print(
            "[audio_service] playback worker got job:",
            job.request_id,
            job.audio.shape,
        )
        started_at = time.time()
        enqueued_at = self._enqueued_at.get(id(job))
        if enqueued_at is not None:
            self.metrics.observe_ms(
                "playback_queue_delay_ms",
                (time.perf_counter() - enqueued_at) * 1000.0,
            )
        expected_duration = self._job_duration(job)
        started_payload = {
            "request_id": job.request_id,
            "source": job.source,
            "text": job.text,
            "timestamp": started_at,
            "sample_rate": job.sample_rate,
            "duration": expected_duration,
        }
        add_conversation_id(started_payload, job.conversation_id)
        await self.emitter.emit(
            AUDIO_PLAYBACK_STARTED,
            started_payload,
            priority=0.7,
            ttl_ms=30000,
        )
        speaking_payload = {
            "request_id": job.request_id,
            "source": "audio_playback",
            "text": job.text,
        }
        add_conversation_id(speaking_payload, job.conversation_id)
        await self.emitter.emit(
            DIALOGUE_ZERO_STARTED_SPEAKING,
            speaking_payload,
            priority=0.7,
            ttl_ms=30000,
        )
        self.audio_io.playback_started_event.clear()
        self.audio_io.playback_finished_event.clear()
        self.audio_io.enqueue_playback(job.audio)
        print("[audio_service] sent job to audio_io")
        await self.audio_io.playback_started_event.wait()
        if enqueued_at is not None:
            self.metrics.observe_ms(
                "first_audio_latency_ms",
                (time.perf_counter() - enqueued_at) * 1000.0,
            )
        self.metrics.increment("playback_jobs_started")
        await self.audio_io.playback_finished_event.wait()
        finished_at = time.time()
        finished_payload = {
            "request_id": job.request_id,
            "source": job.source,
            "text": job.text,
            "timestamp": finished_at,
            "duration": finished_at - started_at,
        }
        add_conversation_id(finished_payload, job.conversation_id)
        await self.emitter.emit(
            AUDIO_PLAYBACK_FINISHED,
            finished_payload,
            priority=0.7,
            ttl_ms=30000,
        )
        finished_speaking_payload = {
            "request_id": job.request_id,
            "source": "audio_playback",
            "text": job.text,
        }
        add_conversation_id(finished_speaking_payload, job.conversation_id)
        await self.emitter.emit(
            DIALOGUE_ZERO_FINISHED_SPEAKING,
            finished_speaking_payload,
            priority=0.7,
            ttl_ms=30000,
        )


async def playback_event_listener(
    *,
    listener: GatewayListener,
    playback: PlaybackManager,
    output_sample_rate: int,
    output_channels: int,
) -> None:
    async for event in listener.events():
        payload = event.get("payload") or {}
        print("[audio_service] play_request payload keys:", payload.keys())
        try:
            job = playback_job_from_payload(
                payload,
                output_sample_rate=output_sample_rate,
                output_channels=output_channels,
            )
            print("[audio_service] decoded playback job:", job.request_id, job.audio.shape, job.sample_rate)
            await playback.enqueue(job)
            print("[audio_service] playback job enqueued")
        except Exception as exc:
            print(f"[audio_service] bad playback request: {exc!r}")


def playback_job_from_payload(
    payload: dict[str, Any],
    *,
    output_sample_rate: int,
    output_channels: int,
) -> PlaybackJob:
    request_id = str(payload.get("request_id") or f"play_{uuid.uuid4().hex[:12]}")
    text = payload.get("text")
    source = payload.get("source") or "tts"
    if "audio_b64" in payload:
        raw = base64.b64decode(payload["audio_b64"])
        fmt = (payload.get("format") or "wav").lower()
        if fmt != "wav":
            raise ValueError(f"unsupported audio_b64 format: {fmt}")
        audio, sr = wav_bytes_to_float32(raw)
    elif "path" in payload:
        audio, sr = wav_file_to_float32(str(payload["path"]))
    else:
        raise ValueError("audio.play_request requires audio_b64 or path")
    if sr != output_sample_rate:
        audio = resample_audio(audio, sr, output_sample_rate)
        sr = output_sample_rate
    audio = ensure_channels(audio, output_channels)
    return PlaybackJob(
        request_id=request_id,
        audio=audio,
        sample_rate=sr,
        conversation_id=conversation_id_from_payload(payload),
        text=text,
        source=source,
        metadata={k: v for k, v in payload.items() if k not in {"audio_b64"}},
    )


def conversation_id_from_payload(payload: dict[str, Any]) -> str | None:
    conversation_id = payload.get("conversation_id")
    if conversation_id is None:
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            conversation_id = metadata.get("conversation_id")
    if conversation_id is None:
        return None
    normalized = str(conversation_id).strip()
    return normalized or None


def add_conversation_id(payload: dict[str, Any], conversation_id: str | None) -> None:
    if conversation_id:
        payload["conversation_id"] = conversation_id


def wav_file_to_float32(path: str) -> tuple[np.ndarray, int]:
    with open(path, "rb") as f:
        return wav_bytes_to_float32(f.read())


def wav_bytes_to_float32(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frame_count = wf.getnframes()
    frames = _wav_data_view(
        data,
        expected_bytes=frame_count * channels * sample_width,
    )
    if sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        audio *= np.float32(1.0 / 32768.0)
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32)
        audio *= np.float32(1.0 / 2147483648.0)
    elif sample_width == 1:
        audio = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        audio -= np.float32(128.0)
        audio *= np.float32(1.0 / 128.0)
    else:
        raise ValueError(f"unsupported WAV sample width: {sample_width}")
    if channels > 1:
        audio = audio.reshape(-1, channels)
    return audio, sample_rate


def _wav_data_view(data: bytes, *, expected_bytes: int) -> memoryview:
    view = memoryview(data)
    if len(view) < 12 or view[:4] != b"RIFF" or view[8:12] != b"WAVE":
        raise ValueError("invalid WAV container")

    offset = 12
    while offset + 8 <= len(view):
        chunk_id = view[offset:offset + 4]
        chunk_size = struct.unpack_from("<I", view, offset + 4)[0]
        payload_start = offset + 8
        payload_end = payload_start + chunk_size
        if payload_end > len(view):
            raise ValueError("truncated WAV chunk")
        if chunk_id == b"data":
            if chunk_size < expected_bytes:
                raise ValueError("truncated WAV audio data")
            return view[payload_start:payload_start + expected_bytes]
        offset = payload_end + (chunk_size & 1)

    raise ValueError("WAV data chunk not found")
