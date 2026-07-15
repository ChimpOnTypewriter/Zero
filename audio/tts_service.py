#!/usr/bin/env python3
"""
tts_service.py

Minimal Piper TTS service for Zero.

Responsibilities:
- Listen for tts.say events from the gateway.
- Synthesize speech with Piper's Python API.
- Emit audio.play_request with WAV audio for audio_service playback.

Design:
    tts.say
        -> PiperVoice.synthesize(...)
        -> audio.play_request

Audio service owns actual playback. This service only creates audio.

Expected tts.say payload:
{
    "text": "Hello, I am Zero.",
    "request_id": "demo_001",
    "voice": "default",
    "speaker_id": null
}

audio.play_request payload:
{
    "request_id": "...",
    "source": "tts_service",
    "text": "...",
    "format": "wav",
    "audio_b64": "..."
}
"""

from __future__ import annotations

import argparse
from ..config import get, path
import asyncio
import base64
import io
import time
import uuid
import wave
from dataclasses import dataclass
from typing import Any

from ..core.event_types import TTS_SAY, TTS_SYNTHESIS_STARTED , TTS_SYNTHESIS_FINISHED, TTS_SYNTHESIS_ERROR, AUDIO_PLAY_REQUEST
from .gateway_transport import (
    GatewayEmitter as SharedGatewayEmitter,
    GatewayListener as SharedGatewayListener,
)
from .metrics import StageMetrics, metrics_log_loop



@dataclass(slots=True)
class SayRequest:
    request_id: str
    text: str
    conversation_id: str | None = None
    voice: str | None = None
    speaker_id: int | None = None
    length_scale: float | None = None
    noise_scale: float | None = None
    noise_w: float | None = None
    sentence_silence: float | None = None
    metadata: dict[str, Any] | None = None


class GatewayEmitter(SharedGatewayEmitter):
    def __init__(
        self,
        gateway_url: str | None,
        *,
        source: str = "tts_service",
        **kwargs,
    ):
        super().__init__(gateway_url, source=source, **kwargs)


class GatewayListener(SharedGatewayListener):
    def __init__(
        self,
        gateway_url: str | None,
        *,
        pattern: str = TTS_SAY,
        source: str = "tts_service",
        **kwargs,
    ):
        super().__init__(
            gateway_url,
            pattern=pattern,
            source=source,
            **kwargs,
        )


class PiperSynthesizer:
    """
    Piper Python API wrapper.

    Typical Piper API:
        from piper.voice import PiperVoice
        voice = PiperVoice.load(model_path, config_path=None)
        voice.synthesize(text, wave_file, speaker_id=...)

    Some Piper builds expose slightly different keyword options, so this wrapper
    tries the richer call first and falls back to the minimal call.
    """

    def __init__(
        self,
        *,
        model_path: str,
        config_path: str | None = None,
        default_speaker_id: int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
        sentence_silence: float | None = None,
    ):
        from piper.voice import PiperVoice

        self.voice = PiperVoice.load(model_path, config_path=config_path)
        self.default_speaker_id = default_speaker_id
        self.length_scale = length_scale
        self.noise_scale = noise_scale
        self.noise_w = noise_w
        self.sentence_silence = sentence_silence

    def synthesize_wav_bytes(self, request: SayRequest) -> bytes:
        speaker_id = (
            request.speaker_id
            if request.speaker_id is not None
            else self.default_speaker_id
        )

        length_scale = (
            request.length_scale
            if request.length_scale is not None
            else self.length_scale
        )
        noise_scale = (
            request.noise_scale
            if request.noise_scale is not None
            else self.noise_scale
        )
        noise_w = (
            request.noise_w
            if request.noise_w is not None
            else self.noise_w
        )
        sentence_silence = (
            request.sentence_silence
            if request.sentence_silence is not None
            else self.sentence_silence
        )

        buf = io.BytesIO()

        # Piper writes WAV frames into an already-open wave file.
        with wave.open(buf, "wb") as wav_file:
            kwargs: dict[str, Any] = {}
            if speaker_id is not None:
                kwargs["speaker_id"] = speaker_id
            if length_scale is not None:
                kwargs["length_scale"] = length_scale
            if noise_scale is not None:
                kwargs["noise_scale"] = noise_scale
            if noise_w is not None:
                kwargs["noise_w"] = noise_w
            if sentence_silence is not None:
                kwargs["sentence_silence"] = sentence_silence
            wav_params_set = False
            for i, audio_chunk in enumerate(self.voice.synthesize(request.text, **kwargs)):
                if not wav_params_set:
                    wav_file.setframerate(audio_chunk.sample_rate)
                    wav_file.setsampwidth(audio_chunk.sample_width)
                    wav_file.setnchannels(audio_chunk.sample_channels)
                    wav_params_set = True
                wav_file.writeframes(audio_chunk.audio_int16_bytes)
        
        buf.seek(0)
        return buf.getvalue()


class TTSService:
    def __init__(
        self,
        *,
        listener: GatewayListener,
        emitter: GatewayEmitter,
        synthesizer: PiperSynthesizer,
        queue_size: int = 8,
        metrics: StageMetrics | None = None,
    ):
        self.listener = listener
        self.emitter = emitter
        self.synthesizer = synthesizer
        self.queue: asyncio.Queue[SayRequest] = asyncio.Queue(maxsize=queue_size)
        self.metrics = metrics or StageMetrics("tts_service")

    async def run(self) -> None:
        listener_task = asyncio.create_task(self.listen_loop())
        worker_task = asyncio.create_task(self.worker_loop())

        try:
            await asyncio.gather(listener_task, worker_task)
        finally:
            listener_task.cancel()
            worker_task.cancel()

    async def listen_loop(self) -> None:
        async for event in self.listener.events():
            payload = event.get("payload") or {}

            try:
                request = parse_say_request(payload, fallback_request_id=event.get("id"))
            except Exception as exc:
                error_payload = {
                    "request_id": payload.get("request_id"),
                    "error": repr(exc),
                    "stage": "parse",
                }
                add_conversation_id(error_payload, payload.get("conversation_id"))
                await self.emitter.emit(
                    TTS_SYNTHESIS_ERROR,
                    error_payload,
                    priority=0.9,
                    ttl_ms=30000,
                )
                continue

            try:
                self.queue.put_nowait(request)
                self.metrics.gauge("tts_queue_depth", self.queue.qsize())
            except asyncio.QueueFull:
                self.metrics.increment("tts_queue_drops")
                error_payload = {
                    "request_id": request.request_id,
                    "error": "tts queue full",
                    "stage": "queue",
                }
                add_conversation_id(error_payload, request.conversation_id)
                await self.emitter.emit(
                    TTS_SYNTHESIS_ERROR,
                    error_payload,
                    priority=0.9,
                    ttl_ms=30000,
                )

    async def worker_loop(self) -> None:
        while True:
            request = await self.queue.get()
            self.metrics.gauge("tts_queue_depth", self.queue.qsize())
            started_at = time.time()

            started_payload = {
                "request_id": request.request_id,
                "text": request.text,
                "voice": request.voice,
                "timestamp": started_at,
            }
            add_conversation_id(started_payload, request.conversation_id)
            await self.emitter.emit(
                TTS_SYNTHESIS_STARTED,
                started_payload,
                priority=0.6,
                ttl_ms=30000,
            )

            synthesis_started = time.perf_counter()
            try:
                wav_bytes = await asyncio.to_thread(
                    self.synthesizer.synthesize_wav_bytes,
                    request,
                )
                if len(wav_bytes) <= 44:
                    raise RuntimeError(f"Piper produced empty WAV: {len(wav_bytes)} bytes")
            except Exception as exc:
                error_payload = {
                    "request_id": request.request_id,
                    "text": request.text,
                    "error": repr(exc),
                    "stage": "synthesis",
                }
                add_conversation_id(error_payload, request.conversation_id)
                await self.emitter.emit(
                    TTS_SYNTHESIS_ERROR,
                    error_payload,
                    priority=0.9,
                    ttl_ms=30000,
                )
                self.metrics.increment("tts_synthesis_errors")
                self.queue.task_done()
                continue
            finally:
                self.metrics.observe_ms(
                    "tts_synthesis_ms",
                    (time.perf_counter() - synthesis_started) * 1000.0,
                )

            finished_at = time.time()
            wav_size = len(wav_bytes)
            with self.metrics.timer("tts_base64_encode_ms"):
                audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
            del wav_bytes

            finished_payload = {
                "request_id": request.request_id,
                "text": request.text,
                "voice": request.voice,
                "timestamp": finished_at,
                "duration": finished_at - started_at,
                "bytes": wav_size,
            }
            add_conversation_id(finished_payload, request.conversation_id)
            await self.emitter.emit(
                TTS_SYNTHESIS_FINISHED,
                finished_payload,
                priority=0.6,
                ttl_ms=30000,
            )

            play_payload = {
                "request_id": request.request_id,
                "source": "tts_service",
                "text": request.text,
                "format": "wav",
                "audio_b64": audio_b64,
                "metadata": request.metadata or {},
            }
            add_conversation_id(play_payload, request.conversation_id)
            await self.emitter.emit(
                AUDIO_PLAY_REQUEST,
                play_payload,
                priority=0.7,
                ttl_ms=60000,
            )
            del play_payload
            del audio_b64
            self.metrics.increment("tts_requests_completed")
            self.queue.task_done()


def parse_say_request(
    payload: dict[str, Any],
    *,
    fallback_request_id: str | None = None,
) -> SayRequest:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise ValueError("tts.say payload requires non-empty text")

    request_id = str(
        payload.get("request_id")
        or fallback_request_id
        or f"tts_{uuid.uuid4().hex[:12]}"
    )

    speaker_id = payload.get("speaker_id")
    if speaker_id is not None:
        speaker_id = int(speaker_id)

    def optional_float(name: str) -> float | None:
        value = payload.get(name)
        if value is None:
            return None
        return float(value)

    return SayRequest(
        request_id=request_id,
        text=text,
        conversation_id=optional_string(payload.get("conversation_id")),
        voice=payload.get("voice"),
        speaker_id=speaker_id,
        length_scale=optional_float("length_scale"),
        noise_scale=optional_float("noise_scale"),
        noise_w=optional_float("noise_w"),
        sentence_silence=optional_float("sentence_silence"),
        metadata={
            k: v
            for k, v in payload.items()
            if k not in {
                "text",
                "request_id",
                "voice",
                "speaker_id",
                "length_scale",
                "noise_scale",
                "noise_w",
                "sentence_silence",
            }
        },
    )


def optional_string(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def add_conversation_id(payload: dict[str, Any], conversation_id: str | None) -> None:
    if conversation_id:
        payload["conversation_id"] = conversation_id


async def emit_test_say(
    *,
    emitter: GatewayEmitter,
    text: str,
    request_id: str | None = None,
) -> None:
    await emitter.emit(
        TTS_SAY,
        {
            "request_id": request_id or f"test_{uuid.uuid4().hex[:8]}",
            "text": text,
            "source": "tts_service_test",
        },
        priority=0.7,
        ttl_ms=30000,
    )


async def main_async(args) -> None:
    metrics = StageMetrics("tts_service")
    emitter = GatewayEmitter(
        args.gateway,
        source="tts_service",
        queue_size=getattr(args, "gateway_queue_size", 16),
    )
    listener = GatewayListener(args.gateway, pattern=TTS_SAY, source="tts_service")

    synthesizer = PiperSynthesizer(
        model_path=args.model,
        config_path=args.config,
        default_speaker_id=args.speaker_id,
        length_scale=args.length_scale,
        noise_scale=args.noise_scale,
        noise_w=args.noise_w,
        sentence_silence=args.sentence_silence,
    )

    print(f"[tts_service] loaded Piper model: {args.model}")

    if args.say:
        await emit_test_say(
            emitter=emitter,
            text=args.say,
            request_id=args.request_id,
        )
        #await emitter.close()
        #await listener.close()
        #return

    service = TTSService(
        listener=listener,
        emitter=emitter,
        synthesizer=synthesizer,
        queue_size=args.queue_size,
        metrics=metrics,
    )
    metrics_task = (
        asyncio.create_task(
            metrics_log_loop(
                metrics,
                interval_s=getattr(args, "metrics_log_interval_s", 0.0),
            ),
            name="tts-metrics-log",
        )
        if getattr(args, "metrics_log_interval_s", 0.0) > 0
        else None
    )

    try:
        print(f"[tts_service] listening for {TTS_SAY}")
        await service.run()
    finally:
        if metrics_task is not None:
            metrics_task.cancel()
            await asyncio.gather(metrics_task, return_exceptions=True)
        await emitter.close()
        await listener.close()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--gateway", default=get("services.gateway.ws_url"))
    parser.add_argument("--gateway-queue-size", type=int, default=16)
    parser.add_argument("--metrics-log-interval-s", type=float, default=0.0)

    parser.add_argument("--model", default=path("models.tts.model"), help="Path to Piper .onnx model")
    parser.add_argument("--config", default=get("models.tts.config"), help="Optional Piper .json config")
    parser.add_argument("--speaker-id", type=int, default=get("tts.speaker_id"))

    parser.add_argument("--length-scale", type=float, default=get("tts.length_scale"))
    parser.add_argument("--noise-scale", type=float, default=get("tts.noise_scale"))
    parser.add_argument("--noise-w", type=float, default=get("tts.noise_w"))
    parser.add_argument("--sentence-silence", type=float, default=get("tts.sentence_silence"))

    parser.add_argument("--queue-size", type=int, default=get("tts.queue_size"))

    # Convenience test path:
    #   python tts_service.py --model voice.onnx --say "Hello from Zero."
    parser.add_argument("--say", default=None)
    parser.add_argument("--request-id", default=None)

    return parser.parse_args()


def main():
    asyncio.run(main_async(parse_args()))


if __name__ == "__main__":
    main()
