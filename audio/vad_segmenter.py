from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..core.event_types import (
    AUDIO_SERVICE_ERROR,
    AUDIO_USER_STARTED_SPEAKING,
    AUDIO_USER_STOPPED_SPEAKING,
    AUDIO_USER_UTTERANCE_FINAL,
)
from .asr_client import WhisperCppClient, sanitize_asr_metadata
from .audio_io import AudioFrame, concatenate_audio, convert_to_16k_mono
from .playback import GatewayEmitter
from .pcm import pcm16_wav_bytes
from .metrics import StageMetrics
from ..memory.sense_store import AudioSenseStore


@dataclass(slots=True)
class Utterance:
    utterance_id: str
    audio_16k_mono: np.ndarray
    audio_start: float
    audio_end: float
    duration: float
    vad_frames: int
    speech_frames: int


class SileroVAD:
    def __init__(
        self, *, model_repo: str = "snakers4/silero-vad", force_reload: bool = False
    ):
        import torch

        self.torch = torch
        self.model, _utils = torch.hub.load(
            repo_or_dir=model_repo,
            model="silero_vad",
            force_reload=force_reload,
            trust_repo=True,
        )
        self.model.eval()

    def speech_prob(self, audio_16k: np.ndarray) -> float:
        audio_16k = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        with self.torch.no_grad():
            tensor = self.torch.from_numpy(audio_16k)
            return float(self.model(tensor, 16000).item())


class EnergyVAD:
    def __init__(self, *, threshold: float = 0.012):
        self.threshold = threshold

    def speech_prob(self, audio_16k: np.ndarray) -> float:
        audio_16k = np.asarray(audio_16k, dtype=np.float32)
        rms = float(np.sqrt(np.mean(np.square(audio_16k)) + 1e-12))
        return min(1.0, rms / max(self.threshold, 1e-6))


class AudioSegmenter:
    def __init__(
        self,
        *,
        emitter: GatewayEmitter,
        asr: WhisperCppClient,
        vad,
        input_sample_rate: int = 48000,
        model_sample_rate: int = 16000,
        frame_ms: int = 32,
        pre_roll_ms: int = 500,
        start_threshold: float = 0.60,
        end_threshold: float = 0.35,
        start_trigger_ms: int = 96,
        end_silence_ms: int = 700,
        min_speech_ms: int = 250,
        max_utterance_ms: int = 15000,
        language: str | None = None,
        asr_prompt: str | None = None,
        emit_dialogue: bool = False,
        asr_queue_size: int = 4,
        sense_store: AudioSenseStore | None = None,
        save_utterance_audio: bool = False,
        save_transcripts: bool = False,
        metrics: StageMetrics | None = None,
    ):
        self.emitter = emitter
        self.asr = asr
        self.vad = vad
        self.input_sample_rate = input_sample_rate
        self.model_sample_rate = model_sample_rate
        self.frame_ms = frame_ms
        self.start_threshold = start_threshold
        self.end_threshold = end_threshold
        self.start_trigger_ms = start_trigger_ms
        self.end_silence_ms = end_silence_ms
        self.min_speech_ms = min_speech_ms
        self.max_utterance_ms = max_utterance_ms
        self.language = language
        self.asr_prompt = asr_prompt
        # Retain the constructor argument for compatibility. Dialogue promotion
        # is owned exclusively by audio_policy_loop.
        self.emit_dialogue = False
        self.sense_store = sense_store
        self.save_utterance_audio = save_utterance_audio
        self.save_transcripts = save_transcripts
        self.metrics = metrics or StageMetrics("audio_segmenter")
        self._queued_audio_bytes = 0
        self.transcription_queue: asyncio.Queue[Utterance] = asyncio.Queue(
            maxsize=max(1, asr_queue_size)
        )
        self._transcription_task: asyncio.Task[None] | None = None
        self._persistence_tasks: set[asyncio.Task] = set()
        self._closed = False
        pre_roll_frames = max(1, math.ceil(pre_roll_ms / frame_ms))
        self.pre_roll: deque[tuple[np.ndarray, float]] = deque(maxlen=pre_roll_frames)
        self.state = "idle"
        self.utterance_id: str | None = None
        self.utterance_frames: list[np.ndarray] = []
        self.audio_start: float | None = None
        self.speech_trigger_frames = 0
        self.silence_frames = 0
        self.vad_frames = 0
        self.speech_frames = 0

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("audio segmenter is closed")
        if self._transcription_task is None or self._transcription_task.done():
            self._transcription_task = asyncio.create_task(
                self._transcription_worker(),
                name="audio-transcription-worker",
            )

    async def close(self) -> None:
        self._closed = True
        if self._transcription_task is not None:
            self._transcription_task.cancel()
            await asyncio.gather(
                self._transcription_task,
                return_exceptions=True,
            )
            self._transcription_task = None
        if self._persistence_tasks:
            await asyncio.gather(
                *tuple(self._persistence_tasks),
                return_exceptions=True,
            )

    async def process_frame(self, frame: AudioFrame) -> None:
        mono_16k = convert_to_16k_mono(
            frame.audio,
            input_sample_rate=frame.sample_rate,
            model_sample_rate=self.model_sample_rate,
        )
        if mono_16k.size == 0:
            return
        with self.metrics.timer("vad_inference_ms"):
            prob = self.vad.speech_prob(mono_16k)
        now = frame.captured_at
        is_start_speech = prob >= self.start_threshold
        is_continue_speech = prob >= self.end_threshold
        self.vad_frames += 1
        if self.state == "idle":
            self.pre_roll.append((mono_16k, now))
            self.speech_trigger_frames = (
                self.speech_trigger_frames + 1 if is_start_speech else 0
            )
            if self.speech_trigger_frames * self.frame_ms >= self.start_trigger_ms:
                await self._start_utterance(now)
        elif self.state == "speaking":
            self.utterance_frames.append(mono_16k)
            if is_continue_speech:
                self.silence_frames = 0
                self.speech_frames += 1
            else:
                self.silence_frames += 1
            elapsed_ms = self._utterance_elapsed_ms(now)
            silence_ms = self.silence_frames * self.frame_ms
            if elapsed_ms >= self.max_utterance_ms:
                await self._finalize_utterance(now, reason="max_duration")
            elif silence_ms >= self.end_silence_ms:
                await self._finalize_utterance(now, reason="silence")

    async def _start_utterance(self, now: float) -> None:
        self.state = "speaking"
        self.utterance_id = f"utt_{uuid.uuid4().hex[:12]}"
        self.utterance_frames = []
        self.silence_frames = 0
        self.speech_frames = 0
        if self.pre_roll:
            self.audio_start = self.pre_roll[0][1]
            self.utterance_frames.extend([chunk for chunk, _ in self.pre_roll])
        else:
            self.audio_start = now
        self.pre_roll.clear()
        await self.emitter.emit(
            AUDIO_USER_STARTED_SPEAKING,
            {
                "utterance_id": self.utterance_id,
                "audio_start": self.audio_start,
                "timestamp": now,
            },
            priority=0.7,
            ttl_ms=3000,
        )

    async def _finalize_utterance(self, now: float, *, reason: str) -> None:
        if self.state != "speaking" or not self.utterance_id:
            self._reset()
            return
        audio_end = now
        audio_start = self.audio_start or now
        duration = max(0.0, audio_end - audio_start)
        utterance_audio = concatenate_audio(self.utterance_frames)
        utterance_id = self.utterance_id
        vad_frames = self.vad_frames
        speech_frames = self.speech_frames
        await self.emitter.emit(
            AUDIO_USER_STOPPED_SPEAKING,
            {
                "utterance_id": utterance_id,
                "audio_start": audio_start,
                "audio_end": audio_end,
                "duration": duration,
                "reason": reason,
            },
            priority=0.7,
            ttl_ms=5000,
        )
        self._reset()
        if duration < self.min_speech_ms / 1000.0 or utterance_audio.size == 0:
            return
        await self._enqueue_utterance(Utterance(
            utterance_id=utterance_id,
            audio_16k_mono=utterance_audio,
            audio_start=audio_start,
            audio_end=audio_end,
            duration=duration,
            vad_frames=vad_frames,
            speech_frames=speech_frames,
        ))

    async def _enqueue_utterance(self, utterance: Utterance) -> None:
        self.start()
        try:
            self.transcription_queue.put_nowait(utterance)
            self._queued_audio_bytes += int(utterance.audio_16k_mono.nbytes)
            self.metrics.gauge(
                "asr_queue_depth",
                self.transcription_queue.qsize(),
            )
            self.metrics.gauge(
                "asr_queue_bytes",
                self._queued_audio_bytes,
            )
        except asyncio.QueueFull:
            self.metrics.increment("asr_queue_drops")
            await self.emitter.emit(
                AUDIO_SERVICE_ERROR,
                {
                    "utterance_id": utterance.utterance_id,
                    "error": "asr queue full",
                    "stage": "asr_queue",
                },
                priority=0.9,
            )

    async def _transcription_worker(self) -> None:
        while True:
            utterance = await self.transcription_queue.get()
            self._queued_audio_bytes -= int(utterance.audio_16k_mono.nbytes)
            self.metrics.gauge(
                "asr_queue_depth",
                self.transcription_queue.qsize(),
            )
            self.metrics.gauge(
                "asr_queue_bytes",
                max(0, self._queued_audio_bytes),
            )
            try:
                await self._transcribe_and_emit(utterance)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self.emitter.emit(
                    AUDIO_SERVICE_ERROR,
                    {
                        "utterance_id": utterance.utterance_id,
                        "error": repr(exc),
                        "stage": "transcription_worker",
                    },
                    priority=0.9,
                )
            finally:
                self.transcription_queue.task_done()

    async def _run_persistence(self, func, /, *args, **kwargs):
        started = time.perf_counter()
        task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
        self._persistence_tasks.add(task)
        task.add_done_callback(self._persistence_tasks.discard)
        try:
            return await asyncio.shield(task)
        finally:
            self.metrics.observe_ms(
                f"persistence_{func.__name__}_ms",
                (time.perf_counter() - started) * 1000.0,
            )

    async def _transcribe_and_emit(self, utterance: Utterance) -> None:
        wav_bytes = pcm16_wav_bytes(
            utterance.audio_16k_mono, sample_rate=self.model_sample_rate
        )
        started = time.perf_counter()
        try:
            result = await self.asr.transcribe_wav_bytes(
                wav_bytes,
                filename=f"{utterance.utterance_id}.wav",
                language=self.language,
                prompt=self.asr_prompt,
            )
            text = (result.get("text") or "").strip()
        except Exception as exc:
            self.metrics.increment("asr_errors")
            await self.emitter.emit(
                AUDIO_SERVICE_ERROR,
                {
                    "utterance_id": utterance.utterance_id,
                    "error": repr(exc),
                    "stage": "asr",
                },
                priority=0.9,
            )
            return
        finally:
            self.metrics.observe_ms(
                "asr_latency_ms",
                (time.perf_counter() - started) * 1000.0,
            )
        if not text:
            return
        payload = {
            "utterance_id": utterance.utterance_id,
            "request_id": utterance.utterance_id,
            "text": text,
            "audio_start": utterance.audio_start,
            "audio_end": utterance.audio_end,
            "duration": utterance.duration,
            "sample_rate": self.model_sample_rate,
            "vad_frames": utterance.vad_frames,
            "speech_frames": utterance.speech_frames,
            "asr": sanitize_asr_metadata(result),
        }
        audio_artifact_id = None
        if self.sense_store is not None and self.save_utterance_audio:
            try:
                artifact = await self._run_persistence(
                    self.sense_store.put_wav_clip,
                    wav_bytes,
                    utterance_id=utterance.utterance_id,
                    request_id=utterance.utterance_id,
                    text=text,
                    audio_start=utterance.audio_start,
                    audio_end=utterance.audio_end,
                    duration=utterance.duration,
                    sample_rate=self.model_sample_rate,
                )
                audio_artifact_id = artifact.artifact_id
                payload["audio_artifact_id"] = audio_artifact_id
            except Exception as exc:
                print(
                    "[audio_service] failed to save utterance audio "
                    f"utterance={utterance.utterance_id}: {exc!r}"
                )

        if self.sense_store is not None and self.save_transcripts:
            try:
                artifact = await self._run_persistence(
                    self.sense_store.put_transcript,
                    text,
                    utterance_id=utterance.utterance_id,
                    request_id=utterance.utterance_id,
                    audio_artifact_id=audio_artifact_id,
                )
                payload["transcript_artifact_id"] = artifact.artifact_id
            except Exception as exc:
                print(
                    "[audio_service] failed to save transcript "
                    f"utterance={utterance.utterance_id}: {exc!r}"
                )

        await self.emitter.emit(
            AUDIO_USER_UTTERANCE_FINAL, payload, priority=0.8, ttl_ms=30000
        )

    def _utterance_elapsed_ms(self, now: float) -> float:
        if self.audio_start is None:
            return 0.0
        return (now - self.audio_start) * 1000.0

    def _reset(self) -> None:
        self.state = "idle"
        self.utterance_id = None
        self.utterance_frames = []
        self.audio_start = None
        self.speech_trigger_frames = 0
        self.silence_frames = 0
        self.vad_frames = 0
        self.speech_frames = 0
