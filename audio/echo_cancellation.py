from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Protocol

import numpy as np

from .metrics import StageMetrics
from .pcm import float32_to_pcm16_bytes, pcm16_bytes_to_float32


class EchoCanceller(Protocol):
    requires_reference: bool

    def process(
        self,
        mic_16k: np.ndarray,
        ref_16k: np.ndarray | None = None,
    ) -> np.ndarray:
        ...


class NoOpEchoCanceller:
    """No echo cancellation. Useful baseline and fallback."""

    requires_reference = False

    def process(
        self,
        mic_16k: np.ndarray,
        ref_16k: np.ndarray | None = None,
    ) -> np.ndarray:
        return mic_16k


class TenMsFrameAdapter:
    """Converts arbitrary 16 kHz mono chunks into 10 ms frames."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 10,
        on_allocation: Callable[[], None] | None = None,
    ):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self._on_allocation = on_allocation
        self._buffer = np.empty(
            (max(self.frame_samples * 4, 1),),
            dtype=np.float32,
        )
        self._start = 0
        self._size = 0
        self.growth_allocations = 0

    def reset(self) -> None:
        self._start = 0
        self._size = 0

    def push(self, audio: np.ndarray) -> list[np.ndarray]:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return []

        self._ensure_append_capacity(audio.size)
        write_at = self._start + self._size
        self._buffer[write_at:write_at + audio.size] = audio
        self._size += audio.size

        frame_count = self._size // self.frame_samples
        frames = [
            self._buffer[
                self._start + index * self.frame_samples:
                self._start + (index + 1) * self.frame_samples
            ]
            for index in range(frame_count)
        ]
        consumed = frame_count * self.frame_samples
        self._start += consumed
        self._size -= consumed
        if self._size == 0:
            self._start = 0

        return frames

    @property
    def buffered_samples(self) -> int:
        return self._size

    def _ensure_append_capacity(self, incoming: int) -> None:
        tail_space = self._buffer.size - (self._start + self._size)
        if tail_space >= incoming:
            return
        required = self._size + incoming
        if required <= self._buffer.size:
            if self._size:
                self._buffer[:self._size] = self._buffer[
                    self._start:self._start + self._size
                ]
            self._start = 0
            return

        capacity = max(self._buffer.size * 2, required)
        replacement = np.empty((capacity,), dtype=np.float32)
        if self._size:
            replacement[:self._size] = self._buffer[
                self._start:self._start + self._size
            ]
        self._buffer = replacement
        self._start = 0
        self.growth_allocations += 1
        if self._on_allocation is not None:
            self._on_allocation()


class WebRTCEchoCanceller:
    """Thin wrapper around python-webrtc-audio-processing."""

    requires_reference = True

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        enable_ns: bool = False,
        enable_agc: bool = False,
        metrics: StageMetrics | None = None,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.metrics = metrics or StageMetrics("webrtc_aec")
        allocation_counter = lambda: self.metrics.increment(
            "aec_adapter_growth_allocations"
        )
        self.mic_adapter = TenMsFrameAdapter(
            sample_rate=sample_rate,
            frame_ms=10,
            on_allocation=allocation_counter,
        )
        self.ref_adapter = TenMsFrameAdapter(
            sample_rate=sample_rate,
            frame_ms=10,
            on_allocation=allocation_counter,
        )
        self._zero_frame = np.zeros(
            (self.mic_adapter.frame_samples,),
            dtype=np.float32,
        )

        try:
            from .webrtc.webrtc_audio_processing import AudioProcessingModule
        except Exception as exc:
            raise RuntimeError(
                "Could not import python-webrtc-audio-processing. "
                "Install/build the bindings or use --aec none."
            ) from exc

        try:
            self.apm = AudioProcessingModule(
                aec_type=2,
                enable_ns=enable_ns,
                agc_type=1 if enable_agc else 0,
                enable_vad=False,
            )
        except TypeError:
            self.apm = AudioProcessingModule(
                2,
                enable_ns,
                1 if enable_agc else 0,
                False,
            )

        self.apm.set_stream_format(
            sample_rate,
            channels,
            sample_rate,
            channels,
        )
        self.apm.set_reverse_stream_format(sample_rate, channels)
        self._reverse_call = self._bind_method(
            ("process_reverse_stream", "process_reverse"),
            returns_audio=False,
        )
        self._stream_call = self._bind_method(
            ("process_stream", "process"),
            returns_audio=True,
        )

    def reset(self) -> None:
        self.mic_adapter.reset()
        self.ref_adapter.reset()

    def process(
        self,
        mic_16k: np.ndarray,
        ref_16k: np.ndarray | None = None,
    ) -> np.ndarray:
        mic_16k = np.asarray(mic_16k, dtype=np.float32).reshape(-1)
        if mic_16k.size == 0:
            return mic_16k

        if ref_16k is None or np.asarray(ref_16k).size == 0:
            return mic_16k

        with self.metrics.timer("aec_process_ms"):
            return self._process_frames(mic_16k, ref_16k)

    def _process_frames(
        self,
        mic_16k: np.ndarray,
        ref_16k: np.ndarray,
    ) -> np.ndarray:
        mic_frames = self.mic_adapter.push(mic_16k)
        ref_frames = self.ref_adapter.push(ref_16k)

        if not mic_frames:
            return np.zeros((0,), dtype=np.float32)

        cleaned = np.empty(
            (len(mic_frames) * self.mic_adapter.frame_samples,),
            dtype=np.float32,
        )

        for i, mic_frame in enumerate(mic_frames):
            if i < len(ref_frames):
                ref_frame = ref_frames[i]
            elif ref_frames:
                ref_frame = ref_frames[-1]
            else:
                ref_frame = self._zero_frame

            ref_pcm = float32_to_pcm16_bytes(ref_frame)
            mic_pcm = float32_to_pcm16_bytes(mic_frame)

            self._reverse_call(ref_pcm)
            cleaned_pcm = self._stream_call(mic_pcm)
            start = i * self.mic_adapter.frame_samples
            pcm16_bytes_to_float32(
                cleaned_pcm,
                out=cleaned[start:start + self.mic_adapter.frame_samples],
            )

        self.metrics.increment("aec_frames", len(mic_frames))
        return cleaned

    def _bind_method(
        self,
        names: tuple[str, ...],
        *,
        returns_audio: bool,
    ):
        method = next(
            (
                getattr(self.apm, name)
                for name in names
                if getattr(self.apm, name, None) is not None
            ),
            None,
        )
        if method is None:
            if returns_audio:
                return lambda data: data
            return lambda data: None

        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            parameters = {}

        if "sample_rate" in parameters or "channels" in parameters:
            call = lambda data: method(
                data,
                sample_rate=self.sample_rate,
                channels=self.channels,
            )
        else:
            call = method

        if not returns_audio:
            return call

        def process(data: bytes) -> bytes:
            result = call(data)

            if isinstance(result, bytes):
                return result
            if isinstance(result, bytearray):
                return bytes(result)
            if isinstance(result, np.ndarray):
                return np.asarray(result, dtype=np.int16).tobytes()
            return data

        return process
