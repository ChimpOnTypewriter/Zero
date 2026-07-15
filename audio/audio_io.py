from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import sounddevice as sd

from .metrics import StageMetrics


_RESAMPLE_CHUNK_SIZE = 32 * 1024


@dataclass(slots=True)
class AudioFrame:
    audio: np.ndarray
    captured_at: float
    sample_rate: int
    channels: int


class FullDuplexAudioIO:
    """Owns the full-duplex sounddevice stream."""

    def __init__(
        self,
        *,
        input_queue: asyncio.Queue[AudioFrame],
        loop: asyncio.AbstractEventLoop,
        device: int | str | tuple[Any, Any] | None,
        sample_rate: int,
        input_channels: int,
        output_channels: int,
        block_ms: int,
        playback_gain: float = 1.0,
        capture_playback_reference: bool = True,
        metrics: StageMetrics | None = None,
    ):
        self.input_queue = input_queue
        self.loop = loop
        self.device = device
        self.sample_rate = sample_rate
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.blocksize = int(sample_rate * block_ms / 1000)
        self.playback_gain = playback_gain
        self.capture_playback_reference = capture_playback_reference
        self.metrics = metrics or StageMetrics("audio_io")
        self.stream = None

        self._playback_chunks: deque[np.ndarray] = deque()
        self._current_chunk: np.ndarray | None = None
        self._current_offset = 0
        self._is_playing = False
        pending_capacity = max(1, input_queue.maxsize or 1)
        self._pending_input_frames: deque[AudioFrame] = deque(
            maxlen=pending_capacity
        )
        self._input_handoff_lock = threading.Lock()
        self._input_drain_scheduled = False
        self._aec_reference_chunks: deque[tuple[float, np.ndarray]] = deque(
            maxlen=pending_capacity
        )
        self._aec_reference_lock = threading.Lock()

        self.playback_started_event = asyncio.Event()
        self.playback_finished_event = asyncio.Event()
        self.playback_finished_event.set()

    def start(self) -> None:
        self.stream = sd.Stream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=(self.input_channels, self.output_channels),
            dtype="float32",
            blocksize=self.blocksize,
            callback=self._callback,
        )
        self.stream.start()

    def stop(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def enqueue_playback(self, audio: np.ndarray) -> None:
        if not self.is_playing:
            self._clear_aec_references()
        audio = ensure_channels(audio, self.output_channels)
        if not audio.flags.c_contiguous:
            audio = np.ascontiguousarray(audio)
        if self.playback_gain != 1.0:
            audio = np.multiply(
                audio,
                np.float32(self.playback_gain),
                dtype=np.float32,
            )
        self._playback_chunks.append(audio)
        self.playback_finished_event.clear()

    @property
    def is_playing(self) -> bool:
        current_has_audio = (
            self._current_chunk is not None
            and self._current_offset < len(self._current_chunk)
        )
        return self._is_playing or bool(self._playback_chunks) or current_has_audio

    def clear_playback(self) -> None:
        self._playback_chunks.clear()
        self._current_chunk = None
        self._current_offset = 0
        self._is_playing = False
        self._clear_aec_references()
        self.playback_finished_event.set()

    def get_recent_playback_reference(
        self,
        captured_at: float | None = None,
    ) -> np.ndarray | None:
        """Return one output block aligned with a captured input frame."""
        with self._aec_reference_lock:
            if not self._aec_reference_chunks:
                return None
            if captured_at is None:
                return self._aec_reference_chunks[-1][1]
            _, reference = min(
                self._aec_reference_chunks,
                key=lambda item: abs(item[0] - captured_at),
            )
            return reference

    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        if status:
            self.metrics.increment("stream_status_events")
            print(f"[audio_service] stream status: {status}")

        captured_at = time.time()
        frame = AudioFrame(
            audio=np.array(indata, dtype=np.float32, copy=True),
            captured_at=captured_at,
            sample_rate=self.sample_rate,
            channels=self.input_channels,
        )
        self._handoff_input_frame(frame)
        wrote_playback = self._fill_output(outdata, frames)
        if wrote_playback and self.capture_playback_reference:
            reference = np.array(outdata, dtype=np.float32, copy=True)
            with self._aec_reference_lock:
                self._aec_reference_chunks.append((captured_at, reference))

    def _handoff_input_frame(self, frame: AudioFrame) -> None:
        should_schedule = False
        with self._input_handoff_lock:
            if (
                self._pending_input_frames.maxlen is not None
                and len(self._pending_input_frames)
                >= self._pending_input_frames.maxlen
            ):
                self.metrics.increment("capture_handoff_drops")
            self._pending_input_frames.append(frame)
            self.metrics.gauge(
                "capture_handoff_depth",
                len(self._pending_input_frames),
            )
            if not self._input_drain_scheduled:
                self._input_drain_scheduled = True
                should_schedule = True
        if not should_schedule:
            return
        try:
            self.loop.call_soon_threadsafe(self._drain_input_frames)
        except RuntimeError:
            with self._input_handoff_lock:
                self._input_drain_scheduled = False

    def _drain_input_frames(self) -> None:
        with self._input_handoff_lock:
            frames = tuple(self._pending_input_frames)
            self._pending_input_frames.clear()
            self._input_drain_scheduled = False

        for frame in frames:
            if self.input_queue.full():
                try:
                    self.input_queue.get_nowait()
                    self.metrics.increment("capture_queue_drops")
                except asyncio.QueueEmpty:
                    pass
            try:
                self.input_queue.put_nowait(frame)
            except asyncio.QueueFull:
                self.metrics.increment("capture_queue_drops")
                pass
        self.metrics.gauge("capture_queue_depth", self.input_queue.qsize())

    def _clear_aec_references(self) -> None:
        with self._aec_reference_lock:
            self._aec_reference_chunks.clear()

    def _fill_output(self, outdata, frames: int) -> bool:
        outdata.fill(0.0)
        write_pos = 0
        wrote_playback = False

        while write_pos < frames:
            if (
                self._current_chunk is not None
                and self._current_offset >= len(self._current_chunk)
            ):
                self._current_chunk = None
                self._current_offset = 0

            if self._current_chunk is None:
                if self._playback_chunks:
                    self._current_chunk = self._playback_chunks.popleft()
                    self._current_offset = 0

                    if not self._is_playing:
                        self._is_playing = True
                        self.loop.call_soon_threadsafe(self.playback_started_event.set)
                else:
                    if self._is_playing:
                        self._is_playing = False
                        self.loop.call_soon_threadsafe(self.playback_finished_event.set)
                    break

            if self._current_chunk is None:
                break

            remaining_out = frames - write_pos
            remaining_chunk = len(self._current_chunk) - self._current_offset
            n = min(remaining_out, remaining_chunk)

            chunk = self._current_chunk[
                self._current_offset:self._current_offset + n, :
            ]
            outdata[write_pos:write_pos + n, :] = chunk
            wrote_playback = True
            write_pos += n
            self._current_offset += n

        if (
            self._current_chunk is not None
            and self._current_offset >= len(self._current_chunk)
            and not self._playback_chunks
        ):
            self._current_chunk = None
            self._current_offset = 0
            if self._is_playing:
                self._is_playing = False
                self.loop.call_soon_threadsafe(
                    self.playback_finished_event.set
                )

        return wrote_playback


def ensure_channels(audio: np.ndarray, channels: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim == 1:
        if channels == 1:
            return audio.reshape(-1, 1)
        return np.repeat(audio.reshape(-1, 1), channels, axis=1)

    if audio.shape[1] == channels:
        return audio
    if audio.shape[1] > channels:
        return audio[:, :channels]

    repeats = channels - audio.shape[1]
    extras = np.repeat(audio[:, -1:], repeats, axis=1)
    return np.concatenate([audio, extras], axis=1)


def convert_to_16k_mono(
    audio: np.ndarray,
    *,
    input_sample_rate: int,
    model_sample_rate: int = 16000,
) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio.reshape(-1)

    if input_sample_rate == model_sample_rate:
        return np.ascontiguousarray(mono, dtype=np.float32)

    if input_sample_rate == 48000 and model_sample_rate == 16000:
        mono = simple_lowpass_3tap(mono)
        return np.ascontiguousarray(mono[::3], dtype=np.float32)

    return resample_audio(mono, input_sample_rate, model_sample_rate).reshape(-1)


def resample_audio(audio: np.ndarray, input_sample_rate: int, output_sample_rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if input_sample_rate == output_sample_rate:
        return np.ascontiguousarray(audio, dtype=np.float32)

    if audio.ndim == 1:
        return _resample_1d(audio, input_sample_rate, output_sample_rate)

    out_len = _resampled_length(
        audio.shape[0],
        input_sample_rate,
        output_sample_rate,
    )
    output = np.empty((out_len, audio.shape[1]), dtype=np.float32)
    for channel in range(audio.shape[1]):
        _resample_1d_into(
            audio[:, channel],
            output[:, channel],
            input_sample_rate,
            output_sample_rate,
        )
    return output


def _resample_1d(x: np.ndarray, input_sample_rate: int, output_sample_rate: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros((0,), dtype=np.float32)
    out_len = _resampled_length(
        x.shape[0],
        input_sample_rate,
        output_sample_rate,
    )
    output = np.empty((out_len,), dtype=np.float32)
    _resample_1d_into(
        x,
        output,
        input_sample_rate,
        output_sample_rate,
    )
    return output


def _resampled_length(
    input_length: int,
    input_sample_rate: int,
    output_sample_rate: int,
) -> int:
    if input_sample_rate <= 0 or output_sample_rate <= 0:
        raise ValueError("sample rates must be positive")
    if input_length <= 0:
        return 0
    return max(
        1,
        int(input_length * output_sample_rate / input_sample_rate),
    )


def _resample_1d_into(
    x: np.ndarray,
    output: np.ndarray,
    input_sample_rate: int,
    output_sample_rate: int,
) -> None:
    if output.size == 0:
        return
    if x.size == 1:
        output.fill(x[0])
        return

    scale = x.shape[0] / float(output.shape[0])
    for start in range(0, output.shape[0], _RESAMPLE_CHUNK_SIZE):
        end = min(output.shape[0], start + _RESAMPLE_CHUNK_SIZE)
        positions = np.arange(start, end, dtype=np.float64)
        positions *= scale
        left = positions.astype(np.intp)
        positions -= left
        fraction = positions.astype(np.float32)
        right = np.minimum(left + 1, x.shape[0] - 1)
        values = x[left]
        delta = x[right]
        delta -= values
        delta *= fraction
        values += delta
        output[start:end] = values


def simple_lowpass_3tap(x: np.ndarray) -> np.ndarray:
    if x.size < 3:
        return x
    y = np.empty_like(x)
    y[0] = x[0]
    y[-1] = x[-1]
    y[1:-1] = (x[:-2] + x[1:-1] * 2.0 + x[2:]) * 0.25
    return y


def concatenate_audio(chunks: list[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    audio = np.concatenate(chunks)
    return np.ascontiguousarray(audio, dtype=np.float32)
