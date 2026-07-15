from __future__ import annotations

import io
import wave

import numpy as np


def float32_to_pcm16(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    scaled = np.empty_like(audio)
    np.multiply(audio, np.float32(32767.0), out=scaled)
    np.clip(scaled, -32767.0, 32767.0, out=scaled)
    return scaled.astype(np.int16)


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    return float32_to_pcm16(audio).tobytes()


def pcm16_bytes_to_float32(
    data: bytes,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    samples = np.frombuffer(data, dtype=np.int16)
    if out is None:
        out = np.empty(samples.shape, dtype=np.float32)
    elif out.shape != samples.shape or out.dtype != np.float32:
        raise ValueError("out must be a matching float32 array")
    np.multiply(
        samples,
        np.float32(1.0 / 32768.0),
        out=out,
        casting="unsafe",
    )
    return out


def pcm16_wav_bytes(
    audio_float32: np.ndarray,
    *,
    sample_rate: int = 16000,
) -> bytes:
    pcm16 = float32_to_pcm16(audio_float32)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(memoryview(pcm16))
    return buffer.getvalue()
