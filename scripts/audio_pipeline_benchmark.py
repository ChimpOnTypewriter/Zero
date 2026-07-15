#!/usr/bin/env python3
"""Repeatable microbenchmarks for allocation-sensitive audio stages."""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero.audio.audio_io import resample_audio
from zero.audio.echo_cancellation import TenMsFrameAdapter
from zero.audio.pcm import pcm16_wav_bytes
from zero.audio.playback import wav_bytes_to_float32


def measure(operation, *, iterations: int) -> dict[str, float | int]:
    operation()
    samples_ms = []
    peak_bytes = 0
    for _ in range(max(1, iterations)):
        tracemalloc.start()
        started = time.perf_counter()
        operation()
        samples_ms.append((time.perf_counter() - started) * 1000.0)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_bytes = max(peak_bytes, peak)
    ordered = sorted(samples_ms)
    return {
        "iterations": len(ordered),
        "median_ms": ordered[len(ordered) // 2],
        "max_ms": ordered[-1],
        "python_peak_bytes": peak_bytes,
    }


def run_benchmarks(
    *,
    seconds: float = 5.0,
    iterations: int = 5,
) -> dict[str, object]:
    seconds = max(0.01, float(seconds))
    source_frames = max(1, int(44100 * seconds))
    phase = np.linspace(
        0.0,
        seconds * 440.0 * 2.0 * np.pi,
        source_frames,
        endpoint=False,
        dtype=np.float32,
    )
    mono = np.sin(phase).astype(np.float32)
    stereo = np.column_stack((mono, mono))
    wav_audio = mono[:max(1, int(16000 * seconds))]
    wav_bytes = pcm16_wav_bytes(wav_audio, sample_rate=16000)

    adapter_chunk = np.zeros((512,), dtype=np.float32)

    def adapt_frames():
        adapter = TenMsFrameAdapter()
        for _ in range(max(1, int(seconds * 1000 / 32))):
            adapter.push(adapter_chunk)

    return {
        "seconds": seconds,
        "resample_44k1_to_48k_stereo": measure(
            lambda: resample_audio(stereo, 44100, 48000),
            iterations=iterations,
        ),
        "float32_to_pcm16_wav": measure(
            lambda: pcm16_wav_bytes(wav_audio, sample_rate=16000),
            iterations=iterations,
        ),
        "wav_decode_to_float32": measure(
            lambda: wav_bytes_to_float32(wav_bytes),
            iterations=iterations,
        ),
        "ten_ms_frame_adapter": measure(
            adapt_frames,
            iterations=iterations,
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--iterations", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(
        run_benchmarks(
            seconds=args.seconds,
            iterations=args.iterations,
        ),
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
