import asyncio
import io
import sys
import types
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero.audio.audio_io import (
    FullDuplexAudioIO,
    _resample_1d,
    resample_audio,
)
from zero.audio.echo_cancellation import (
    TenMsFrameAdapter,
    WebRTCEchoCanceller,
)
from zero.audio.metrics import StageMetrics
from zero.audio.pcm import (
    float32_to_pcm16,
    pcm16_bytes_to_float32,
    pcm16_wav_bytes,
)
from zero.audio.playback import PlaybackJob, wav_bytes_to_float32
from zero.scripts.audio_pipeline_benchmark import run_benchmarks


class DeferredLoop:
    def __init__(self):
        self.callbacks = []

    def call_soon_threadsafe(self, callback, *args):
        self.callbacks.append((callback, args))


def audio_io(*, gain=1.0, queue_size=2):
    return FullDuplexAudioIO(
        input_queue=asyncio.Queue(maxsize=queue_size),
        loop=DeferredLoop(),
        device=None,
        sample_rate=16000,
        input_channels=1,
        output_channels=1,
        block_ms=10,
        playback_gain=gain,
    )


def reference_resample(x, input_rate, output_rate):
    duration = x.shape[0] / float(input_rate)
    out_len = max(1, int(duration * output_rate))
    old = np.linspace(0.0, duration, num=x.shape[0], endpoint=False)
    new = np.linspace(0.0, duration, num=out_len, endpoint=False)
    return np.interp(new, old, x).astype(np.float32)


def test_playback_handoff_reuses_compatible_float32_audio():
    source = np.zeros((160, 1), dtype=np.float32)
    manager = audio_io(gain=1.0)

    manager.enqueue_playback(source)

    assert manager._playback_chunks[0] is source


def test_playback_gain_creates_only_the_required_scaled_buffer():
    source = np.ones((160, 1), dtype=np.float32)
    manager = audio_io(gain=0.5)

    manager.enqueue_playback(source)
    queued = manager._playback_chunks[0]

    assert not np.shares_memory(queued, source)
    np.testing.assert_array_equal(queued, np.full_like(source, 0.5))


def test_chunked_resampler_matches_previous_linear_contract():
    source = np.sin(np.linspace(0.0, 20.0, 100_003)).astype(np.float32)
    expected = reference_resample(source, 44100, 48000)

    with patch.object(np, "linspace", side_effect=AssertionError):
        actual = _resample_1d(source, 44100, 48000)

    assert actual.dtype == np.float32
    assert actual.flags.c_contiguous
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_multichannel_resampler_allocates_one_contiguous_output():
    mono = np.linspace(-1.0, 1.0, 4410, dtype=np.float32)
    stereo = np.column_stack((mono, -mono))

    result = resample_audio(stereo, 44100, 48000)

    assert result.shape == (4800, 2)
    assert result.dtype == np.float32
    assert result.flags.c_contiguous
    np.testing.assert_allclose(result[:, 0], -result[:, 1], atol=1e-6)


def test_pcm_and_wav_conversion_preserve_contract():
    source = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
    pcm = float32_to_pcm16(source)
    assert pcm.tolist() == [-32767, -32767, 0, 16383, 32767, 32767]

    restored = pcm16_bytes_to_float32(pcm.tobytes())
    np.testing.assert_allclose(restored, pcm.astype(np.float32) / 32768.0)

    wav_data = pcm16_wav_bytes(source, sample_rate=16000)
    decoded, sample_rate = wav_bytes_to_float32(wav_data)
    assert sample_rate == 16000
    assert decoded.flags.owndata
    np.testing.assert_allclose(decoded, restored)


def test_wav_decoder_handles_extra_padded_chunks_without_frame_copy():
    samples = np.arange(16, dtype=np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(8000)
        wav_file.writeframes(samples.tobytes())
    original = buffer.getvalue()
    junk = b"JUNK" + (3).to_bytes(4, "little") + b"abc" + b"\x00"
    with_junk = original[:12] + junk + original[12:]

    decoded, sample_rate = wav_bytes_to_float32(with_junk)

    assert sample_rate == 8000
    np.testing.assert_allclose(decoded, samples.astype(np.float32) / 32768.0)


def test_ten_ms_adapter_reuses_storage_for_regular_32ms_chunks():
    adapter = TenMsFrameAdapter(sample_rate=16000, frame_ms=10)
    next_sample = 0

    for _ in range(100):
        chunk = np.arange(next_sample, next_sample + 512, dtype=np.float32)
        frames = adapter.push(chunk)
        for frame in frames:
            assert frame.shape == (160,)
        next_sample += 512

    assert adapter.growth_allocations == 0
    assert adapter.buffered_samples < adapter.frame_samples


def test_webrtc_aec_enables_aec_and_resolves_calls_once():
    calls = {
        "constructor": None,
        "stream_format": [],
        "reverse_format": [],
        "stream": 0,
        "reverse": 0,
    }

    class FakeAudioProcessingModule:
        def __init__(self, *args, **kwargs):
            calls["constructor"] = (args, kwargs)

        def set_stream_format(self, *args):
            calls["stream_format"].append(args)

        def set_reverse_stream_format(self, *args):
            calls["reverse_format"].append(args)

        def process_reverse_stream(self, data):
            calls["reverse"] += 1

        def process_stream(self, data):
            calls["stream"] += 1
            return data

    module = types.ModuleType("webrtc_audio_processing")
    module.AudioProcessingModule = FakeAudioProcessingModule
    module_name = "zero.audio.webrtc.webrtc_audio_processing"
    metrics = StageMetrics("aec_test")

    with patch.dict(sys.modules, {module_name: module}):
        canceller = WebRTCEchoCanceller(
            enable_ns=True,
            enable_agc=True,
            metrics=metrics,
        )
        cleaned = canceller.process(
            np.zeros(512, dtype=np.float32),
            np.zeros(512, dtype=np.float32),
        )

    assert calls["constructor"][1] == {
        "aec_type": 2,
        "enable_ns": True,
        "agc_type": 1,
        "enable_vad": False,
    }
    assert calls["stream_format"] == [(16000, 1, 16000, 1)]
    assert calls["reverse_format"] == [(16000, 1)]
    assert calls["stream"] == 3
    assert calls["reverse"] == 3
    assert cleaned.shape == (480,)
    snapshot = metrics.snapshot()
    assert snapshot["counters"]["aec_frames"] == 3


def test_native_aec_source_uses_array_delete():
    source = (
        Path(__file__).resolve().parents[1]
        / "audio"
        / "webrtc"
        / "audio_processing_module.cpp"
    ).read_text()

    assert "delete[] nearend_fbuf" in source
    assert "delete[] nearend_ibuf" in source
    assert "delete[] farend_fbuf" in source
    assert "delete nearend_fbuf" not in source


def test_audio_metrics_capture_drops_and_percentiles():
    metrics = StageMetrics("test")
    manager = FullDuplexAudioIO(
        input_queue=asyncio.Queue(maxsize=1),
        loop=DeferredLoop(),
        device=None,
        sample_rate=16000,
        input_channels=1,
        output_channels=1,
        block_ms=10,
        metrics=metrics,
    )
    frame = np.zeros((160, 1), dtype=np.float32)

    manager._callback(frame, np.empty_like(frame), 160, None, None)
    manager._callback(frame, np.empty_like(frame), 160, None, None)
    metrics.observe_ms("vad_inference_ms", 1.0)
    metrics.observe_ms("vad_inference_ms", 3.0)

    snapshot = metrics.snapshot()
    assert snapshot["counters"]["capture_handoff_drops"] == 1
    assert snapshot["gauges"]["capture_handoff_depth"] == 1.0
    assert snapshot["timings"]["vad_inference_ms"]["p95_ms"] == 3.0


def test_audio_benchmark_runner_covers_all_allocation_sensitive_stages():
    results = run_benchmarks(seconds=0.01, iterations=1)

    for stage in (
        "resample_44k1_to_48k_stereo",
        "float32_to_pcm16_wav",
        "wav_decode_to_float32",
        "ten_ms_frame_adapter",
    ):
        assert results[stage]["iterations"] == 1
        assert results[stage]["max_ms"] >= 0.0
