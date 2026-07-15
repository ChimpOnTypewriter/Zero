import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero.audio import barge_in as barge_in_module
from zero.audio.audio_io import AudioFrame, FullDuplexAudioIO
from zero.audio.audio_policy import AudioPolicyConfig, score_audio_utterance
from zero.audio.audio_service import sense_cleanup_loop
from zero.audio.barge_in import BargeInConfig, BargeInDetector
from zero.audio.echo_cancellation import NoOpEchoCanceller
from zero.audio.vad_segmenter import AudioSegmenter, Utterance
from zero.behavior.dialogue import TextChunk, tts_worker
from zero.core.event_types import (
    AUDIO_SERVICE_ERROR,
    AUDIO_USER_UTTERANCE_FINAL,
    DIALOGUE_USER_UTTERANCE_FINAL,
)
from zero.core.event_bus import Event
from zero.perception.attention import AttentionState, attention_loop
from zero.perception.perception_state import PerceptionState


class RecordingEmitter:
    def __init__(self):
        self.events = []
        self.final_emitted = asyncio.Event()

    async def emit(self, event_type, payload, **kwargs):
        self.events.append((event_type, payload))
        if event_type == AUDIO_USER_UTTERANCE_FINAL:
            self.final_emitted.set()


class DeferredLoop:
    def __init__(self):
        self.callbacks = []

    def call_soon_threadsafe(self, callback, *args):
        self.callbacks.append((callback, args))


def test_audio_policy_has_a_defined_no_social_context_penalty():
    attention = SimpleNamespace(
        mode="idle",
        target=None,
        social_engagement=0.0,
        last_target_change=None,
    )
    perception = SimpleNamespace(
        audio=SimpleNamespace(
            speaker_track_id=None,
            last_utterance_at=None,
            last_speech_started_at=None,
            last_speech_stopped_at=None,
        ),
        faces=[],
    )

    decision = score_audio_utterance(
        payload={"text": "hello", "request_id": "req-1"},
        attention=attention,
        perception=perception,
        config=AudioPolicyConfig(),
    )

    assert decision.reasons["no_social_context_penalty"] == -0.15


def test_capture_handoff_is_bounded_before_event_loop_drain():
    queue = asyncio.Queue(maxsize=2)
    loop = DeferredLoop()
    audio_io = FullDuplexAudioIO(
        input_queue=queue,
        loop=loop,
        device=None,
        sample_rate=16000,
        input_channels=1,
        output_channels=1,
        block_ms=10,
    )

    for index in range(3):
        audio_io._handoff_input_frame(AudioFrame(
            audio=np.full((1, 1), index, dtype=np.float32),
            captured_at=float(index),
            sample_rate=16000,
            channels=1,
        ))

    assert len(loop.callbacks) == 1
    assert len(audio_io._pending_input_frames) == 2

    callback, args = loop.callbacks.pop()
    callback(*args)

    retained = [queue.get_nowait().audio.item() for _ in range(queue.qsize())]
    assert retained == [1.0, 2.0]


def test_aec_reference_lookup_returns_one_aligned_block_and_clears():
    audio_io = FullDuplexAudioIO(
        input_queue=asyncio.Queue(maxsize=2),
        loop=DeferredLoop(),
        device=None,
        sample_rate=16000,
        input_channels=1,
        output_channels=1,
        block_ms=10,
    )
    first = np.ones((160, 1), dtype=np.float32)
    second = np.full((160, 1), 2.0, dtype=np.float32)
    with audio_io._aec_reference_lock:
        audio_io._aec_reference_chunks.extend(((1.0, first), (2.0, second)))

    assert audio_io.get_recent_playback_reference(1.9) is second
    audio_io.clear_playback()
    assert audio_io.get_recent_playback_reference(1.9) is None


def test_playback_reference_capture_can_be_disabled():
    audio_io = FullDuplexAudioIO(
        input_queue=asyncio.Queue(maxsize=2),
        loop=DeferredLoop(),
        device=None,
        sample_rate=16000,
        input_channels=1,
        output_channels=1,
        block_ms=10,
        capture_playback_reference=False,
    )
    audio_io.enqueue_playback(np.ones((160, 1), dtype=np.float32))
    audio_io._callback(
        np.zeros((160, 1), dtype=np.float32),
        np.zeros((160, 1), dtype=np.float32),
        160,
        None,
        None,
    )

    assert audio_io.get_recent_playback_reference() is None


def test_playback_completion_clears_playing_state_in_same_callback():
    loop = DeferredLoop()
    audio_io = FullDuplexAudioIO(
        input_queue=asyncio.Queue(maxsize=2),
        loop=loop,
        device=None,
        sample_rate=16000,
        input_channels=1,
        output_channels=1,
        block_ms=10,
    )
    audio_io.enqueue_playback(np.ones((160, 1), dtype=np.float32))

    audio_io._fill_output(np.empty((160, 1), dtype=np.float32), 160)

    assert audio_io.is_playing is False
    assert audio_io._current_chunk is None
    assert audio_io._current_offset == 0

    for callback, args in loop.callbacks:
        callback(*args)
    assert audio_io.playback_started_event.is_set()
    assert audio_io.playback_finished_event.is_set()


def test_only_promoted_dialogue_utterance_forces_thinking():
    async def run():
        class Bus:
            def __init__(self):
                self.queue = asyncio.Queue()

            def subscribe(self, *patterns):
                return self.queue

        bus = Bus()
        state = AttentionState()
        task = asyncio.create_task(
            attention_loop(
                bus,
                state,
                PerceptionState(),
                tick_s=0.001,
            )
        )
        await bus.queue.put(Event(
            type=AUDIO_USER_UTTERANCE_FINAL,
            source="test",
        ))
        await asyncio.sleep(0.01)
        assert state.mode == "idle"

        await bus.queue.put(Event(
            type=DIALOGUE_USER_UTTERANCE_FINAL,
            source="test",
        ))
        await asyncio.sleep(0.01)
        assert state.mode == "thinking"

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_noop_aec_does_not_convert_playback_reference():
    class Vad:
        def speech_prob(self, audio):
            return 0.0

    detector = BargeInDetector(
        Vad(),
        config=BargeInConfig(enabled=True),
        echo_canceller=NoOpEchoCanceller(),
    )
    original = barge_in_module.convert_to_16k_mono
    with patch.object(
        barge_in_module,
        "convert_to_16k_mono",
        wraps=original,
    ) as convert:
        detector.process_frame(
            np.zeros((1536, 2), dtype=np.float32),
            input_sample_rate=48000,
            ref_audio=np.ones((1536, 1), dtype=np.float32),
            ref_sample_rate=48000,
        )

    assert convert.call_count == 1


def test_transcription_and_persistence_are_off_capture_path():
    async def run():
        emitter = RecordingEmitter()
        asr_started = asyncio.Event()
        release_asr = asyncio.Event()
        persistence_threads = []

        class Asr:
            async def transcribe_wav_bytes(self, *args, **kwargs):
                asr_started.set()
                await release_asr.wait()
                return {"text": "hello"}

        class Store:
            def put_wav_clip(self, *args, **kwargs):
                persistence_threads.append(threading.get_ident())
                return SimpleNamespace(artifact_id="audio-1")

            def put_transcript(self, *args, **kwargs):
                persistence_threads.append(threading.get_ident())
                return SimpleNamespace(artifact_id="transcript-1")

        segmenter = AudioSegmenter(
            emitter=emitter,
            asr=Asr(),
            vad=None,
            emit_dialogue=True,
            asr_queue_size=1,
            sense_store=Store(),
            save_utterance_audio=True,
            save_transcripts=True,
        )
        utterance = Utterance(
            utterance_id="utt-1",
            audio_16k_mono=np.zeros(1600, dtype=np.float32),
            audio_start=1.0,
            audio_end=1.1,
            duration=0.1,
            vad_frames=1,
            speech_frames=1,
        )

        await segmenter._enqueue_utterance(utterance)
        await asyncio.wait_for(asr_started.wait(), timeout=1.0)
        assert not emitter.events

        release_asr.set()
        await asyncio.wait_for(emitter.final_emitted.wait(), timeout=2.0)
        await segmenter.close()

        event_types = [event_type for event_type, _ in emitter.events]
        assert event_types == [AUDIO_USER_UTTERANCE_FINAL]
        assert DIALOGUE_USER_UTTERANCE_FINAL not in event_types
        assert persistence_threads
        assert all(
            thread_id != threading.get_ident()
            for thread_id in persistence_threads
        )

    asyncio.run(run())


def test_transcription_queue_is_bounded_under_asr_backlog():
    async def run():
        emitter = RecordingEmitter()
        asr_started = asyncio.Event()
        release_asr = asyncio.Event()

        class Asr:
            async def transcribe_wav_bytes(self, *args, **kwargs):
                asr_started.set()
                await release_asr.wait()
                return {"text": "hello"}

        segmenter = AudioSegmenter(
            emitter=emitter,
            asr=Asr(),
            vad=None,
            asr_queue_size=1,
        )

        def utterance(index):
            return Utterance(
                utterance_id=f"utt-{index}",
                audio_16k_mono=np.zeros(160, dtype=np.float32),
                audio_start=float(index),
                audio_end=float(index) + 0.01,
                duration=0.01,
                vad_frames=1,
                speech_frames=1,
            )

        await segmenter._enqueue_utterance(utterance(1))
        await asyncio.wait_for(asr_started.wait(), timeout=1.0)
        await segmenter._enqueue_utterance(utterance(2))
        await segmenter._enqueue_utterance(utterance(3))

        assert segmenter.transcription_queue.qsize() == 1
        assert emitter.events[-1][0] == AUDIO_SERVICE_ERROR
        assert emitter.events[-1][1]["stage"] == "asr_queue"

        release_asr.set()
        await segmenter.close()

    asyncio.run(run())


def test_sense_cleanup_runs_off_event_loop():
    async def run():
        cleanup_threads = []

        class Store:
            def cleanup_expired(self):
                cleanup_threads.append(threading.get_ident())

        task = asyncio.create_task(
            sense_cleanup_loop(Store(), interval_s=0.01)
        )
        while not cleanup_threads:
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        assert cleanup_threads[0] != threading.get_ident()

    asyncio.run(run())


def test_final_text_chunk_does_not_emit_empty_tts_request():
    async def run():
        class Bus:
            def __init__(self):
                self.events = []

            async def publish(self, event):
                self.events.append(event)

        bus = Bus()
        queue = asyncio.Queue()
        await queue.put(TextChunk(index=0, text="", final=True))
        await tts_worker(bus, queue, "req-1", "conv-1")
        assert bus.events == []

    asyncio.run(run())
