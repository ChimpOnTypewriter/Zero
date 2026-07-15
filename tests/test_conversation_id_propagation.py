import base64
import io
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero.audio.audio_policy import AudioGateDecision, promote_payload_to_dialogue
from zero.audio.playback import PlaybackJob, PlaybackManager, playback_job_from_payload
from zero.audio.tts_service import SayRequest, TTSService, parse_say_request
from zero.core.event_types import (
    AUDIO_PLAY_REQUEST,
    AUDIO_PLAYBACK_CANCELLED,
    AUDIO_PLAYBACK_FINISHED,
    AUDIO_PLAYBACK_STARTED,
    DIALOGUE_ZERO_FINISHED_SPEAKING,
    DIALOGUE_ZERO_STARTED_SPEAKING,
    TTS_SYNTHESIS_FINISHED,
    TTS_SYNTHESIS_STARTED,
)


def wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(np.zeros(160, dtype=np.int16).tobytes())
    return buffer.getvalue()


def test_audio_policy_preserves_conversation_id_when_present():
    payload = {
        "utterance_id": "utt-1",
        "text": "hello",
        "conversation_id": "conv-1",
    }
    decision = AudioGateDecision(
        allow_dialogue=True,
        score=1.0,
        threshold=0.5,
        request_id="utt-1",
    )

    promoted = promote_payload_to_dialogue(payload, decision)

    assert promoted["request_id"] == "utt-1"
    assert promoted["conversation_id"] == "conv-1"


def test_audio_policy_does_not_invent_conversation_id():
    decision = AudioGateDecision(
        allow_dialogue=True,
        score=1.0,
        threshold=0.5,
        request_id="utt-1",
    )

    promoted = promote_payload_to_dialogue(
        {"utterance_id": "utt-1", "text": "hello"},
        decision,
    )

    assert "conversation_id" not in promoted


def test_tts_and_playback_preserve_conversation_id():
    request = parse_say_request(
        {
            "request_id": "req-1",
            "conversation_id": "conv-1",
            "text": "hello",
        }
    )
    job = playback_job_from_payload(
        {
            "request_id": request.request_id,
            "conversation_id": request.conversation_id,
            "text": request.text,
            "format": "wav",
            "audio_b64": base64.b64encode(wav_bytes()).decode("ascii"),
        },
        output_sample_rate=16000,
        output_channels=1,
    )

    assert request.conversation_id == "conv-1"
    assert job.conversation_id == "conv-1"


def test_playback_accepts_legacy_nested_conversation_id():
    job = playback_job_from_payload(
        {
            "request_id": "req-1",
            "metadata": {"conversation_id": "conv-legacy"},
            "format": "wav",
            "audio_b64": base64.b64encode(wav_bytes()).decode("ascii"),
        },
        output_sample_rate=16000,
        output_channels=1,
    )

    assert job.conversation_id == "conv-legacy"


def test_tts_lifecycle_events_include_conversation_id():
    import asyncio

    class Emitter:
        def __init__(self):
            self.events = []

        async def emit(self, event_type, payload, **kwargs):
            self.events.append((event_type, payload))

    class Synthesizer:
        def synthesize_wav_bytes(self, request):
            return wav_bytes()

    async def run_worker():
        emitter = Emitter()
        service = TTSService(
            listener=None,
            emitter=emitter,
            synthesizer=Synthesizer(),
        )
        await service.queue.put(
            SayRequest(
                request_id="req-1",
                conversation_id="conv-1",
                text="hello",
            )
        )
        task = asyncio.create_task(service.worker_loop())
        while len(emitter.events) < 3:
            await asyncio.sleep(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return emitter.events

    events = asyncio.run(run_worker())

    assert [event_type for event_type, _ in events] == [
        TTS_SYNTHESIS_STARTED,
        TTS_SYNTHESIS_FINISHED,
        AUDIO_PLAY_REQUEST,
    ]
    assert all(payload["conversation_id"] == "conv-1" for _, payload in events)


def test_playback_events_include_conversation_id():
    import asyncio

    class Emitter:
        def __init__(self):
            self.events = []

        async def emit(self, event_type, payload, **kwargs):
            self.events.append((event_type, payload))

    class AudioIO:
        def __init__(self):
            self.playback_started_event = asyncio.Event()
            self.playback_finished_event = asyncio.Event()

        def enqueue_playback(self, audio):
            self.playback_started_event.set()
            self.playback_finished_event.set()

        def clear_playback(self):
            pass

    async def run_playback():
        emitter = Emitter()
        manager = PlaybackManager(audio_io=AudioIO(), emitter=emitter)
        await manager.enqueue(
            PlaybackJob(
                request_id="req-1",
                conversation_id="conv-1",
                audio=np.zeros(160, dtype=np.float32),
                sample_rate=16000,
            )
        )
        task = asyncio.create_task(manager.run())
        while len(emitter.events) < 4:
            await asyncio.sleep(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return emitter.events

    events = asyncio.run(run_playback())

    assert [event_type for event_type, _ in events] == [
        AUDIO_PLAYBACK_STARTED,
        DIALOGUE_ZERO_STARTED_SPEAKING,
        AUDIO_PLAYBACK_FINISHED,
        DIALOGUE_ZERO_FINISHED_SPEAKING,
    ]
    assert all(payload["conversation_id"] == "conv-1" for _, payload in events)


def test_playback_cancelled_includes_current_conversation_id():
    import asyncio

    class Emitter:
        def __init__(self):
            self.events = []

        async def emit(self, event_type, payload, **kwargs):
            self.events.append((event_type, payload))

    class AudioIO:
        def clear_playback(self):
            pass

    emitter = Emitter()
    manager = PlaybackManager(audio_io=AudioIO(), emitter=emitter)
    manager.current_job = PlaybackJob(
        request_id="req-1",
        conversation_id="conv-1",
        audio=np.zeros(1, dtype=np.float32),
        sample_rate=16000,
    )

    asyncio.run(manager.cancel_current())

    assert emitter.events[0][0] == AUDIO_PLAYBACK_CANCELLED
    assert emitter.events[0][1]["request_id"] == "req-1"
    assert emitter.events[0][1]["conversation_id"] == "conv-1"
