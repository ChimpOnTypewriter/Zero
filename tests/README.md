# Tests Submodule

`tests/` contains pytest coverage for the event contract, audio pipeline, vision pipeline, memory service, and conversation id propagation.

## Configuration

Production defaults come from `config.json`. Tests should continue to pass explicit temporary paths, fixture URLs, and constructor/CLI overrides so they remain isolated from production data. Set `ZERO_CONFIG` only when intentionally testing alternate config loading.

## Run Commands

Run the full suite:

```bash
pytest
```

Run one area:

```bash
pytest tests/test_memory_service.py
pytest tests/test_audio_pipeline_p0.py
pytest tests/test_vision_p0.py
```

Run one test:

```bash
pytest tests/test_validate_event_log.py::test_valid_event
```

## Command-Line Arguments

The test package itself exposes no custom CLI. Use standard pytest arguments such as:

| Argument | Behavior |
| --- | --- |
| `-q` | Quiet output. |
| `-k <expr>` | Select tests by name expression. |
| `-x` | Stop after first failure. |
| `--maxfail=N` | Stop after N failures. |

## Test Areas

| File | Coverage |
| --- | --- |
| `test_validate_event_log.py` | Valid event schema checks, unknown event reporting, missing required payload fields. |
| `test_replay_events.py` | EventLogger record parsing, type-prefix filters, dry-run behavior. |
| `test_conversation_id_propagation.py` | Conversation id preservation through audio policy, TTS, playback, lifecycle events, and playback cancellation. |
| `test_episode_builder.py` | Building episodes from event logs. |
| `test_memory_service.py` | Memory service health/stats/manual insert/inspect/search/prompt formatting/promote/defer/access/import restrictions/encoding locks/checkpoint status/gateway allowlist. |
| `test_audio_pipeline_p0.py` | Audio policy scoring, capture handoff bounds, AEC reference behavior, playback completion, dialogue promotion, ASR/persistence off capture path, bounded transcription queue, cleanup loop behavior, empty TTS final chunk handling. |
| `test_audio_pipeline_p1.py` | Shared gateway transport, FIFO event contract, queue backpressure, playback byte/duration budget. |
| `test_audio_pipeline_p1_remaining.py` | Playback buffer reuse, playback gain allocation, resampler contract, PCM/WAV conversion, WAV decoder behavior, 10 ms adapter storage reuse, WebRTC AEC binding, audio metrics, benchmark coverage. |
| `test_vision_p0.py` | Shared frame round trip, tracker lost behavior, perception gaze/identity propagation, gateway emitter order/ACK handling/coalescing/retries, bounded camera capture failures. |
| `test_vision_p0_optimizations.py` | Shared frame commit/double-buffer behavior, cross-process transport checks, commit waiting, raw-before-JPEG framing, embedding candidate selection, dynamic batching, transactional sense store, ACK timeout retries, bounded deduplicator, metrics. |
| `test_vision_pipeline_efficiency.py` | RetinaFace efficient decode, preprocessing contracts, shared reader generation skipping/reuse, pipeline rate limiting, encoder queue replacement, prompt frame no-decode path, face crop writer durability, known-face cache/coalesced writes, tracker geometry reuse, async gateway queue, identity state expiration. |

## Runtime Behavior

The tests prefer local fakes, temporary directories, monkeypatching, and in-process components. They are designed to validate contracts without requiring the full Jetson hardware stack for most cases.

Some tests import modules that normally depend on optional runtime packages. If a platform dependency such as TensorRT, PyCUDA, OpenCV, sounddevice, torch, or the WebRTC extension is missing, targeted tests may need monkeypatch-compatible imports or may fail depending on the import path being exercised.

## Events and Endpoints

Tests do not expose endpoints.

Tests validate event behavior for:

| Area | Event contracts |
| --- | --- |
| Event tools | Central schemas and replay parsing. |
| Audio | `audio.*`, `dialogue.user_utterance_final`, `dialogue.zero_started_speaking`, `dialogue.zero_finished_speaking`, `tts.*`. |
| Vision | `vision.face_detected`, `vision.face_lost`, gateway `emit` ACK behavior. |
| Memory | Memory gateway allowlist and memory service request/result events. |
| Conversation | Propagation of `conversation_id` across audio/TTS/playback lifecycle events. |
