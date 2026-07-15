# Audio Submodule

`audio/` owns microphone capture, speech segmentation, ASR calls, playback, TTS synthesis, optional barge-in detection, optional WebRTC echo cancellation, and audio-related gateway transport.

## Configuration

Audio defaults come from `audio` in `config.json`. Connections use `services.gateway` and `services.asr`; devices use `hardware.audio_device`; Piper uses `models.tts` and `tts`; VAD uses `models.vad`; artifacts use `paths.sense_root`. CLI arguments override configured defaults, and `ZERO_CONFIG` selects another config file.

## Files

| File | Responsibility |
| --- | --- |
| `audio_service.py` | Long-running full-duplex audio daemon. Captures mic frames, runs VAD, sends utterances to ASR, emits speech events, listens for playback requests, and plays audio. |
| `tts_service.py` | Long-running Piper TTS daemon. Listens for `tts.say`, synthesizes WAV bytes, emits `audio.play_request`. |
| `audio_io.py` | Sounddevice stream wrapper, capture queue handoff, playback buffer, resampling and channel helpers. |
| `vad_segmenter.py` | Energy/Silero VAD wrappers, utterance state machine, ASR worker, sense-store persistence. |
| `asr_client.py` | Async client for whisper.cpp style `POST /inference`. |
| `playback.py` | Playback queue, `audio.play_request` decoding, lifecycle event emission. |
| `gateway_transport.py` | Shared WebSocket emitter/listener used by audio and TTS services. |
| `audio_policy.py` | Attention/perception-gated promotion from final audio utterance to dialogue. Started by `main.py`, not by `audio_service.py`. |
| `barge_in.py` | Conservative speech-over-playback detector. |
| `echo_cancellation.py` | No-op and WebRTC echo cancellation adapters. |
| `pcm.py` | Float/PCM/WAV conversion helpers. |
| `metrics.py` | Low-overhead percentile/counter/gauge metrics. |
| `webrtc/` | Vendored SWIG/native WebRTC audio-processing extension and build files. |

## Runtime Behavior

### `audio_service.py`

1. Opens a `sounddevice.Stream` with one input and one output side.
2. Pushes input frames through VAD and an `AudioSegmenter`.
3. Emits `audio.user_started_speaking` after sustained speech crosses the start threshold.
4. Emits `audio.user_stopped_speaking` after silence or max duration.
5. Enqueues valid utterances to a bounded ASR worker.
6. Sends utterance WAV bytes to `{--asr-url}/inference` as multipart form data.
7. Emits `audio.user_utterance_final` when ASR returns non-empty text.
8. Optionally stores WAV clips and transcripts in `data/senses` through `AudioSenseStore`.
9. Listens to the gateway for `audio.play_request`.
10. Decodes `audio_b64` WAV or a local `path`, resamples/channels it to output settings, and plays it.
11. Emits playback lifecycle events and dialogue speaking lifecycle events.
12. If barge-in is enabled, monitors microphone input while playback is active and can emit `audio.barge_in_detected` plus optionally cancel playback.

The service parses `--no-dialogue-emit`, but current code always keeps direct dialogue promotion disabled. Dialogue promotion is owned by `audio_policy_loop` in `audio_policy.py`.

### `audio_policy.py`

`audio_policy_loop` subscribes to `audio.user_utterance_final`, scores the utterance against current `AttentionState` and `PerceptionState`, and either:

| Decision | Events |
| --- | --- |
| Accepted | Emits `dialogue.user_utterance_final` and `audio.utterance_accepted`. |
| Rejected | Emits `audio.utterance_rejected`. |

The default threshold is `0.15`. Positive factors include listening/attending mode, face target, recognized target, speaker matching the target, social engagement, recent interaction, and name mention. Penalties include Zero speaking and lack of social context.

### `tts_service.py`

1. Loads a Piper `.onnx` model and optional config.
2. Subscribes to `tts.say`.
3. Parses `text`, request/conversation ids, optional speaker and synthesis controls.
4. Emits `tts.synthesis_started`.
5. Synthesizes WAV bytes on a worker thread.
6. Emits `tts.synthesis_finished`.
7. Base64-encodes the WAV and emits `audio.play_request` for `audio_service.py`.
8. Emits `tts.synthesis_error` for parse, queue, or synthesis failures.

## Command-Line Arguments

### `audio_service.py`

Run:

```bash
python -m zero.audio.audio_service [options]
```

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--gateway` | URL, default `ws://localhost:9000` | WebSocket gateway for event emission and playback requests. Empty/falsey disables gateway IO. |
| `--gateway-queue-size` | int, default `16` | Bounded outgoing event queue size. |
| `--metrics-log-interval-s` | float seconds, default `0.0` | If greater than zero, periodically logs audio metrics. |
| `--asr-url` | URL, default `http://localhost:8083` | Base URL for whisper.cpp ASR service. |
| `--asr-timeout` | float seconds, default `60.0` | HTTP timeout for ASR calls. |
| `--asr-queue-size` | int, default `4` | Bounded queued utterances waiting for transcription. |
| `--device` | sounddevice device id/name, default `None` | Input/output device passed to `sounddevice.Stream`. |
| `--input-sample-rate` | int Hz, default `48000` | Hardware stream sample rate. |
| `--model-sample-rate` | int Hz, default `16000` | VAD/ASR sample rate. |
| `--channels` | int, default `2` | Input channel count. |
| `--output-channels` | int, default `1` | Output channel count. |
| `--frame-ms` | int ms, default `32` | Sounddevice block size and VAD frame interval. |
| `--queue-size` | int, default `64` | Capture queue size between audio callback and async loop. |
| `--playback-gain` | float, default `1.0` | Multiplier applied to playback audio. |
| `--playback-queue-jobs` | int, default `16` | Max queued playback jobs. |
| `--playback-queue-bytes` | int, default `33554432` | Max retained playback bytes while queue is non-empty. |
| `--playback-queue-duration-s` | float, default `30.0` | Max queued playback duration while queue is non-empty. |
| `--enable-barge-in` | flag, default off | Enables speech-over-playback detection. |
| `--barge-in-cancel-playback` | flag, default off | Cancels current playback when barge-in triggers. |
| `--barge-in-threshold` | float, default `0.82` | VAD probability required for barge-in evidence. |
| `--barge-in-trigger-ms` | int, default `320` | Consecutive active speech duration needed to trigger. |
| `--barge-in-cooldown-ms` | int, default `1000` | Cooldown after a trigger. |
| `--barge-in-pre-roll-ms` | int, default `500` | Captured pre-roll retained in the detector object. |
| `--barge-in-min-rms` | float, default `0.003` | Minimum cleaned RMS before VAD can trigger. |
| `--aec` | `none`, `webrtc`; default `none` | Echo canceller. `webrtc` requires the native extension. |
| `--aec-enable-ns` | flag, default off | Enables WebRTC noise suppression when `--aec webrtc`. |
| `--aec-enable-agc` | flag, default off | Enables WebRTC automatic gain control when `--aec webrtc`. |
| `--vad` | `silero`, `energy`; default `silero` | Speech detector implementation. |
| `--silero-repo` | string, default `snakers4/silero-vad` | Torch Hub repo for Silero VAD. |
| `--silero-force-reload` | flag, default off | Forces Torch Hub reload. |
| `--energy-threshold` | float, default `0.012` | RMS normalization threshold for energy VAD. |
| `--start-threshold` | float, default `0.5` | VAD probability needed to start an utterance. |
| `--end-threshold` | float, default `0.3` | VAD probability considered continuing speech. |
| `--start-trigger-ms` | int, default `96` | Speech duration needed before utterance start. |
| `--end-silence-ms` | int, default `700` | Silence duration needed to finalize utterance. |
| `--min-speech-ms` | int, default `250` | Utterances shorter than this are discarded before ASR. |
| `--max-utterance-ms` | int, default `15000` | Hard utterance duration cap. |
| `--pre-roll-ms` | int, default `500` | Audio retained before start trigger. |
| `--language` | string or `None`, default `None` | Optional ASR language form field. |
| `--asr-prompt` | string or `None`, default `None` | Optional ASR prompt form field. |
| `--no-dialogue-emit` | flag, default off | Compatibility flag; direct dialogue emission is currently disabled regardless. |
| `--sense-store-root` | path, default `data/senses` | Root for optional audio artifacts. |
| `--enable-sense-store` | flag, default off | Enables `AudioSenseStore`. |
| `--sense-store-ttl-s` | float, default `600.0` | Default TTL for stored audio artifacts. |
| `--sense-store-cleanup-interval-s` | float, default `60.0` | Parsed cleanup interval. The cleanup task is currently disabled in code. |
| `--save-utterance-audio` | flag, default off | Saves utterance WAV artifacts when sense store is enabled. |
| `--save-transcripts` | flag, default off | Saves transcript text artifacts when sense store is enabled. |

### `tts_service.py`

Run:

```bash
python -m zero.audio.tts_service [--model models/piper/en_US-danny-low.onnx] [options]
```

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--gateway` | URL, default `ws://localhost:9000` | Gateway used for subscribing to `tts.say` and emitting TTS/playback events. |
| `--gateway-queue-size` | int, default `16` | Bounded outgoing event queue size. |
| `--metrics-log-interval-s` | float seconds, default `0.0` | If greater than zero, periodically logs TTS metrics. |
| `--model` | path, default `models.tts.model` | Piper `.onnx` voice model. |
| `--config` | path or `None`, default `None` | Optional Piper `.json` config. |
| `--speaker-id` | int or `None`, default `None` | Default speaker id for multi-speaker models. |
| `--length-scale` | float or `None`, default `None` | Piper length scale override. |
| `--noise-scale` | float or `None`, default `None` | Piper noise scale override. |
| `--noise-w` | float or `None`, default `None` | Piper noise width override. |
| `--sentence-silence` | float or `None`, default `None` | Piper sentence silence override. |
| `--queue-size` | int, default `8` | Bounded TTS request queue. |
| `--say` | string or `None`, default `None` | Convenience path that emits a test `tts.say` request after startup. |
| `--request-id` | string or `None`, default `None` | Request id for the `--say` test message. |

### `audio/webrtc`

The optional WebRTC extension is rebuilt with:

```bash
cd audio/webrtc
make
```

The Makefile expects `swig`, `g++`, `python3-config`, and a neighboring `../webrtc-audio-processing` static library at `../webrtc-audio-processing/webrtc/modules/audio_processing/.libs/libwebrtc_audio_processing.a`.

## Endpoints

`audio/` does not expose HTTP endpoints.

It consumes the ASR endpoint:

| Method/path | Request | Response handling |
| --- | --- | --- |
| `POST {--asr-url}/inference` | Multipart file field `file` with a WAV payload. Optional form fields: `language`, `prompt`. | JSON is preferred. `text`, `transcription`, `result`, `segments[*].text`, or OpenAI-style `choices` are accepted. Non-JSON response text is treated as transcript text. |

Gateway use:

| Direction | Operation |
| --- | --- |
| Emit events | Sends gateway `{"op":"emit","event":...}` and waits for matching `ack`. |
| Listen for playback | Subscribes to `audio.play_request`. |
| Listen for TTS | `tts_service.py` subscribes to `tts.say`. |

## Emitted Events

### `audio_service.py` and `vad_segmenter.py`

| Event | When emitted | Payload highlights |
| --- | --- | --- |
| `audio.user_started_speaking` | VAD start trigger fires. | `utterance_id`, `audio_start`, `timestamp`. |
| `audio.user_stopped_speaking` | VAD finalizes due to silence or max duration. | `utterance_id`, `audio_start`, `audio_end`, `duration`, `reason`. |
| `audio.user_utterance_final` | ASR returns non-empty text. | `utterance_id`, `request_id`, `text`, audio timing, `sample_rate`, VAD counts, `asr`, optional artifact ids. |
| `audio.service_error` | ASR queue full, ASR failure, transcription worker failure, or other service errors. | `error`, `stage`, optional `utterance_id`. |
| `audio.barge_in_detected` | Barge-in detector triggers while playback is active. | `timestamp`, `vad_probability`, `active_ms`, `rms`, `metadata`. |

### `playback.py`

| Event | When emitted | Payload highlights |
| --- | --- | --- |
| `audio.playback_started` | A playback job starts. | `request_id`, `timestamp`, `sample_rate`, `duration`, `text`, optional `conversation_id`. |
| `audio.playback_finished` | Current playback finishes. | `request_id`, `timestamp`, `duration`, `text`, optional `conversation_id`. |
| `audio.playback_cancelled` | `cancel_current()` is called, normally from barge-in. | `request_id`, `reason`, `timestamp`, optional `conversation_id`. |
| `dialogue.zero_started_speaking` | Playback starts, to update attention/behavior. | `request_id`, `source=audio_playback`, `text`, optional `conversation_id`. |
| `dialogue.zero_finished_speaking` | Playback finishes. | `request_id`, `source=audio_playback`, `text`, optional `conversation_id`. |

### `tts_service.py`

| Event | When emitted | Payload highlights |
| --- | --- | --- |
| `tts.synthesis_started` | TTS request begins synthesis. | `request_id`, `text`, `voice`, `timestamp`, optional `conversation_id`. |
| `tts.synthesis_finished` | Piper produced a non-empty WAV. | `request_id`, `text`, `voice`, `timestamp`, `duration`, `bytes`, optional `conversation_id`. |
| `tts.synthesis_error` | Parse, queue, or synthesis failure. | `request_id`, `text`, `error`, `stage`, optional `conversation_id`. |
| `audio.play_request` | TTS WAV is ready for playback. | `request_id`, `source=tts_service`, `text`, `format=wav`, `audio_b64`, `metadata`, optional `conversation_id`. |

### `audio_policy.py`

| Event | When emitted | Payload highlights |
| --- | --- | --- |
| `dialogue.user_utterance_final` | Accepted audio utterance should become a dialogue turn. | Original audio payload plus `audio_gate`. |
| `audio.utterance_accepted` | Decision logging for accepted utterances. | `allow_dialogue`, `score`, `threshold`, `reasons`, `text`, `request_id`. |
| `audio.utterance_rejected` | Decision logging for rejected utterances. | `allow_dialogue`, `score`, `threshold`, `reasons`, `text`, `request_id`. |

## Subscribed Events

| Subscriber | Event pattern | Behavior |
| --- | --- | --- |
| `audio_service.py` playback listener | `audio.play_request` | Decode and enqueue playback. Requires either `audio_b64` with `format=wav` or `path`. |
| `tts_service.py` listener | `tts.say` | Queue text for Piper synthesis. |
| `audio_policy_loop` | `audio.user_utterance_final` | Decide whether to promote utterance to dialogue. |

## Artifact Behavior

When `--enable-sense-store` is set:

| Flag combination | Stored artifacts |
| --- | --- |
| `--save-utterance-audio` | WAV clip stored as `audio_utterance_wav_...wav`. Payload receives `audio_artifact_id`. |
| `--save-transcripts` | Transcript stored as `audio_transcript_...txt`. Payload receives `transcript_artifact_id`. |

Artifacts are indexed under `data/senses/index.sqlite3`, appended to `data/senses/manifest.jsonl`, and compacted into `data/senses/index.json`.
