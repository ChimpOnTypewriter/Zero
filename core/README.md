# Core Submodule

`core/` owns the runtime contract between services: event names, event schemas, the async in-process bus, the JSONL event logger, the WebSocket gateway, and conversation session state.

## Configuration

Core startup reads `services.gateway.host`, `services.gateway.port`, `services.gateway.ws_url`, and `paths.events` from `config.json`. `ZERO_CONFIG` selects another file. The TUI `--url` option and direct gateway arguments override configured defaults.

## Files

| File | Responsibility |
| --- | --- |
| `event_types.py` | Central string constants for every bus event and gateway conversation operation. |
| `event_schemas.py` | Lightweight payload schemas used by tools and tests to validate logs. Unknown fields are allowed for forward compatibility. |
| `event_bus.py` | In-process async pub/sub with exact, `*`, and prefix wildcard subscriptions. |
| `event_logger.py` | Append-only JSONL ledger writer with payload sanitization for large blobs. |
| `gateway.py` | WebSocket gateway on top of `EventBus`. Handles subscriptions, external event emission, conversation turns, cancellation, and state snapshots. |
| `conversation_manager.py` | Bounded in-memory conversation sessions, turn history, active request/task tracking, and cancellation helpers. |

## Runtime Behavior

`main.py` creates one `EventLogger`, one `EventBus`, one `ConversationManager`, and starts the gateway plus behavior/perception/policy loops. Core itself does not call models, read devices, or own HTTP services.

`EventBus` behavior:

| Feature | Behavior |
| --- | --- |
| Publish | `publish(Event)` logs the payload, then fans out to all matching subscriber queues. |
| Subscribe | `subscribe()` with no patterns receives all events. Patterns can be `*`, exact event names, or prefix wildcards such as `vision.*`. |
| Backpressure | Subscriber queues are bounded. If a queue is full, the oldest queued event is dropped for that subscriber and the new event is queued. |
| Event shape | `Event(type, source, payload={}, priority=0.5, timestamp=time(), ttl_ms=None, id=uuid4())`. |

`EventLogger` behavior:

| Feature | Behavior |
| --- | --- |
| Ledger format | One JSON object per line with `logged_at`, `event_id`, `event_type`, and sanitized `payload`. |
| Sanitization | Payload fields whose names contain large/binary hints such as `audio_b64`, `image_b64`, `jpeg`, `png`, `embedding`, `gaze_raw`, or `landmarks` are replaced with `"<omitted>"`. |
| Flush | Flushes every record by default. |
| Default path in `main.py` | `paths.events` (`data/logs/events.jsonl`). |

`ConversationManager` behavior:

| Feature | Behavior |
| --- | --- |
| Session IDs | Generated as `conv_<12 hex chars>` when absent. |
| History bound | Defaults to 16 turns per session in `main.py`. |
| TTL | Defaults to 6 hours in `main.py`; inactive sessions can be pruned. |
| Cancellation | Tracks active request/task IDs and can cancel by conversation or request. |
| Prompt shape | Builds OpenAI-style message lists with system prompt, optional perception/memory system messages, and recent turns. |

## Command-Line Arguments

The core package has no standalone argparse entry point. The project-level launcher is:

```bash
python -m zero.main
```

`main.py` has no command-line arguments. Its effective runtime values are hardcoded:

| Setting | Value |
| --- | --- |
| Gateway host | `0.0.0.0` |
| Gateway port | `services.gateway.port` (`9000`) |
| Eye serial port | `hardware.eyes_serial_port` (`/dev/ttyTHS1`) |
| Event log path | `paths.events` (`data/logs/events.jsonl`) |
| Conversation max turns | `16` |
| Conversation TTL | `21600` seconds |

The TUI client is at project root:

```bash
python tui.py --url ws://localhost:9000
```

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--url` | WebSocket URL, default `ws://localhost:9000` | Gateway URL used by the Textual client. |

TUI commands include `/connect`, `/disconnect`, `/sub`, `/unsub`, `/new`, `/use <conversation_id>`, `/conversation`, `/say`, `/say-token`, `/cancel`, `/cancel-conversation`, `/emit <json>`, `/state`, `/ping`, and `/clear`. Bare text is sent as `conversation.turn`.

## WebSocket Endpoint

Default endpoint:

```text
ws://localhost:9000
```

### Client Operations

All messages are JSON objects and may include `request_id`.

| `op` | Required fields | Optional fields | Response |
| --- | --- | --- | --- |
| `ping` | none | none | `pong` with `request_id` and `active_conversation_id`. |
| `subscribe` | `topics: list[str]` | none | `ack` with sorted subscriptions. |
| `unsubscribe` | `topics: list[str]` | none | `ack` with sorted subscriptions. |
| `emit` | `event.type` | `event.id`, `event.source`, `event.priority`, `event.ttl_ms`, `event.payload` | `ack` or `error`. |
| `conversation.turn` | `text` | `conversation_id`, `stream`, `stream_granularity` | `ack`, then streamed `conversation.*` replies. |
| `conversation.cancel` | none | `target_request_id`, `conversation_id` | `ack`, then possible `conversation.cancelled`. |
| `conversation.new` | none | `conversation_id` | `conversation.created`. |
| `conversation.use` | `conversation_id` | none | `ack` or `error`. |
| `state.get` | none | `keys`, `conversation_id` | `state.snapshot`. |

Allowed `stream_granularity` values used by clients:

| Value | Behavior |
| --- | --- |
| `chunk` | Default. Client receives `conversation.chunk` and final messages. |
| `token` | Client receives `conversation.delta`, `conversation.chunk`, and final messages. |

`state.get` keys:

| Key | Response field |
| --- | --- |
| `attention` | `AttentionState.snapshot()` |
| `perception` | `PerceptionState.snapshot()` when available |
| `conversation` | Active or requested conversation snapshot |
| `conversations` | Conversation session list |

External clients may emit only event types with these prefixes:

```text
external. dialogue. control. vision. tts. audio. memory. perception.
```

If an emitted event includes `event.id`, the gateway deduplicates repeated ids using a bounded LRU set.

### Server Messages

| `op` | When emitted | Fields |
| --- | --- | --- |
| `ack` | Successful mutating operation | `request_id`, `ok`, optional `conversation_id`, subscriptions, active conversation id. |
| `error` | Invalid operation or exception | `request_id`, `error`. |
| `pong` | `ping` | `request_id`, `active_conversation_id`. |
| `event` | Subscribed raw bus event | `event`. |
| `conversation.created` | `conversation.new` | `request_id`, `conversation_id`, `ok`. |
| `state.snapshot` | `state.get` | `request_id`, `conversation_id`, `state`. |
| `conversation.started` | Dialogue response started | `request_id`, `conversation_id`. |
| `conversation.delta` | Raw token stream | `request_id`, `conversation_id`, `text`, `index`. |
| `conversation.chunk` | Chunk stream | `request_id`, `conversation_id`, `text`, `index`. |
| `conversation.done` | Dialogue response final | `request_id`, `conversation_id`, `text`, `finish_reason`. |
| `conversation.error` | Dialogue error | `request_id`, `conversation_id`, `error`. |
| `conversation.cancelled` | Dialogue task cancelled | `request_id`, `conversation_id`. |

## Event Schemas

The schema table below lists required payload fields first and important optional fields after `optional:`.

| Event | Payload contract |
| --- | --- |
| `dialogue.user_utterance_final` | required `text`; optional `request_id`, `conversation_id`, `utterance_id`, `mode`, `stream`. |
| `dialogue.cancel_requested` | optional `request_id`, `conversation_id`. |
| `dialogue.zero_response_started` | required `request_id`, `conversation_id`; optional `frame`. |
| `dialogue.zero_token` | required `text`, `index`; optional `request_id`, `conversation_id`. |
| `dialogue.zero_response_chunk` | required `text`, `index`; optional `request_id`, `conversation_id`. |
| `dialogue.zero_response_final` | required `text`, `finish_reason`; optional `request_id`, `conversation_id`, `frame`. |
| `dialogue.zero_response_error` | required `error`; optional `request_id`, `conversation_id`. |
| `dialogue.zero_response_cancelled` | optional `request_id`, `conversation_id`. |
| `dialogue.zero_thinking` | optional `request_id`, `conversation_id`. |
| `dialogue.zero_started_speaking` | required `text`; optional `request_id`, `conversation_id`, `source`. |
| `dialogue.zero_finished_speaking` | required `text`; optional `request_id`, `conversation_id`, `source`. |
| `conversation.turn` | required `text`; optional `request_id`, `conversation_id`, `stream`, `stream_granularity`. |
| `conversation.cancel` | optional `request_id`, `conversation_id`, `target_request_id`. |
| `conversation.started` | optional `request_id`, `conversation_id`. |
| `conversation.delta` | required `text`; optional `request_id`, `conversation_id`, `index`. |
| `conversation.chunk` | required `text`; optional `request_id`, `conversation_id`, `index`. |
| `conversation.done` | optional `request_id`, `conversation_id`, `text`, `finish_reason`. |
| `conversation.error` | required `error`; optional `request_id`, `conversation_id`. |
| `conversation.cancelled` | optional `request_id`, `conversation_id`. |
| `vision.frame_captured` | required `camera_id`, `frame_id`, `timestamp`, `width`, `height`. |
| `vision.face_detected` | required `track_id`, `center`, `bbox`, `size`, `confidence`; optional `first_seen`, `last_seen`, `hits`, `total_hits`, `missing_frames`, `frame_id`, `camera_id`, recognition fields. |
| `vision.face_lost` | required `track_id`, `last_center`, `last_bbox`, `last_seen`; optional `hits`, `total_hits`, `frame_id`, `camera_id`. |
| `vision.object_detected` | required `track_id`, `label`, `center`, `confidence`; optional `bbox`, `size`, `frame_id`, `camera_id`. |
| `vision.object_lost` | required `track_id`; optional `label`, `last_center`, `last_seen`. |
| `vision.scene_described` | required `text`; optional `frame_id`, `camera_id`, `timestamp`. |
| `perception.updated` | required `updated_at`, `audio`, `faces`, `objects`; optional `latest_frame_id`, `scene_summary`, `scene_summary_timestamp`, `metadata`. |
| `control.sleep` | optional `reason`, `timestamp`. |
| `control.wake` | optional `reason`, `timestamp`. |
| `audio.user_started_speaking` | required `utterance_id`, `audio_start`, `timestamp`. |
| `audio.user_stopped_speaking` | required `utterance_id`, `audio_start`, `audio_end`, `duration`, `reason`. |
| `audio.user_utterance_final` | required `utterance_id`, `text`; optional `request_id`, audio timing, sample rate, VAD counts, `asr`. |
| `audio.service_error` | required `error`, `stage`; optional `utterance_id`. |
| `audio.utterance_accepted` | required `allow_dialogue`, `score`, `threshold`; optional `reasons`, `text`, `request_id`. |
| `audio.utterance_rejected` | required `allow_dialogue`, `score`, `threshold`; optional `reasons`, `text`, `request_id`. |
| `audio.play_request` | required `request_id`, `audio_b64`, `format`; optional `text`, `sample_rate`, `metadata`, `conversation_id`. |
| `audio.playback_started` | required `request_id`, `timestamp`; optional `text`, `sample_rate`, `duration`, `conversation_id`. |
| `audio.playback_finished` | required `request_id`, `timestamp`, `duration`; optional `text`, `conversation_id`. |
| `audio.playback_cancelled` | required `reason`, `timestamp`; optional `request_id`, `conversation_id`. |
| `audio.barge_in_detected` | required `timestamp`, `vad_probability`, `active_ms`, `rms`; optional `metadata`. |
| `memory.backfill_requested` | optional `batch_limit`, `embedding_model`, `embed_url`. |
| `memory.rebuild_fts_requested` | no required payload fields. |
| `memory.promote_requested` | required `memory_id`. |
| `memory.defer_requested` | required `memory_id`. |
| `memory.insert_requested` | required `summary`; optional `memory_id`, `memory_type`, `tags`, `entities`. |
| `memory.encoding_requested` | optional `reason`, `skip_artifact_cleanup`, `skip_embeddings`, `force_full`, `dry_run`. |
| `memory.backfill_finished` | required `ok`; optional `count`. |
| `memory.rebuild_fts_finished` | required `ok`; optional `count`. |
| `memory.promote_finished` | required `ok`, `memory_id`, `promoted`. |
| `memory.defer_finished` | required `ok`, `memory_id`, `deferred`. |
| `memory.insert_finished` | required `ok`, `memory_id`; optional `memory`. |
| `memory.encoding_started` | required `ok`, `reason`, `started_at`. |
| `memory.encoding_finished` | required `ok`; result may include run metadata and stages. |
| `memory.encoding_failed` | required `ok`; optional `error`. |
| `memory.service_error` | required `ok`, `event_type`, `error`. |
| `tts.say` | required `text`; optional `request_id`, `conversation_id`, `voice`. |
| `tts.synthesis_started` | required `request_id`, `text`, `timestamp`; optional `voice`, `conversation_id`. |
| `tts.synthesis_finished` | required `request_id`, `timestamp`, `duration`, `bytes`; optional `text`, `conversation_id`. |
| `tts.synthesis_error` | required `error`, `stage`; optional `request_id`, `conversation_id`, `text`. |

## Emitted Events

Core emits events only through the gateway and event bus plumbing:

| Publisher | Events |
| --- | --- |
| `gateway.py` `emit` operation | Any externally allowed event prefix. |
| `gateway.py` `conversation.turn` | `dialogue.user_utterance_final`. |
| `gateway.py` `conversation.cancel` | `dialogue.cancel_requested`. |
| `event_bus.py` | Does not create semantic events, but logs every published event through `EventLogger`. |

Most semantic event producers live in `audio/`, `behavior/`, `vision/`, and `memory/`.

## Endpoints

Core exposes one endpoint type:

```text
WebSocket: ws://<host>:<port>
Default:   ws://localhost:9000
```

There are no FastAPI/HTTP routes in `core/`.
