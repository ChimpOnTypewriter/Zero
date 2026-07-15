# Behavior Submodule

`behavior/` turns state and dialogue events into actions: LLM dialogue, TTS requests, and eye/display commands. It does not own sensors, model servers, or long-term memory.

## Configuration

`main.py` reads the dialogue endpoint/model from `services.llm`, the vision endpoint from `services.vision`, and the eye port from `hardware.eyes_serial_port` in `config.json`. Direct function arguments override these values. Eye-policy dataclass tuning remains local to `eye_policy.py`.

## Files

| File | Responsibility |
| --- | --- |
| `dialogue.py` | Dialogue loop, OpenAI-compatible streaming chat client, optional latest-frame attachment, TTS chunk emission, cancellation handling. |
| `eye_policy.py` | Reads `AttentionState` and sends high-level eye/display commands with smoothing, deadzones, idle glances, and expressions. |
| `eyes_serial.py` | Async-friendly serial adapter for ESP32 eye firmware commands. |

## Runtime Behavior

### Dialogue

`dialogue_loop()` subscribes to `dialogue.*`.

When it receives `dialogue.user_utterance_final`:

1. Ensures the payload has a `request_id`.
2. Cancels any currently active dialogue tasks.
3. Optionally fetches the latest vision frame from `vision_service`.
4. Adds the user turn to `ConversationManager`.
5. Builds an OpenAI-compatible message list with `SYSTEM_PROMPT` and recent conversation turns.
6. If a frame is available, attaches it to the latest user message as a data URL image block.
7. Emits `dialogue.zero_response_started` and `dialogue.zero_thinking`.
8. Streams tokens from the local chat endpoint.
9. Emits `dialogue.zero_token` for every token.
10. Buffers text into chunk-sized boundaries and emits `dialogue.zero_response_chunk`.
11. Sends every chunk to TTS as `tts.say`.
12. On success, stores the assistant turn and emits `dialogue.zero_response_final`.
13. On cancellation, emits `dialogue.zero_response_cancelled`.
14. On failure, emits `dialogue.zero_response_error`.

Chunk flush behavior:

| Condition | Result |
| --- | --- |
| Buffer text length is at least 160 characters | Flush chunk. |
| Buffer ends in `.`, `!`, `?`, ellipsis, or newline and has at least 40 chars | Flush chunk. |
| Buffer ends in `,`, `;`, or `:` and has at least 80 chars | Flush chunk. |
| Stream ends with non-empty buffer | Flush final chunk. |

The default system prompt tells Zero to speak briefly, naturally, from an embodied perspective, and to use perception/memory only when provided.

### Eye Policy

`eye_policy_loop()` reads `AttentionState` and calls methods on an eye adapter if those methods exist:

| Attention mode | Behavior |
| --- | --- |
| `idle` | May call `glance_randomly()` based on idle probability and interval. |
| `attending` | Smoothly calls `look_at_screen_point((x, y))` toward target center and may briefly glance away from a face. |
| `listening` | Uses tighter deadzone and smoother movement; no social micro-glance. |
| `thinking` | Sets `expression("thinking")` and avoids constant random glances. |
| `speaking` | Sets `expression("speaking")`; may keep looking toward target if configured. |

Default `EyePolicyConfig` values:

| Field | Default | Behavior |
| --- | --- | --- |
| `tick_s` | `0.08` | Loop interval. |
| `deadzone` | `0.035` | Ignore small target movement. |
| `smoothing_alpha` | `0.28` | Exponential smoothing for gaze target. |
| `min_command_interval_s` | `0.08` | Minimum interval between look commands. |
| `idle_glance_probability` | `0.025` | Chance per tick to glance while idle after interval. |
| `idle_glance_min_interval_s` | `1.5` | Minimum time between idle glances. |
| `social_micro_glance_probability` | `0.006` | Chance per tick to briefly glance away while attending to a face. |
| `social_micro_glance_duration_s` | `0.25` | Duration of social micro-glance. |
| `listening_deadzone_scale` | `0.6` | Listening deadzone multiplier. |
| `listening_smoothing_alpha_scale` | `0.72` | Listening smoothing multiplier. |
| `look_while_speaking` | `True` | Whether eyes keep tracking target during speaking. |

### Eye Serial Adapter

`EyesSerial` opens a serial port unless mock mode is active. If `port is None`, mock mode is enabled by default and commands are printed.

Supported high-level methods and firmware commands:

| Method | Serial command |
| --- | --- |
| `ping()` | `PING` with ACK read |
| `status()` | `STATUS` with ACK read |
| `wake()` | `WAKE` |
| `sleep()` | `SLEEP` |
| `look_at_screen_point((x, y))` | `LOOK <0..1 x> <0..1 y>` |
| `gaze(x, y)` | `GAZE <-1..1 x> <-1..1 y>` |
| `glance_randomly()` | Random `LOOK` in a centered range |
| `expression(name)` | `EXPR <safe lowercase name>` |
| `blink()` | `BLINK` |
| `lid(level)` | `LID <0..1>` |
| `color(r, g, b)` | `COLOR <0..255 r> <0..255 g> <0..255 b>` |
| `background(r, g, b)` | `BG <0..255 r> <0..255 g> <0..255 b>` |
| `brightness(value)` | `BRIGHT <0..255>` |

## Command-Line Arguments

`behavior/` exposes no direct argparse CLI. It is started by:

```bash
python -m zero.main
```

Runtime connection config is loaded in `main.py` and supplied as function arguments:

| Function | Defaults used by `main.py` |
| --- | --- |
| `dialogue_loop` | Uses `services.llm.chat_url`, `services.llm.model`, and `services.vision.base_url`; local policy defaults include `max_recent_turns=8` and `attach_latest_frame=True`. |
| `eye_policy_loop` | Default `EyePolicyConfig`. |
| `EyesSerial` | Port from `hardware.eyes_serial_port`; `baudrate=115200`, `timeout=0.05`. |

## Endpoints

`behavior/` does not expose endpoints.

It consumes:

| Endpoint | Method | Used by | Behavior |
| --- | --- | --- | --- |
| `http://localhost:8081/v1/chat/completions` | `POST` | `stream_llm()` | Sends OpenAI-compatible `{"model","messages","stream":true}` and reads Server-Sent Event lines. |
| `http://localhost:9100/frame/latest.jpg` | `GET` | `VisionClient.latest_prompt_frame()` via `maybe_get_latest_frame()` | Fetches JPEG bytes for optional multimodal prompt attachment. |

## Emitted Events

| Publisher | Event | When emitted |
| --- | --- | --- |
| `dialogue.py` | `dialogue.zero_response_started` | Immediately before LLM streaming starts. |
| `dialogue.py` | `dialogue.zero_thinking` | Immediately after response start, to drive attention/eyes. |
| `dialogue.py` | `dialogue.zero_token` | For each non-empty streamed token. |
| `dialogue.py` | `dialogue.zero_response_chunk` | When buffered text reaches a flush boundary. |
| `dialogue.py` | `tts.say` | For each flushed response chunk. |
| `dialogue.py` | `dialogue.zero_response_final` | After LLM stream finishes successfully. |
| `dialogue.py` | `dialogue.zero_response_cancelled` | If the response task is cancelled. |
| `dialogue.py` | `dialogue.zero_response_error` | If LLM streaming or dialogue handling fails. |

`eye_policy.py` and `eyes_serial.py` do not publish events; they perform serial/adapter side effects.

## Subscribed Events

| Subscriber | Pattern/event | Behavior |
| --- | --- | --- |
| `dialogue_loop()` | `dialogue.*` | Handles user utterances and cancel requests. |
| `dialogue_loop()` | `dialogue.user_utterance_final` | Starts a new dialogue turn. |
| `dialogue_loop()` | `dialogue.cancel_requested` | Cancels by conversation/request id or all active turns. |
| `eye_policy_loop()` | none directly | Polls `AttentionState` instead of subscribing to bus events. |

## Payload Notes

`dialogue.user_utterance_final` input payload:

| Field | Required | Behavior |
| --- | --- | --- |
| `text` | yes | User text. Empty text is ignored. |
| `request_id` | no | Preserved through all response/TTS events. If absent, gateway/dialogue code supplies one. |
| `conversation_id` | no | Conversation to append to; if absent, `ConversationManager` creates one. |
| `stream` | no | Preserved from gateway input. |
| `stream_granularity` | no | Used by gateway routing, not directly by dialogue generation. |

`tts.say` output payload:

| Field | Value |
| --- | --- |
| `request_id` | Same request id as dialogue turn. |
| `conversation_id` | Same conversation id as dialogue turn when present. |
| `text` | Chunk text. |
