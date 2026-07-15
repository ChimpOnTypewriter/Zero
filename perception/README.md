# Perception Submodule

`perception/` keeps Zero's present-tense world model and attention target. It reduces event streams into structured state and decides what currently matters, but it does not call detectors, move eyes, play audio, or write long-term memory.

## Configuration

This module has no direct file-path, URL, or CLI configuration. It receives the configured event bus and runtime collaborators from `main.py`. Its face/object timeout constants remain module-local policy rather than deployment configuration.

## Files

| File | Responsibility |
| --- | --- |
| `perception_state.py` | Dataclasses for `PerceptionState`, visible faces/objects, and current audio observation. |
| `perception.py` | Event reducer for `vision.*` and `audio.*`; expires stale observations. |
| `attention.py` | Scores face/object targets, tracks attention mode, and reacts to audio/dialogue/control lifecycle events. |

## Runtime Behavior

### Perception State

`PerceptionState.snapshot()` returns:

| Field | Meaning |
| --- | --- |
| `latest_frame_id` | Most recent frame id seen from vision events. |
| `updated_at` | Last state mutation time. |
| `scene_summary` | Latest scene description text, when provided. |
| `scene_summary_timestamp` | Time of the latest scene summary. |
| `audio` | `AudioObservation.snapshot()`. |
| `faces` | Map from face track id to face observation snapshots. |
| `objects` | Map from object track id to object observation snapshots. |
| `metadata` | Miscellaneous reducer metadata such as camera id. |

`FaceObservation` includes normalized center, size, confidence, recognition metadata, speaking metadata, gaze metadata, and arbitrary event metadata.

`ObjectObservation` includes track id, label, normalized center, size, confidence, optional motion, and arbitrary metadata.

`AudioObservation` includes speech activity, inferred speaker identity/track, source direction/confidence, latest utterance text/id/timing, and last audio timing.

### `perception_loop`

`perception_loop()` subscribes to `vision.*` and `audio.*`.

| Input event | State behavior |
| --- | --- |
| `vision.frame_captured` | Updates `latest_frame_id`, `metadata.camera_id`, and `updated_at`. |
| `vision.face_detected` | Creates or updates a `FaceObservation`; propagates recognition, gaze, speaking, frame, and camera metadata. |
| `vision.face_lost` | Removes the face track and clears speaker assignment if that face was the inferred speaker. |
| `vision.object_detected` | Creates or updates an `ObjectObservation`. |
| `vision.object_lost` | Removes the object track. |
| `vision.scene_described` | Updates `scene_summary`, timestamp, and optional latest frame id. |
| `audio.user_started_speaking` | Marks speech active and infers probable speaker from visible faces. |
| `audio.user_stopped_speaking` | Marks speech inactive, records audio timing, clears speaking flags. |
| `audio.user_utterance_final` | Records last utterance id/text/timing and refreshes recognized speaker metadata. |

Stale observations are expired by a background task:

| Timeout | Default |
| --- | --- |
| Face timeout | `5.0` seconds |
| Object timeout | `5.0` seconds |
| Expiration loop interval | `0.25` seconds |

`publish_updates` exists as a function argument, but `perception.updated` publication is currently disabled in code comments.

### Speaker Inference

When speech starts:

1. All face `speaking` flags are cleared.
2. If exactly one face is visible, that face becomes the probable speaker with confidence `0.75`.
3. If multiple faces are visible, the reducer scores recency, recognition, confidence, and size.
4. If the best multi-face score is below `0.45`, speaker remains unknown.
5. If a speaker is chosen, the corresponding face receives `speaking=True`, and `AudioObservation` stores speaker track and recognition metadata.

### Attention State

`AttentionState.snapshot()` returns:

| Field | Meaning |
| --- | --- |
| `mode` | One of `idle`, `attending`, `listening`, `speaking`, or `thinking`. |
| `target` | Current target dictionary, normally a face or object. |
| `last_face_seen` | Last time a face target was selected. |
| `social_engagement` | Floating score from `0.0` to `1.0`. |
| `updated_at` | Last attention update time. |
| `last_target_change` | Time of last target identity/kind change. |

Target selection:

| Candidate | Score factors |
| --- | --- |
| Face | Confidence, size, screen-center proximity, recognition bonus, speaking bonus, gaze-at-camera bonus, freshness. |
| Object | Confidence, size, screen-center proximity, motion, freshness. |

Defaults:

| Setting | Default | Behavior |
| --- | --- | --- |
| `switch_margin` | `0.18` | New target must beat current target by this margin unless current disappeared. |
| `current_target_bonus` | `0.22` | Stabilizes the current target. |
| `min_score` | `0.25` | Minimum viable attention target score. |
| `attention_loop tick_s` | `0.1` | Attention update interval. |
| `disengage_delay_s` | `1.25` | Keeps attending briefly after target disappears. |

## Command-Line Arguments

`perception/` exposes no direct CLI. It is started by:

```bash
python -m zero.main
```

Relevant function defaults:

| Function | Defaults |
| --- | --- |
| `perception_loop()` | `face_timeout_s=5.0`, `object_timeout_s=5.0`, `expire_interval_s=0.25`, `publish_updates=False`. |
| `attention_loop()` | `tick_s=0.1`, `disengage_delay_s=1.25`. |

## Endpoints

`perception/` exposes no HTTP or WebSocket server.

Perception and attention snapshots are exposed indirectly through the core gateway:

```json
{"op":"state.get","keys":["attention","perception"]}
```

The gateway replies with:

```json
{"op":"state.snapshot","state":{"attention":{},"perception":{}}}
```

## Emitted Events

No events are emitted by default.

`perception_loop()` contains disabled code paths for `perception.updated`; if re-enabled, that event would carry `PerceptionState.snapshot()` with required fields `updated_at`, `audio`, `faces`, and `objects`.

## Subscribed Events

| Loop | Event/pattern | Behavior |
| --- | --- | --- |
| `perception_loop()` | `vision.*` | Reduces frame, face, object, and scene events into `PerceptionState`. |
| `perception_loop()` | `audio.*` | Reduces speech lifecycle and final utterance events into `AudioObservation`. |
| `attention_loop()` listener | `audio.user_started_speaking` | Forces `listening` mode and may target inferred speaker. |
| `attention_loop()` listener | `audio.user_stopped_speaking` | Releases forced listening; returns to attending or idle. |
| `attention_loop()` listener | `dialogue.user_utterance_final` | Forces `thinking`. |
| `attention_loop()` listener | `dialogue.zero_thinking` | Forces `thinking`. |
| `attention_loop()` listener | `dialogue.zero_started_speaking` | Forces `speaking`. |
| `attention_loop()` listener | `dialogue.zero_finished_speaking` | Releases forced speaking; returns to attending or idle. |
| `attention_loop()` listener | `control.sleep` | Clears target, engagement, face timestamp, and returns to idle. |

## State Consumers

| Consumer | State used |
| --- | --- |
| `behavior.eye_policy` | Reads `AttentionState.mode` and `AttentionState.target` to move eyes and set expressions. |
| `audio.audio_policy` | Reads attention and perception to decide whether a speech utterance should become dialogue. |
| `core.gateway` | Serves snapshots through `state.get`. |
| `behavior.dialogue` | Does not directly read `PerceptionState`; it can attach a latest frame via `vision/`. |
