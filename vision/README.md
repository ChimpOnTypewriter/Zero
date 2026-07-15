# Vision Submodule

`vision/` owns camera frames, fast same-host frame transport, TensorRT-backed face detection, face tracking, optional ArcFace recognition, optional gaze estimation, face crop persistence, and vision event emission.

## Configuration

The frame service uses `services.vision`, gateway access uses `services.gateway`, camera identity uses `hardware`, transport/capture uses `vision_transport`, inference and tracking use `vision_inference`, engines use `models.vision`, and artifacts use `paths`. CLI options override `config.json`; `ZERO_CONFIG` selects another file.

## Files

| File | Responsibility |
| --- | --- |
| `vision_service.py` | Camera-owning FastAPI service. Captures CSI frames through GStreamer, stores a JPEG ring, publishes shared frames, and optionally emits `vision.frame_captured`. |
| `vision_worker.py` | Frame consumer and semantic worker. Runs RetinaFace, tracking, optional ArcFace, optional MobileGaze, optional face-crop persistence, and emits face events. |
| `vision_clients.py` | HTTP/shared-frame client for `vision_service` plus coalescing/retrying gateway emitter. |
| `frame_transport.py` | Double-buffered mmap transport at `/dev/shm/zero_vision_cam0` by default. |
| `vision_models.py` | TensorRT adapters for RetinaFace, ArcFace, and MobileGaze. |
| `face_types.py` | Shared face detection and track dataclasses. |
| `face_tracking.py` | Geometry and embedding-assisted track continuity. |
| `face_recognition.py` | JSON-backed known-face DB, ArcFace recognition, hysteresis, and optional anonymous enrollment. |
| `metrics.py` | Low-overhead internal metric snapshots and periodic log lines. |

## Runtime Behavior

### Frame Service

`vision_service.py` should be the only process that opens the CSI camera.

1. Builds a Jetson GStreamer pipeline using `nvarguscamerasrc`.
2. Reads BGR frames through OpenCV.
3. Rate-limits the pipeline to `--target-fps`.
4. Publishes the raw latest frame into the shared mmap transport unless `--no-shared-frame` is set.
5. JPEG-encodes frames on a bounded encoder thread.
6. Commits frames to an in-memory ring buffer.
7. Marks the shared frame committed after the JPEG/ring record is available.
8. Serves latest/ring JPEGs over HTTP.
9. Optionally emits `vision.frame_captured` to the gateway.
10. Stops the service on repeated camera read or encode failures.

The encoder queue keeps only the newest pending frame behind the active encoder job. Older pending frames are replaced so downstream workers do not lag.

### Vision Worker

`vision_worker.py` reads frames from shared memory when available and falls back to HTTP. It then:

1. Skips duplicate frames by frame id/timestamp or shared transport generation.
2. Runs RetinaFace detection.
3. Optionally computes selected ArcFace embeddings before tracking when association is ambiguous or a track needs embedding help.
4. Waits until the shared frame is committed, falling back to HTTP commit checks when needed.
5. Updates `FaceTracker` to produce active and lost tracks.
6. Optionally runs ArcFace recognition and known-face DB updates.
7. Optionally runs MobileGaze for due stable tracks.
8. Optionally saves face crop artifacts through `VisionSenseStore`.
9. Emits `vision.face_detected` for active tracks and `vision.face_lost` for lost tracks.
10. Logs stage metrics at `--metrics-log-interval`.

### Shared Frame Transport

Default path:

```text
/dev/shm/zero_vision_cam0
```

Behavior:

| Feature | Behavior |
| --- | --- |
| Slots | Two mmap slots with a global header and per-slot headers. |
| Locks | Byte-range advisory locks provide acquire/release ordering across processes. |
| Metadata | Frame id, camera id, wall timestamp, monotonic timestamp, width, height, generation, commit marker. |
| Staleness | `SharedFrameReader` can reject frames older than `max_age_s`. |
| Commit status | Worker can poll the private commit marker before processing/emitting. |

## HTTP Endpoints

Default service:

```text
http://localhost:9100
```

| Method/path | Success response | Error behavior |
| --- | --- | --- |
| `GET /health` | JSON with `ok`, `camera_running`, `frames_captured`, `last_error`, and `latest`. | Always returns JSON; `ok` is false when capture is not running or no latest frame exists. |
| `GET /metadata/latest` | Latest frame metadata: `camera_id`, `frame_id`, `timestamp`, `width`, `height`, `ring_size`. | `503` if no frames have been captured. |
| `GET /frame/latest.jpg` | JPEG bytes. Headers: `X-Frame-Id`, `X-Camera-Id`, `X-Timestamp`, `X-Frame-Width`, `X-Frame-Height`. | `503` if no frames have been captured. |
| `GET /frame/{frame_id}.jpg` | JPEG bytes for a ring-buffered frame with the same headers. | `404` if `frame_id` is not in the ring. |

## Command-Line Arguments

### `vision_service.py`

Run:

```bash
python -m zero.vision.vision_service [options]
```

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--host` | string, default `0.0.0.0` | FastAPI bind host. |
| `--port` | int, default `9100` | FastAPI bind port. |
| `--camera-id` | string, default `cam0` | Camera id used in frame ids and metadata. |
| `--sensor-id` | int, default `0` | Jetson CSI sensor id for `nvarguscamerasrc`. |
| `--capture-width` | int, default `1280` | CSI capture width. |
| `--capture-height` | int, default `720` | CSI capture height. |
| `--display-width` | int, default `640` | Output frame width after conversion. |
| `--display-height` | int, default `480` | Output frame height after conversion. |
| `--framerate` | int, default `30` | CSI camera framerate in the GStreamer pipeline. |
| `--target-fps` | float, default `10.0` | Output frame rate used by `videorate` and capture pacing. |
| `--flip-method` | int, default `2` | `nvvidconv flip-method` value. |
| `--max-consecutive-failures` | int, default `20` | Capture/encode failure count before stopping. |
| `--encoder-queue-size` | int, default `2` | Bounded pending JPEG encode queue. |
| `--metrics-log-interval` | float seconds, default `30.0` | Periodic metrics log interval; `0` disables logging. |
| `--jpeg-quality` | int, default `85` | JPEG quality for HTTP ring buffer frames. |
| `--ring-size` | int, default `32` | Number of JPEG frames retained in memory. |
| `--shared-frame-path` | path, default `/dev/shm/zero_vision_cam0` | mmap shared-frame path. |
| `--no-shared-frame` | flag, default off | Disables shared frame writer. |
| `--gateway` | URL, default `services.gateway.ws_url` | Gateway URL for optional frame events; emission still requires `--emit-frame-events`. |
| `--emit-frame-events` | flag, default off | Enables `vision.frame_captured` events. |
| `--emit-every-n` | int, default `1` | Emit every N committed frames when frame events are enabled. |

### `vision_worker.py`

Run:

```bash
python -m zero.vision.vision_worker [options]
```

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--vision-url` | URL, default `http://localhost:9100` | Base URL for frame service fallback and prompt/ring access. |
| `--shared-frame-path` | path, default `/dev/shm/zero_vision_cam0` | Shared frame reader path. |
| `--no-shared-frame` | flag, default off | Forces HTTP frame fetching only. |
| `--max-frame-age` | float seconds, default `0.5` | Reject frames older than this when timestamp is available. |
| `--gateway` | URL, default `ws://localhost:9000` | Gateway URL for emitted events. |
| `--engine` | path, default `models.vision.detector_engine` | RetinaFace TensorRT engine. |
| `--input-name` | string, default `models.vision.detector_input` | RetinaFace TensorRT input tensor name. |
| `--input-width` | int, default `640` | RetinaFace input width. |
| `--input-height` | int, default `640` | RetinaFace input height. |
| `--fps` | float, default `10.0` | Worker loop target rate. |
| `--frame-commit-timeout` | float seconds, default `0.25` | Max wait for shared frame commit before dropping. |
| `--metrics-log-interval` | float seconds, default `30.0` | Periodic metrics log interval; `0` disables logging. |
| `--confidence` | float, default `0.65` | RetinaFace confidence threshold. |
| `--nms` | float, default `0.4` | RetinaFace NMS threshold. |
| `--match-distance` | float, default `0.18` | Tracker normalized center-distance scale. |
| `--max-missing-frames` | int, default `5` | Frames missed before a lost event is emitted. |
| `--min-hits-to-emit` | int, default `1` | Track hits required before emitting active tracks. |
| `--iou-match-threshold` | float, default `0.20` | Minimum useful IoU signal for matching. |
| `--embedding-match-threshold` | float, default `0.35` | Cosine similarity threshold for embedding match. |
| `--ghost-ttl` | float seconds, default `1.5` | Time to retain lost ghost tracks for reacquisition. |
| `--spatial-weight` | float, default `0.45` | Match score weight for spatial proximity. |
| `--iou-weight` | float, default `0.25` | Match score weight for IoU. |
| `--embedding-weight` | float, default `0.30` | Match score weight for ArcFace embedding. |
| `--min-combined-score` | float, default `0.42` | Minimum combined score for track assignment. |
| `--arcface-engine` | path, default `models.vision.arcface_engine` | Enables ArcFace recognition/tracking embeddings. |
| `--arcface-input-name` | string, default `models.vision.arcface_input` | ArcFace input tensor name. |
| `--arcface-layout` | `nhwc`, `chw`; default `chw` | ArcFace input layout. |
| `--known-faces` | path, default `data/known_faces.json` | JSON known-face database. |
| `--gaze-engine` | path, default `models.vision.gaze_engine` | Enables MobileGaze. |
| `--gaze-input-name` | string, default `models.vision.gaze_input` | MobileGaze input tensor name. |
| `--gaze-input-width` | int, default `448` | Gaze input width. |
| `--gaze-input-height` | int, default `448` | Gaze input height. |
| `--gaze-layout` | `nhwc`, `chw`; default `chw` | Gaze model input layout. |
| `--gaze-color-order` | `rgb`, `bgr`; default `rgb` | Channel order for gaze preprocessing. |
| `--gaze-normalize` | `imagenet`, `zero_one`, `minus_one_one`, `none`; default `imagenet` | Gaze preprocessing normalization. |
| `--gaze-output-mode` | `auto`, `yaw_pitch`, `vector`; default `auto` | How to interpret gaze model outputs. |
| `--gaze-at-camera-yaw-threshold` | float, default `0.18` | Absolute yaw threshold for `gaze_at_camera`. |
| `--gaze-at-camera-pitch-threshold` | float, default `0.18` | Absolute pitch threshold for `gaze_at_camera`. |
| `--gaze-crop-scale` | float, default `1.25` | Face crop scale for gaze model input. |
| `--gaze-min-track-hits` | int, default `3` | Track hits required before gaze estimation. |
| `--gaze-interval` | float seconds, default `0.15` | Minimum time between gaze estimates for one track. |
| `--recognition-threshold` | float, default `0.45` | Known-face cosine similarity threshold. |
| `--auto-enroll-max-similarity` | float, default `0.30` | Existing-person similarity cutoff during auto-enrollment. |
| `--recognition-min-track-hits` | int, default `3` | Track hits required before recognition. |
| `--recognition-min-face-size` | float, default `0.015` | Minimum normalized face area for recognition. |
| `--recognition-min-face-confidence` | float, default `0.75` | Minimum detection confidence for recognition. |
| `--recognition-interval` | float seconds, default `1.0` | Minimum time between recognition attempts per track. |
| `--enroll-samples` | int, default `5` | Samples required for anonymous auto-enrollment. |
| `--enrollment-consistency` | float, default `0.70` | Mean embedding consistency required for auto-enrollment. |
| `--recognition-hysteresis-hits` | int, default `2` | Repeated matches required before switching identity. |
| `--recognition-buffer-ttl` | float seconds, default `8.0` | TTL for per-track recognition buffers. |
| `--no-auto-enroll` | flag, default `True` | Auto-enrollment is disabled by default in the current parser. |
| `--sense-store-root` | path, default `data/senses` | Root for stored face crops. |
| `--enable-sense-store` | flag, default `True` | Sense store is enabled by default in the current parser. |
| `--sense-store-ttl-s` | float, default `600.0` | TTL for vision sense artifacts. |
| `--save-face-crops` | flag, default `True` | Face crop saving is enabled by default in the current parser. |
| `--save-unknown-faces` | flag, default off | Also save crops for unknown faces. |
| `--save-face-crops-every-s` | float seconds, default `0.0` | Debug periodic crop saving interval per track. `0` disables periodic saves. |

## Emitted Events

| Publisher | Event | When emitted | Payload highlights |
| --- | --- | --- | --- |
| `vision_service.py` | `vision.frame_captured` | Only when `--gateway` and `--emit-frame-events` are set. | `camera_id`, `frame_id`, `timestamp`, `width`, `height`. |
| `vision_worker.py` | `vision.face_detected` | For every active track that meets `--min-hits-to-emit`. | `track_id`, normalized `center`, normalized `bbox`, `size`, `confidence`, timestamps, hit counts, optional landmarks, recognition, gaze, and `face_crop_artifact_id`. |
| `vision_worker.py` | `vision.face_lost` | Once a track exceeds `--max-missing-frames`. | `track_id`, `last_center`, `last_bbox`, `last_seen`, hit counts, optional recognition status. |

The codebase defines schemas for `vision.object_detected`, `vision.object_lost`, and `vision.scene_described`, but the current `vision_worker.py` does not emit object or scene events.

## Subscribed Events

`vision/` services do not subscribe to gateway events. They only emit to the gateway.

Frame consumers:

| Consumer | Source |
| --- | --- |
| `VisionClient.latest_frame()` | Shared frame transport first, then `GET /frame/latest.jpg`. |
| `VisionClient.latest_frame_if_new()` | Shared frame generation check, then HTTP fallback. |
| `VisionClient.latest_prompt_frame()` | `GET /frame/latest.jpg` without JPEG pixel decode. |

## Gateway Delivery Behavior

`vision_clients.GatewayEmitter` isolates inference from WebSocket delivery:

| Feature | Behavior |
| --- | --- |
| Queue size | Default `256`. |
| Coalescing | Pending `vision.face_detected` events for the same `track_id` are updated in place. |
| TTL | Face detections default to a `1.0` second max age and TTL. |
| Critical events | `vision.face_lost` and identity-state changes are retried. |
| Retries | Default `critical_retries=3`, exponential retry backoff from `0.1` seconds. |
| In-flight window | Default `8` events per ack window. |
| Ack timeout | Default `0.2` seconds. |
| Identity state | Recognition state is marked delivered only after gateway ACK. |

## Known Face DB

`KnownFaceDB` stores JSON at `--known-faces` with this shape:

```json
{
  "version": 1,
  "next_auto_index": 1,
  "people": {
    "person_id": {
      "person_id": "person_id",
      "name": "Optional Name",
      "status": "named",
      "centroid": [0.0],
      "sample_count": 1,
      "seen_count": 1,
      "first_seen": 0.0,
      "last_seen": 0.0
    }
  }
}
```

Persistence is coalesced on a background writer and flushed on close.

## Artifact Behavior

When sense-store crop saving is active, face crops are written under:

```text
data/senses/vision/YYYY/MM/DD/
```

Artifacts are indexed in:

```text
data/senses/index.sqlite3
data/senses/manifest.jsonl
data/senses/index.json
```

Crop metadata can include track id, frame id, camera id, bbox, recognized id/name, gaze state, and gaze confidence.
