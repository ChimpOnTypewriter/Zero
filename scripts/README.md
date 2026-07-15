# Scripts Submodule

`scripts/` contains ad hoc diagnostics and a repeatable audio microbenchmark. These are not long-running production services.

## Configuration

`log_monitor.py` and `weirdness.py` read `paths.events` through the central loader. Set `ZERO_CONFIG` to select another layout. The audio benchmark has no shared runtime paths and retains benchmark-only arguments.

## Files

| File | Responsibility |
| --- | --- |
| `audio_pipeline_benchmark.py` | Measures allocation-sensitive audio operations: resampling, WAV encoding/decoding, and 10 ms frame adaptation. |
| `log_monitor.py` | Hardcoded quick printer for event log timestamp/type/source fields. |
| `weirdness.py` | Hardcoded inspection script for face metadata in event payloads. |
| `rt-monitor` | Runtime monitor helper executable/script. Its contents are not Python and no argparse surface was detected. |

## `audio_pipeline_benchmark.py`

Run:

```bash
python scripts/audio_pipeline_benchmark.py --seconds 5 --iterations 5
```

### Command-Line Arguments

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--seconds` | float, default `5.0` | Duration of generated benchmark audio. Clamped to at least `0.01`. |
| `--iterations` | int, default `5` | Number of measured iterations per operation. Clamped to at least `1`. |

### Runtime Behavior

The benchmark generates sine-wave arrays and reports JSON with median/max timing and peak Python allocation bytes for:

| Benchmark key | Operation |
| --- | --- |
| `resample_44k1_to_48k_stereo` | `audio.audio_io.resample_audio(stereo, 44100, 48000)`. |
| `float32_to_pcm16_wav` | `audio.pcm.pcm16_wav_bytes(...)`. |
| `wav_decode_to_float32` | `audio.playback.wav_bytes_to_float32(...)`. |
| `ten_ms_frame_adapter` | Repeated `TenMsFrameAdapter.push(...)`. |

Output shape:

```json
{
  "seconds": 5.0,
  "resample_44k1_to_48k_stereo": {
    "iterations": 5,
    "median_ms": 0.0,
    "max_ms": 0.0,
    "python_peak_bytes": 0
  }
}
```

### Events and Endpoints

No events are emitted or subscribed. No endpoints are exposed or consumed.

## `log_monitor.py`

Run:

```bash
python scripts/log_monitor.py
```

Runtime behavior:

| Behavior | Detail |
| --- | --- |
| Input | `paths.events` from `config.json`. |
| Parse | Reads all lines into memory and parses JSON. |
| Output | Prints `<logged_at> ---- <event_type> ---- <source>`. |
| Source field | Reads `event_source`, falling back to string `null`. Current `EventLogger` records do not normally include `event_source`. |

Command-line arguments: none.

Events/endpoints: none.

## `weirdness.py`

Run:

```bash
python scripts/weirdness.py
```

Runtime behavior:

| Behavior | Detail |
| --- | --- |
| Input | `paths.events` from `config.json`. |
| Parse | Reads all lines into memory and parses JSON. |
| Inspection | Looks for event payloads with `faces`; flags faces whose `metadata` lacks `face_crop_artifact_id`. |
| Output | Prints the first payload keys, count of flagged events, and up to two example events. |

Command-line arguments: none.

Events/endpoints: none.

## Notes

These scripts are intended for local diagnosis and share the configured event-log path. Prefer `tools/validate_event_log.py` for schema validation and `memory/memory_selection_metrics.py` for memory pipeline reporting.
