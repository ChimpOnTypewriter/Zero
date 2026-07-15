# Tools Submodule

`tools/` contains event-ledger utilities. These tools are meant for validation, inspection, and replay without changing runtime services.

## Configuration

Both tools get their default event log from `paths.events` in `config.json`. `ZERO_CONFIG` selects another config, while `--log` takes precedence for a single invocation.

## Files

| File | Responsibility |
| --- | --- |
| `validate_event_log.py` | Streams a JSONL event ledger and validates payloads against `core.event_schemas.EVENT_SCHEMAS`. |
| `replay_events.py` | Reconstructs events from JSONL and replays them through an in-process `EventBus`. |

Both tools add the project root to `sys.path`, so they can be run from most working directories.

## `validate_event_log.py`

Run:

```bash
python tools/validate_event_log.py
python tools/validate_event_log.py --log data/logs/events.jsonl --strict
```

### Command-Line Arguments

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `log_path` | optional positional path | Event log path. Used when `--log` is not supplied. |
| `--log` | path, default `data/logs/events.jsonl` | Event log path. Takes precedence over positional path. |
| `--strict` | flag, default off | Exit `1` when validation errors are found. Without strict mode, validation issues are printed but exit code remains `0`. |

### Runtime Behavior

1. Opens the log as UTF-8 with BOM tolerance.
2. Streams non-empty lines.
3. Parses JSON.
4. Accepts current and legacy event type fields: `event_type` or `type`.
5. Requires payload to be a JSON object.
6. Looks up the event type in `EVENT_SCHEMAS`.
7. Checks required fields and suspicious field types.
8. Treats `"<omitted>"` as valid for sanitized large/binary fields.
9. Prints up to 20 representative issues plus aggregate counts.

### Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Log read succeeded; no strict failure. |
| `1` | Strict mode found validation errors. |
| `2` | The log could not be opened/read. |

### Events

No events are emitted or subscribed. This tool only reads files.

### Endpoints

None.

## `replay_events.py`

Run:

```bash
python tools/replay_events.py --dry-run --from-type vision.* --max 20
python tools/replay_events.py --log data/logs/events.jsonl --speed 2.0
```

### Command-Line Arguments

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--log` | path, default `data/logs/events.jsonl` | JSONL event log to read. |
| `--speed` | float greater than zero, default `1.0` | Timing multiplier for inter-event delays. `2.0` replays twice as fast. |
| `--from-type` | prefix string or `None` | Replays only event types that start with the prefix. `vision.*` and `vision.` both match `vision.` prefixes. |
| `--dry-run` | flag, default off | Prints reconstructed events without publishing and skips replay delays. |
| `--max` | int >= 0 or omitted | Maximum events to replay. `0` replays none. |

### Runtime Behavior

1. Parses each line into a `core.event_bus.Event`.
2. Accepts current and legacy fields: `type`/`event_type`, `timestamp`/`logged_at`, `id`/`event_id`.
3. Validates timestamps, payload object shape, priority, TTL, id, and source.
4. Filters by type prefix when requested.
5. In dry-run mode, prints `Event.to_dict()` JSON without delays.
6. In replay mode, sleeps according to original inter-event timestamp deltas divided by `--speed`.
7. Publishes events into an in-process `EventBus` with a no-op logger to avoid writing them back to the source ledger.

Important limitation: this tool does not connect to the WebSocket gateway. It replays into a local in-process bus. Add subscribers in code/tests if you need side effects.

### Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Replay or dry run succeeded. |
| `1` | Invalid arguments, unreadable file, or parse error. |

### Events

| Mode | Behavior |
| --- | --- |
| `--dry-run` | Emits no events; prints reconstructed events. |
| Replay mode | Publishes reconstructed events to an in-process `EventBus`. |

### Endpoints

None.
