import asyncio
import io
import json

from tools.replay_events import parse_event_line, replay_events, type_matches


class RecordingBus:
    def __init__(self):
        self.events = []

    async def publish(self, event):
        self.events.append(event)


def test_parse_eventlogger_record():
    event = parse_event_line(
        json.dumps(
            {
                "logged_at": "2026-07-07T12:00:00+00:00",
                "event_id": "event-1",
                "event_type": "vision.face_detected",
                "payload": {"track_id": "face-1"},
            }
        )
    )

    assert event.type == "vision.face_detected"
    assert event.id == "event-1"
    assert event.source == "replay"
    assert event.timestamp == 1783425600.0
    assert event.payload == {"track_id": "face-1"}


def test_type_prefix_filter_accepts_plain_and_wildcard_prefixes():
    assert type_matches("vision.face_detected", "vision.")
    assert type_matches("vision.face_detected", "vision.*")
    assert not type_matches("audio.speech_started", "vision.*")


def test_dry_run_prints_without_publishing():
    event = parse_event_line(
        '{"type":"test.ready","timestamp":10,"payload":{"ok":true}}'
    )
    bus = RecordingBus()
    output = io.StringIO()

    count = asyncio.run(replay_events([event], bus, dry_run=True, output=output))

    printed = json.loads(output.getvalue())
    assert count == 1
    assert printed["type"] == "test.ready"
    assert printed["payload"] == {"ok": True}
    assert bus.events == []
