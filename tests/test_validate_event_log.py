import json

from core.event_types import DIALOGUE_USER_UTTERANCE_FINAL
from tools.validate_event_log import main, validate_event_log


def write_events(tmp_path, *events):
    path = tmp_path / "events.jsonl"
    path.write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    return path


def test_valid_event(tmp_path):
    path = write_events(
        tmp_path,
        {
            "event_type": DIALOGUE_USER_UTTERANCE_FINAL,
            "payload": {"text": "hello", "request_id": "req-1"},
        },
    )

    summary = validate_event_log(path)

    assert summary.total_events == 1
    assert summary.invalid_events == 0
    assert not summary.unknown_types


def test_unknown_event(tmp_path, capsys):
    path = write_events(
        tmp_path,
        {"event_type": "future.telepathy_received", "payload": {"signal": 42}},
    )

    summary = validate_event_log(path)

    assert summary.invalid_events == 1
    assert summary.unknown_types == {"future.telepathy_received": 1}
    assert summary.issues[0].code == "unknown_event_type"
    assert main([str(path), "--strict"]) == 1
    assert "Unknown types: 1" in capsys.readouterr().out


def test_missing_required_payload_field(tmp_path):
    path = write_events(
        tmp_path,
        {"event_type": DIALOGUE_USER_UTTERANCE_FINAL, "payload": {}},
    )

    summary = validate_event_log(path)

    assert summary.invalid_events == 1
    assert any(
        issue.code == "missing_required_field" and "'text'" in issue.message
        for issue in summary.issues
    )
