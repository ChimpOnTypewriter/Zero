import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from zero.memory.episode_builder import EpisodeBuilderConfig, run_once


def test_run_once_builds_episodes_from_event_log(tmp_path):
    events_path = tmp_path / "events.jsonl"
    episodes_path = tmp_path / "episodes.jsonl"
    events = [
        {"logged_at": "2026-06-13T12:00:00+00:00", "event_id": "event-1", "event_type": "vision.face_detected", "payload": {"track_id": "face-1", "face_crop_artifact_id": "vision-1"}},
        {"logged_at": "2026-06-13T12:00:01+00:00", "event_id": "event-2", "event_type": "audio.user_started_speaking", "payload": {"speaker_track_id": "face-1"}},
        {"logged_at": "2026-06-13T12:00:02+00:00", "event_id": "event-3", "event_type": "audio.user_utterance_final", "payload": {"speaker_track_id": "face-1", "text": "Hello", "audio_artifact_id": "audio-1", "conversation_id": "conv-1"}},
        {"logged_at": "2026-06-13T12:00:03+00:00", "event_id": "event-4", "event_type": "dialogue.zero_response_final", "payload": {"text": "Hello there", "conversation_id": "conv-1"}},
    ]
    events_path.write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )

    count = run_once(
        event_log_path=events_path,
        episode_log_path=episodes_path,
        config=EpisodeBuilderConfig(),
    )

    episodes = [
        json.loads(line)
        for line in episodes_path.read_text(encoding="utf-8").splitlines()
    ]
    event_ids = {
        event_id
        for episode in episodes
        for event_id in episode["event_ids"]
    }
    artifact_ids = {
        artifact_id
        for episode in episodes
        for artifact_id in episode["artifact_ids"]
    }
    conversation_ids = {
        conversation_id
        for episode in episodes
        for conversation_id in episode["conversation_ids"]
    }
    assert count == len(episodes)
    assert count > 0
    assert event_ids == {"event-1", "event-2", "event-3", "event-4"}
    assert artifact_ids == {"audio-1", "vision-1"}
    assert conversation_ids == {"conv-1"}
