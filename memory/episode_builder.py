#!/usr/bin/env python3
"""
episode_builder.py

Offline / low-priority episodic segmentation for Zero.

Design rule:
    EventLog preserves chronology.
    SenseStore preserves evidence.
    EpisodeBuilder preserves attentional coherence.

V1 goals:
- Read append-only events.jsonl.
- Keep a small prelude buffer.
- Build episodes around attention/perception/dialogue boundaries.
- Write append-only episodes.jsonl.
- Avoid model calls, embeddings, summaries, or belief updates.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
from ..config import get, path
DEFAULT_EVENT_LOG_PATH = path("paths.events")
DEFAULT_EPISODE_LOG_PATH = path("paths.episodes")


PERCEPTION_UPDATED = "perception.updated"

VISION_FACE_DETECTED = "vision.face_detected"
VISION_FACE_LOST = "vision.face_lost"
VISION_OBJECT_DETECTED = "vision.object_detected"
VISION_OBJECT_LOST = "vision.object_lost"

AUDIO_USER_STARTED_SPEAKING = "audio.user_started_speaking"
AUDIO_USER_STOPPED_SPEAKING = "audio.user_stopped_speaking"
AUDIO_USER_UTTERANCE_FINAL = "audio.user_utterance_final"
AUDIO_BARGE_IN_DETECTED = "audio.barge_in_detected"
AUDIO_UTTERANCE_ACCEPTED = "audio.utterance_accepted"
AUDIO_UTTERANCE_REJECTED = "audio.utterance_rejected"

DIALOGUE_USER_UTTERANCE_FINAL = "dialogue.user_utterance_final"
DIALOGUE_ZERO_THINKING = "dialogue.zero_thinking"
DIALOGUE_ZERO_STARTED_SPEAKING = "dialogue.zero_started_speaking"
DIALOGUE_ZERO_FINISHED_SPEAKING = "dialogue.zero_finished_speaking"
DIALOGUE_ZERO_RESPONSE_STARTED = "dialogue.zero_response_started"
DIALOGUE_ZERO_RESPONSE_FINAL = "dialogue.zero_response_final"
DIALOGUE_ZERO_RESPONSE_CANCELLED = "dialogue.zero_response_cancelled"
DIALOGUE_ZERO_RESPONSE_ERROR = "dialogue.zero_response_error"

CONTROL_SLEEP = "control.sleep"
CONTROL_WAKE = "control.wake"


MEANINGFUL_EVENT_TYPES = {
    PERCEPTION_UPDATED,
    VISION_FACE_DETECTED,
    VISION_FACE_LOST,
    VISION_OBJECT_DETECTED,
    VISION_OBJECT_LOST,
    AUDIO_USER_STARTED_SPEAKING,
    AUDIO_USER_STOPPED_SPEAKING,
    AUDIO_USER_UTTERANCE_FINAL,
    AUDIO_BARGE_IN_DETECTED,
    AUDIO_UTTERANCE_ACCEPTED,
    AUDIO_UTTERANCE_REJECTED,
    DIALOGUE_USER_UTTERANCE_FINAL,
    DIALOGUE_ZERO_THINKING,
    DIALOGUE_ZERO_STARTED_SPEAKING,
    DIALOGUE_ZERO_FINISHED_SPEAKING,
    DIALOGUE_ZERO_RESPONSE_STARTED,
    DIALOGUE_ZERO_RESPONSE_FINAL,
    DIALOGUE_ZERO_RESPONSE_CANCELLED,
    DIALOGUE_ZERO_RESPONSE_ERROR,
    CONTROL_SLEEP,
    CONTROL_WAKE,
}


HARD_BOUNDARY_EVENTS = {
    CONTROL_SLEEP,
    CONTROL_WAKE,
    DIALOGUE_ZERO_RESPONSE_FINAL,
    DIALOGUE_ZERO_RESPONSE_CANCELLED,
    DIALOGUE_ZERO_RESPONSE_ERROR,
}


@dataclass(slots=True)
class LoggedEventView:
    """Normalized view of one line from events.jsonl."""

    event_id: str
    event_type: str
    logged_at: str | None
    timestamp: float | None
    payload: dict[str, Any]
    raw: dict[str, Any]

    @property
    def t(self) -> float:
        if self.timestamp is not None:
            return self.timestamp
        parsed = parse_time(self.logged_at)
        return parsed if parsed is not None else time.time()


@dataclass(slots=True)
class AttentionSignature:
    mode: str = "unknown"
    target_kind: str | None = None
    target_id: str | None = None
    target_label: str | None = None
    target_name: str | None = None

    def key(self) -> tuple[str, str | None, str | None]:
        return (self.mode, self.target_kind, self.target_id)

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "target_kind": self.target_kind,
            "target_id": self.target_id,
            "target_label": self.target_label,
            "target_name": self.target_name,
        }


@dataclass(slots=True)
class Episode:
    episode_id: str
    started_at: str
    ended_at: str
    duration_s: float
    boundary_reason: str
    attention: dict[str, Any]
    prelude_event_ids: list[str] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)
    artifact_ids: list[str] = field(default_factory=list)
    conversation_ids: list[str] = field(default_factory=list)
    event_types: dict[str, int] = field(default_factory=dict)
    salience: float = 0.0
    summary: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class OpenEpisode:
    episode_id: str
    started_t: float
    last_t: float
    attention: AttentionSignature
    prelude_events: list[LoggedEventView] = field(default_factory=list)
    events: list[LoggedEventView] = field(default_factory=list)
    artifact_ids: set[str] = field(default_factory=set)
    conversation_ids: set[str] = field(default_factory=set)
    salience: float = 0.0

    def add_event(self, event: LoggedEventView) -> None:
        self.events.append(event)
        self.last_t = max(self.last_t, event.t)
        self.artifact_ids.update(extract_artifact_ids(event.payload))
        self.conversation_ids.update(extract_conversation_ids(event.payload))
        self.salience += event_salience(event)

    def finalize(self, *, boundary_reason: str, ended_t: float | None = None) -> Episode:
        ended = ended_t if ended_t is not None else self.last_t
        duration = max(0.0, ended - self.started_t)

        event_types: dict[str, int] = {}
        for event in self.events:
            event_types[event.event_type] = event_types.get(event.event_type, 0) + 1

        return Episode(
            episode_id=self.episode_id,
            started_at=epoch_to_iso(self.started_t),
            ended_at=epoch_to_iso(ended),
            duration_s=duration,
            boundary_reason=boundary_reason,
            attention=self.attention.snapshot(),
            prelude_event_ids=[event.event_id for event in self.prelude_events],
            event_ids=[event.event_id for event in self.events],
            artifact_ids=sorted(self.artifact_ids),
            conversation_ids=sorted(self.conversation_ids),
            event_types=event_types,
            salience=clamp(self.salience, 0.0, 1.0),
            summary=None,
            metadata={
                "event_count": len(self.events),
                "prelude_count": len(self.prelude_events),
            },
        )


@dataclass(slots=True)
class EpisodeBuilderConfig:
    max_gap_s: float = 12.0
    prelude_s: float = 6.0
    min_events: int = 1
    min_duration_s: float = 0.0
    min_salience: float = 0.0
    include_perception_updated_in_episode: bool = False


class EpisodeBuilder:
    """
    Segment event log into coarse episodes.

    V1 segmentation principle:
        Episodes are stretches of attentional coherence.
    """

    def __init__(self, config: EpisodeBuilderConfig | None = None):
        self.cfg = config or EpisodeBuilderConfig()
        self.prelude: deque[LoggedEventView] = deque()
        self.current: OpenEpisode | None = None
        self.last_signature = AttentionSignature(mode="idle")

    def process(self, event: LoggedEventView) -> list[Episode]:
        finished: list[Episode] = []

        if not is_meaningful_event(event):
            self._remember_prelude(event)
            return finished

        signature = infer_attention_signature(event, self.last_signature)

        if event.event_type == PERCEPTION_UPDATED and not self.cfg.include_perception_updated_in_episode:
            self.last_signature = signature
            self._remember_prelude(event)
            return finished

        if self.current is None:
            self.current = self._start_episode(event, signature)
            self.current.add_event(event)
            self.last_signature = signature
            self._remember_prelude(event)
            return finished

        gap = max(0.0, event.t - self.current.last_t)
        boundary_reason = None

        if gap > self.cfg.max_gap_s:
            boundary_reason = "time_gap"
        elif event.event_type in HARD_BOUNDARY_EVENTS:
            boundary_reason = event.event_type
        elif attention_shifted(self.current.attention, signature):
            boundary_reason = "attention_shift"

        if boundary_reason is not None:
            maybe_episode = self._finalize_current(
                boundary_reason=boundary_reason,
                ended_t=event.t,
            )
            if maybe_episode is not None:
                finished.append(maybe_episode)
            self.current = self._start_episode(event, signature)

        self.current.add_event(event)
        self.last_signature = signature
        self._remember_prelude(event)
        return finished

    def flush(self, *, reason: str = "flush") -> Episode | None:
        return self._finalize_current(boundary_reason=reason)

    def _start_episode(self, event: LoggedEventView, signature: AttentionSignature) -> OpenEpisode:
        prelude_events = [e for e in self.prelude if event.t - e.t <= self.cfg.prelude_s]
        return OpenEpisode(
            episode_id=f"ep_{uuid.uuid4().hex[:12]}",
            started_t=event.t,
            last_t=event.t,
            attention=signature,
            prelude_events=prelude_events,
        )

    def _finalize_current(self, *, boundary_reason: str, ended_t: float | None = None) -> Episode | None:
        if self.current is None:
            return None

        episode = self.current.finalize(boundary_reason=boundary_reason, ended_t=ended_t)
        self.current = None

        if len(episode.event_ids) < self.cfg.min_events:
            return None
        if episode.duration_s < self.cfg.min_duration_s:
            return None
        if episode.salience < self.cfg.min_salience:
            return None
        return episode

    def _remember_prelude(self, event: LoggedEventView) -> None:
        self.prelude.append(event)
        cutoff = event.t - self.cfg.prelude_s
        while self.prelude and self.prelude[0].t < cutoff:
            self.prelude.popleft()


def is_meaningful_event(event: LoggedEventView) -> bool:
    if event.event_type in MEANINGFUL_EVENT_TYPES:
        return True

    payload = event.payload or {}
    if extract_artifact_ids(payload):
        return True
    if isinstance(payload.get("text"), str) and payload.get("text", "").strip():
        return True
    return False


def attention_shifted(previous: AttentionSignature, current: AttentionSignature) -> bool:
    if previous.key() == current.key():
        return False

    same_target = (
        previous.target_kind == current.target_kind
        and previous.target_id == current.target_id
        and previous.target_id is not None
    )

    soft_modes = {"thinking", "speaking", "listening", "attending"}
    if same_target and previous.mode in soft_modes and current.mode in soft_modes:
        return False

    return True


def infer_attention_signature(event: LoggedEventView, fallback: AttentionSignature) -> AttentionSignature:
    payload = event.payload or {}

    attention = payload.get("attention")
    if isinstance(attention, dict):
        return signature_from_attention_payload(attention, fallback)

    if event.event_type == PERCEPTION_UPDATED:
        return signature_from_perception_payload(payload, fallback)

    if event.event_type == VISION_FACE_DETECTED:
        track_id = str(payload.get("track_id") or payload.get("id") or "face")
        return AttentionSignature(
            mode="attending",
            target_kind="face",
            target_id=track_id,
            target_name=payload.get("recognized_name"),
        )

    if event.event_type in {AUDIO_USER_STARTED_SPEAKING, AUDIO_USER_UTTERANCE_FINAL}:
        speaker_track_id = payload.get("speaker_track_id")
        return AttentionSignature(
            mode="listening",
            target_kind="face" if speaker_track_id else fallback.target_kind,
            target_id=str(speaker_track_id) if speaker_track_id else fallback.target_id,
            target_name=payload.get("speaker_recognized_name") or fallback.target_name,
        )

    if event.event_type in {DIALOGUE_USER_UTTERANCE_FINAL, DIALOGUE_ZERO_THINKING}:
        return AttentionSignature(
            mode="thinking",
            target_kind=fallback.target_kind,
            target_id=fallback.target_id,
            target_label=fallback.target_label,
            target_name=fallback.target_name,
        )

    if event.event_type == DIALOGUE_ZERO_STARTED_SPEAKING:
        return AttentionSignature(
            mode="speaking",
            target_kind=fallback.target_kind,
            target_id=fallback.target_id,
            target_label=fallback.target_label,
            target_name=fallback.target_name,
        )

    if event.event_type == DIALOGUE_ZERO_FINISHED_SPEAKING:
        return AttentionSignature(
            mode="attending" if fallback.target_id else "idle",
            target_kind=fallback.target_kind,
            target_id=fallback.target_id,
            target_label=fallback.target_label,
            target_name=fallback.target_name,
        )

    if event.event_type in {VISION_FACE_LOST, CONTROL_SLEEP}:
        return AttentionSignature(mode="idle")

    return fallback


def signature_from_attention_payload(attention: dict[str, Any], fallback: AttentionSignature) -> AttentionSignature:
    target = attention.get("target")
    if not isinstance(target, dict):
        target = {}

    return AttentionSignature(
        mode=str(attention.get("mode") or fallback.mode or "unknown"),
        target_kind=target.get("kind") or fallback.target_kind,
        target_id=str(target.get("id")) if target.get("id") is not None else fallback.target_id,
        target_label=target.get("label") or fallback.target_label,
        target_name=target.get("recognized_name") or fallback.target_name,
    )


def signature_from_perception_payload(payload: dict[str, Any], fallback: AttentionSignature) -> AttentionSignature:
    audio = payload.get("audio") if isinstance(payload.get("audio"), dict) else {}
    faces = payload.get("faces") if isinstance(payload.get("faces"), dict) else {}

    if audio.get("is_speech_active"):
        speaker_track_id = audio.get("speaker_track_id")
        if speaker_track_id:
            return AttentionSignature(
                mode="listening",
                target_kind="face",
                target_id=str(speaker_track_id),
                target_name=audio.get("speaker_recognized_name"),
            )
        return AttentionSignature(
            mode="listening",
            target_kind=fallback.target_kind,
            target_id=fallback.target_id,
            target_label=fallback.target_label,
            target_name=fallback.target_name,
        )

    if faces:
        best_id = None
        best_face = None
        best_score = -1.0

        for track_id, face in faces.items():
            if not isinstance(face, dict):
                continue
            score = 0.0
            if face.get("recognized_id") or face.get("recognized_name"):
                score += 0.3
            if face.get("gaze_at_camera"):
                score += 0.2
            confidence = face.get("confidence")
            if isinstance(confidence, (int, float)):
                score += min(0.5, max(0.0, float(confidence)) * 0.5)
            if score > best_score:
                best_score = score
                best_id = str(track_id)
                best_face = face

        if best_id is not None:
            return AttentionSignature(
                mode="attending",
                target_kind="face",
                target_id=best_id,
                target_name=best_face.get("recognized_name") if best_face else None,
            )

    return fallback


def event_salience(event: LoggedEventView) -> float:
    payload = event.payload or {}
    et = event.event_type
    score = 0.0

    if et in {AUDIO_USER_STARTED_SPEAKING, AUDIO_USER_UTTERANCE_FINAL}:
        score += 0.25
    if et in {DIALOGUE_USER_UTTERANCE_FINAL, DIALOGUE_ZERO_RESPONSE_STARTED, DIALOGUE_ZERO_RESPONSE_FINAL}:
        score += 0.20
    if et == AUDIO_BARGE_IN_DETECTED:
        score += 0.35
    if et == VISION_FACE_DETECTED:
        if payload.get("recognized_id") or payload.get("recognized_name"):
            score += 0.15
        else:
            score += 0.35
        if payload.get("gaze_at_camera"):
            score += 0.15
    if et in HARD_BOUNDARY_EVENTS:
        score += 0.10

    artifacts = extract_artifact_ids(payload)
    score += min(0.30, 0.10 * len(artifacts))

    text = payload.get("text")
    if isinstance(text, str) and text.strip():
        score += 0.10

    return score


def extract_artifact_ids(value: Any) -> set[str]:
    ids: set[str] = set()

    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered == "artifact_id" or lowered.endswith("_artifact_id"):
                if child:
                    ids.add(str(child))
            elif lowered == "artifact_ids" and isinstance(child, list):
                ids.update(str(item) for item in child if item)
            else:
                ids.update(extract_artifact_ids(child))
    elif isinstance(value, list):
        for item in value:
            ids.update(extract_artifact_ids(item))

    return ids


def extract_conversation_ids(value: Any) -> set[str]:
    ids: set[str] = set()

    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered == "conversation_id":
                if child:
                    ids.add(str(child))
            elif lowered == "conversation_ids" and isinstance(child, list):
                ids.update(str(item) for item in child if item)
            else:
                ids.update(extract_conversation_ids(child))
    elif isinstance(value, list):
        for item in value:
            ids.update(extract_conversation_ids(item))

    return ids


def read_logged_events(path: str | Path) -> Iterable[LoggedEventView]:
    path = Path(path)
    if not path.exists():
        return

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                raw = json.loads(stripped)
            except Exception as exc:
                print(f"[episode_builder] bad json line {line_no}: {exc!r}")
                continue

            event_type = raw.get("event_type") or raw.get("type")
            if not event_type:
                continue

            payload = raw.get("payload") or {}
            if not isinstance(payload, dict):
                payload = {"value": payload}

            yield LoggedEventView(
                event_id=str(raw.get("event_id") or raw.get("id") or f"line_{line_no}"),
                event_type=str(event_type),
                logged_at=raw.get("logged_at"),
                timestamp=coerce_float(raw.get("timestamp") or payload.get("timestamp")),
                payload=payload,
                raw=raw,
            )


def build_episodes_from_events(events: Iterable[LoggedEventView], *, config: EpisodeBuilderConfig | None = None) -> list[Episode]:
    builder = EpisodeBuilder(config)
    episodes: list[Episode] = []

    for event in events:
        episodes.extend(builder.process(event))

    final = builder.flush(reason="end_of_log")
    if final is not None:
        episodes.append(final)

    return episodes


def write_episodes_jsonl(episodes: Iterable[Episode], path: str | Path, *, append: bool = True) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with path.open("a" if append else "w", encoding="utf-8") as f:
        for episode in episodes:
            f.write(json.dumps(episode.to_dict(), ensure_ascii=False, separators=(",", ":")))
            f.write("\n")
            count += 1

    return count


def epoch_to_iso(value: float) -> str:
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def parse_time(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except Exception:
        return None


def coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def run_once(*, event_log_path: str | Path, episode_log_path: str | Path, config: EpisodeBuilderConfig, append: bool = False) -> int:
    events = list(read_logged_events(event_log_path))
    episodes = build_episodes_from_events(events, config=config)
    return write_episodes_jsonl(episodes, episode_log_path, append=append)


async def run_daemon(*, event_log_path: str | Path, episode_log_path: str | Path, config: EpisodeBuilderConfig, poll_s: float = 5.0) -> None:
    """
    Simple low-priority daemon.

    V1 approach:
    - On each poll, rebuild episodes from the full event log.
    - Rewrite episodes.jsonl atomically.

    This is intentionally inefficient but robust for early logs.
    Later: store file offset + open episode state.
    """
    event_log_path = Path(event_log_path)
    episode_log_path = Path(episode_log_path)
    episode_log_path.parent.mkdir(parents=True, exist_ok=True)

    while True:
        try:
            events = list(read_logged_events(event_log_path))
            episodes = build_episodes_from_events(events, config=config)

            tmp = episode_log_path.with_suffix(episode_log_path.suffix + ".tmp")
            write_episodes_jsonl(episodes, tmp, append=False)
            os.replace(tmp, episode_log_path)

            print(f"[episode_builder] wrote {len(episodes)} episodes to {episode_log_path}")
        except Exception as exc:
            print(f"[episode_builder] daemon error: {exc!r}")

        await asyncio.sleep(poll_s)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build episodic memory records from Zero's event log.",
    )
    parser.add_argument("--events", default=str(DEFAULT_EVENT_LOG_PATH))
    parser.add_argument("--episodes", default=str(DEFAULT_EPISODE_LOG_PATH))
    parser.add_argument("--daemon", action="store_true", default=False)
    parser.add_argument("--poll-s", type=float, default=get("memory.episode_builder.poll_s"))
    parser.add_argument("--max-gap-s", type=float, default=get("memory.episode_builder.max_gap_s"))
    parser.add_argument("--prelude-s", type=float, default=get("memory.episode_builder.prelude_s"))
    parser.add_argument("--min-events", type=int, default=get("memory.episode_builder.min_events"))
    parser.add_argument("--min-duration-s", type=float, default=get("memory.episode_builder.min_duration_s"))
    parser.add_argument("--min-salience", type=float, default=get("memory.episode_builder.min_salience"))
    parser.add_argument("--include-perception-updated", action="store_true", default=False)
    parser.add_argument("--append", action="store_true", default=False)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> EpisodeBuilderConfig:
    return EpisodeBuilderConfig(
        max_gap_s=args.max_gap_s,
        prelude_s=args.prelude_s,
        min_events=args.min_events,
        min_duration_s=args.min_duration_s,
        min_salience=args.min_salience,
        include_perception_updated_in_episode=args.include_perception_updated,
    )


def main() -> None:
    args = parse_args()
    config = config_from_args(args)

    if args.daemon:
        asyncio.run(run_daemon(
            event_log_path=args.events,
            episode_log_path=args.episodes,
            config=config,
            poll_s=args.poll_s,
        ))
    else:
        count = run_once(
            event_log_path=args.events,
            episode_log_path=args.episodes,
            config=config,
            append=args.append,
        )
        print(f"[episode_builder] wrote {count} episodes to {args.episodes}")


if __name__ == "__main__":
    main()
