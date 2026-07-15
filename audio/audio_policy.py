"""
audio_policy.py

Attention-gated audio policy for Zero.

Audio service hears.
Audio policy decides whether heard speech becomes dialogue.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from time import time
from typing import Any

from ..perception.attention import AttentionState
from ..core.event_bus import Event, EventBus
from ..core.event_types import AUDIO_USER_UTTERANCE_FINAL, DIALOGUE_USER_UTTERANCE_FINAL, AUDIO_UTTERANCE_ACCEPTED, AUDIO_UTTERANCE_REJECTED
from ..perception.perception_state import PerceptionState




@dataclass(slots=True)
class AudioPolicyConfig:
    threshold: float = 0.15
    force_accept: bool = False
    publish_decisions: bool = True

    listening_bonus: float = 0.35
    attending_bonus: float = 0.18
    face_target_bonus: float = 0.15
    recognized_target_bonus: float = 0.15
    speaker_match_bonus: float = 0.12
    social_engagement_weight: float = 0.35
    recent_interaction_bonus: float = 0.15
    name_bonus: float = 0.25
    zero_speaking_penalty: float = 0.50
    no_social_context_penalty: float = 0.15

    recent_interaction_window_s: float = 20.0

    zero_name_patterns: tuple[str, ...] = (
        r"\bzero\b",
        r"\b0\b",
        r"\bzeer[o0]\b",
    )


@dataclass(slots=True)
class AudioGateDecision:
    allow_dialogue: bool
    score: float
    threshold: float
    reasons: dict[str, float] = field(default_factory=dict)
    text: str = ""
    request_id: str | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "allow_dialogue": self.allow_dialogue,
            "score": self.score,
            "threshold": self.threshold,
            "reasons": self.reasons,
            "text": self.text,
            "request_id": self.request_id,
        }


def score_audio_utterance(
    *,
    payload: dict[str, Any],
    attention: AttentionState,
    perception: PerceptionState,
    config: AudioPolicyConfig,
) -> AudioGateDecision:
    text = str(payload.get("text") or "").strip()
    request_id = payload.get("request_id") or payload.get("utterance_id")

    if config.force_accept:
        return AudioGateDecision(
            allow_dialogue=True,
            score=1.0,
            threshold=config.threshold,
            reasons={"force_accept": 1.0},
            text=text,
            request_id=request_id,
        )

    reasons: dict[str, float] = {}
    mode = attention.mode
    target = attention.target or {}
    target_kind = target.get("kind")
    target_id = target.get("id")

    if mode == "listening":
        reasons["mode_listening"] = config.listening_bonus
    elif mode == "attending":
        reasons["mode_attending"] = config.attending_bonus

    if target_kind == "face":
        reasons["target_face"] = config.face_target_bonus
        if target.get("recognized_id") or target.get("recognized_name"):
            reasons["recognized_target"] = config.recognized_target_bonus

    speaker_track_id = perception.audio.speaker_track_id
    if speaker_track_id and target_id and speaker_track_id == target_id:
        reasons["speaker_matches_target"] = config.speaker_match_bonus

    engagement = clamp(attention.social_engagement, 0.0, 1.0)
    if engagement > 0.0:
        reasons["social_engagement"] = engagement * config.social_engagement_weight

    if has_recent_interaction(attention, perception, config.recent_interaction_window_s):
        reasons["recent_interaction"] = config.recent_interaction_bonus

    if mentions_zero_name(text, config.zero_name_patterns):
        reasons["name_mentioned"] = config.name_bonus

    if mode == "speaking":
        reasons["zero_speaking_penalty"] = -config.zero_speaking_penalty

    if target_kind != "face" and not perception.faces:
        reasons["no_social_context_penalty"] = -config.no_social_context_penalty

    score = clamp(sum(reasons.values()), 0.0, 1.5)

    return AudioGateDecision(
        allow_dialogue=score >= config.threshold,
        score=score,
        threshold=config.threshold,
        reasons=reasons,
        text=text,
        request_id=request_id,
    )


def has_recent_interaction(
    attention: AttentionState,
    perception: PerceptionState,
    window_s: float,
) -> bool:
    now = time()
    candidates = [
        attention.last_target_change,
        perception.audio.last_utterance_at,
        perception.audio.last_speech_started_at,
        perception.audio.last_speech_stopped_at,
    ]
    return any(ts is not None and now - ts <= window_s for ts in candidates)


def mentions_zero_name(text: str, patterns: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def promote_payload_to_dialogue(
    payload: dict[str, Any],
    decision: AudioGateDecision,
) -> dict[str, Any]:
    promoted = dict(payload)
    promoted["request_id"] = (
        promoted.get("request_id")
        or promoted.get("utterance_id")
        or decision.request_id
    )
    promoted["audio_gate"] = {
        "score": decision.score,
        "threshold": decision.threshold,
        "reasons": decision.reasons,
    }
    return promoted


async def audio_policy_loop(
    bus: EventBus,
    attention_state: AttentionState,
    perception_state: PerceptionState,
    *,
    config: AudioPolicyConfig | None = None,
) -> None:
    cfg = config or AudioPolicyConfig()
    q = bus.subscribe(AUDIO_USER_UTTERANCE_FINAL)

    while True:
        event = await q.get()
        payload = event.payload or {}

        decision = score_audio_utterance(
            payload=payload,
            attention=attention_state,
            perception=perception_state,
            config=cfg,
        )

        if decision.allow_dialogue:
            await bus.publish(Event(
                type=DIALOGUE_USER_UTTERANCE_FINAL,
                source="audio_policy",
                priority=event.priority,
                payload=promote_payload_to_dialogue(payload, decision),
            ))

            if cfg.publish_decisions:
                await bus.publish(Event(
                    type=AUDIO_UTTERANCE_ACCEPTED,
                    source="audio_policy",
                    priority=0.4,
                    payload=decision.snapshot(),
                ))

        elif cfg.publish_decisions:
            await bus.publish(Event(
                type=AUDIO_UTTERANCE_REJECTED,
                source="audio_policy",
                priority=0.3,
                payload=decision.snapshot(),
            ))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
