#!/usr/bin/env python3
"""
memory_selector.py

Deterministic v1 memory selection for Zero.

Design rule:
    Selection is promotion, not deletion.

Inputs:
    memory_candidates.jsonl

Outputs:
    memory_selection_decisions.jsonl
    selected_memories.jsonl
    deferred_memories.jsonl
    discarded_memories.jsonl

V1 avoids:
    - embeddings
    - LLM judgment
    - database writes
    - destructive forgetting

Future hooks:
    - relevance to existing memories
    - novelty / surprise
    - user-specific value
    - prediction-error contribution
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
from ..config import get, path

Decision = Literal["store", "defer", "discard"]


@dataclass(slots=True)
class MemoryCandidateView:
    memory_id: str
    memory_type: str
    source_episode_id: str | None
    summary: str
    salience: float
    tags: list[str]
    entities: list[dict[str, Any]]
    claim_candidates: list[dict[str, Any]]
    event_ids: list[str]
    artifact_ids: list[str]
    conversation_ids: list[str]
    evidence: dict[str, Any]
    metadata: dict[str, Any]
    raw: dict[str, Any]

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "MemoryCandidateView":
        return cls(
            memory_id=str(obj.get("memory_id") or f"mem_unknown_{uuid.uuid4().hex[:8]}"),
            memory_type=str(obj.get("memory_type") or "unknown"),
            source_episode_id=(
                str(obj.get("source_episode_id"))
                if obj.get("source_episode_id") is not None
                else None
            ),
            summary=str(obj.get("summary") or ""),
            salience=coerce_float(obj.get("salience"), 0.0),
            tags=[str(x) for x in obj.get("tags") or []],
            entities=[dict(x) for x in obj.get("entities") or [] if isinstance(x, dict)],
            claim_candidates=[dict(x) for x in obj.get("claim_candidates") or [] if isinstance(x, dict)],
            event_ids=[str(x) for x in obj.get("event_ids") or []],
            artifact_ids=[str(x) for x in obj.get("artifact_ids") or []],
            conversation_ids=[str(x) for x in obj.get("conversation_ids") or []],
            evidence=dict(obj.get("evidence") or {}),
            metadata=dict(obj.get("metadata") or {}),
            raw=obj,
        )


@dataclass(slots=True)
class SelectionConfig:
    store_threshold: float = 0.58
    defer_threshold: float = 0.32

    salience_weight: float = 0.35
    speech_bonus: float = 0.20
    person_bonus: float = 0.15
    artifact_bonus: float = 0.10
    conversation_bonus: float = 0.10
    structured_memory_bonus: float = 0.10

    explicit_teaching_bonus: float = 0.45
    correction_bonus: float = 0.35
    error_penalty: float = 0.30
    debug_penalty: float = 0.25
    empty_summary_penalty: float = 0.40

    existing_memory_relevance_weight: float = 0.0

    explicit_teaching_patterns: tuple[str, ...] = (
        r"\bremember this\b",
        r"\bremember that\b",
        r"\bremember\b",
        r"\bthat's called\b",
        r"\bthat is called\b",
        r"\bthis is called\b",
        r"\bmy name is\b",
        r"\bthis means\b",
    )
    correction_patterns: tuple[str, ...] = (
        r"\bno,?\s+that's\b",
        r"\bactually\b",
        r"\bcorrection\b",
        r"\bnot .* but\b",
        r"\bi meant\b",
    )


@dataclass(slots=True)
class SelectionDecision:
    decision_id: str
    candidate_id: str
    source_episode_id: str | None
    decided_at: str
    decision: Decision
    score: float
    threshold: dict[str, float]
    reasons: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemorySelector:
    def __init__(self, config: SelectionConfig | None = None):
        self.cfg = config or SelectionConfig()

    def decide(self, candidate: MemoryCandidateView) -> SelectionDecision:
        reasons = self.score_reasons(candidate)
        score = clamp(sum(reasons.values()), 0.0, 1.5)

        if should_force_store(candidate):
            decision: Decision = "store"
            reasons["force_store"] = max(reasons.get("force_store", 0.0), 1.0)
            score = max(score, self.cfg.store_threshold)
        elif should_force_discard(candidate):
            decision = "discard"
            reasons["force_discard"] = -1.0
            score = min(score, self.cfg.defer_threshold - 0.01)
        elif score >= self.cfg.store_threshold:
            decision = "store"
        elif score >= self.cfg.defer_threshold:
            decision = "defer"
        else:
            decision = "discard"

        return SelectionDecision(
            decision_id=f"sel_{uuid.uuid4().hex[:12]}",
            candidate_id=candidate.memory_id,
            source_episode_id=candidate.source_episode_id,
            decided_at=utc_now_iso(),
            decision=decision,
            score=round(score, 4),
            threshold={"store": self.cfg.store_threshold, "defer": self.cfg.defer_threshold},
            reasons={k: round(v, 4) for k, v in sorted(reasons.items())},
            tags=candidate.tags,
            summary=candidate.summary,
            metadata={
                "selector": "deterministic_v1",
                "memory_type": candidate.memory_type,
                "entity_count": len(candidate.entities),
                "claim_candidate_count": len(candidate.claim_candidates),
                "artifact_count": len(candidate.artifact_ids),
                "conversation_count": len(candidate.conversation_ids),
            },
        )

    def score_reasons(self, candidate: MemoryCandidateView) -> dict[str, float]:
        cfg = self.cfg
        reasons: dict[str, float] = {}

        reasons["episode_salience"] = clamp(candidate.salience, 0.0, 1.0) * cfg.salience_weight

        if has_speech(candidate):
            reasons["has_speech_or_dialogue"] = cfg.speech_bonus
        if has_person(candidate):
            reasons["has_person_entity"] = cfg.person_bonus
        if candidate.artifact_ids:
            reasons["has_artifacts"] = cfg.artifact_bonus
        if candidate.conversation_ids:
            reasons["has_conversation_id"] = cfg.conversation_bonus
        if candidate.entities or candidate.claim_candidates:
            reasons["has_structured_memory"] = cfg.structured_memory_bonus

        text = searchable_text(candidate)

        if matches_any(text, cfg.explicit_teaching_patterns):
            reasons["explicit_teaching_language"] = cfg.explicit_teaching_bonus
        if matches_any(text, cfg.correction_patterns):
            reasons["correction_language"] = cfg.correction_bonus
        if has_error_signal(candidate):
            reasons["error_penalty"] = -cfg.error_penalty
        if has_debug_signal(candidate):
            reasons["debug_penalty"] = -cfg.debug_penalty
        if not candidate.summary.strip():
            reasons["empty_summary_penalty"] = -cfg.empty_summary_penalty

        if cfg.existing_memory_relevance_weight:
            relevance = coerce_float(candidate.metadata.get("existing_memory_relevance"), 0.0)
            reasons["existing_memory_relevance"] = (
                clamp(relevance, 0.0, 1.0) * cfg.existing_memory_relevance_weight
            )

        return reasons


def should_force_store(candidate: MemoryCandidateView) -> bool:
    text = searchable_text(candidate)
    if any(marker in candidate.tags for marker in ("explicit_teaching", "teaching", "user_correction", "correction")):
        return True
    return matches_any(
        text,
        (
            r"\bremember this\b",
            r"\bremember that\b",
            r"\bmy name is\b",
            r"\bthat's called\b",
            r"\bthat is called\b",
            r"\bthis is called\b",
        ),
    )


def should_force_discard(candidate: MemoryCandidateView) -> bool:
    if not candidate.summary.strip() and not candidate.entities and not candidate.artifact_ids:
        return True
    if "error" in set(candidate.tags) and not candidate.conversation_ids and not candidate.entities:
        return True
    return False


def has_speech(candidate: MemoryCandidateView) -> bool:
    tags = set(candidate.tags)
    if tags.intersection({"speech", "dialogue", "zero_response"}):
        return True
    event_types = candidate.evidence.get("event_types")
    if isinstance(event_types, dict):
        return any(
            "utterance" in str(k) or str(k).startswith("dialogue.") or str(k).startswith("tts.")
            for k in event_types
        )
    return False


def has_person(candidate: MemoryCandidateView) -> bool:
    for entity in candidate.entities:
        if entity.get("entity_type") in {"person", "person_track", "self"}:
            return True
    return bool(set(candidate.tags).intersection({"known_person", "unknown_person", "face"}))


def has_error_signal(candidate: MemoryCandidateView) -> bool:
    if "error" in set(candidate.tags):
        return True
    event_types = candidate.evidence.get("event_types")
    if isinstance(event_types, dict):
        return any("error" in str(k).lower() for k in event_types)
    return "error" in candidate.summary.lower()


def has_debug_signal(candidate: MemoryCandidateView) -> bool:
    if "debug" in set(candidate.tags):
        return True
    return bool(re.search(r"\b(debug|traceback|stack trace|exception)\b", searchable_text(candidate), re.I))


def searchable_text(candidate: MemoryCandidateView) -> str:
    parts = [
        candidate.summary,
        " ".join(candidate.tags),
        json.dumps(candidate.evidence, ensure_ascii=False),
        json.dumps(candidate.metadata, ensure_ascii=False),
    ]
    for entity in candidate.entities:
        if entity.get("display_name"):
            parts.append(str(entity["display_name"]))
        if entity.get("entity_id"):
            parts.append(str(entity["entity_id"]))
    for claim in candidate.claim_candidates:
        parts.append(json.dumps(claim, ensure_ascii=False))
    return "\n".join(parts)


def matches_any(text: str, patterns: Iterable[str]) -> bool:
    return any(re.search(pattern, text, re.I) for pattern in patterns)


def read_candidates(path: str | Path) -> list[MemoryCandidateView]:
    path = Path(path)
    candidates: list[MemoryCandidateView] = []
    if not path.exists():
        print(f"[memory_selector] candidates file not found: {path}")
        return candidates

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except Exception as exc:
                print(f"[memory_selector] bad json line {line_no}: {exc!r}")
                continue
            try:
                candidates.append(MemoryCandidateView.from_dict(raw))
            except Exception as exc:
                print(f"[memory_selector] invalid candidate line {line_no}: {exc!r}")
    return candidates


def select_candidates(candidates: Iterable[MemoryCandidateView], *, config: SelectionConfig | None = None):
    selector = MemorySelector(config)
    decisions: list[SelectionDecision] = []
    stored: list[MemoryCandidateView] = []
    deferred: list[MemoryCandidateView] = []
    discarded: list[MemoryCandidateView] = []

    for candidate in candidates:
        decision = selector.decide(candidate)
        decisions.append(decision)
        if decision.decision == "store":
            stored.append(candidate)
        elif decision.decision == "defer":
            deferred.append(candidate)
        else:
            discarded.append(candidate)
    return decisions, stored, deferred, discarded


def write_jsonl_dicts(items: Iterable[dict[str, Any]], path: str | Path, *, append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    count = 0
    with path.open(mode, encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
            f.write("\n")
            count += 1
    return count


def write_candidates(candidates: Iterable[MemoryCandidateView], path: str | Path, *, append: bool = False) -> int:
    return write_jsonl_dicts((candidate.raw for candidate in candidates), path, append=append)


def run_once(
    *,
    candidates_path: str | Path,
    decisions_path: str | Path,
    selected_path: str | Path,
    deferred_path: str | Path,
    discarded_path: str | Path,
    config: SelectionConfig | None = None,
    append: bool = False,
) -> dict[str, int]:
    candidates = read_candidates(candidates_path)
    decisions, stored, deferred, discarded = select_candidates(candidates, config=config)
    return {
        "decisions": write_jsonl_dicts((d.to_dict() for d in decisions), decisions_path, append=append),
        "selected": write_candidates(stored, selected_path, append=append),
        "deferred": write_candidates(deferred, deferred_path, append=append),
        "discarded": write_candidates(discarded, discarded_path, append=append),
    }


async def run_daemon(
    *,
    candidates_path: str | Path,
    decisions_path: str | Path,
    selected_path: str | Path,
    deferred_path: str | Path,
    discarded_path: str | Path,
    config: SelectionConfig | None = None,
    poll_s: float = 15.0,
) -> None:
    while True:
        try:
            results = run_once(
                candidates_path=candidates_path,
                decisions_path=decisions_path,
                selected_path=selected_path,
                deferred_path=deferred_path,
                discarded_path=discarded_path,
                config=config,
                append=False,
            )
            print(
                "[memory_selector] "
                f"decisions={results['decisions']} "
                f"selected={results['selected']} "
                f"deferred={results['deferred']} "
                f"discarded={results['discarded']}"
            )
        except Exception as exc:
            print(f"[memory_selector] daemon error: {exc!r}")
        time.sleep(poll_s)


def config_from_args(args: argparse.Namespace) -> SelectionConfig:
    return SelectionConfig(
        store_threshold=args.store_threshold,
        defer_threshold=args.defer_threshold,
        salience_weight=args.salience_weight,
        speech_bonus=args.speech_bonus,
        person_bonus=args.person_bonus,
        artifact_bonus=args.artifact_bonus,
        conversation_bonus=args.conversation_bonus,
        structured_memory_bonus=args.structured_memory_bonus,
        explicit_teaching_bonus=args.explicit_teaching_bonus,
        correction_bonus=args.correction_bonus,
        error_penalty=args.error_penalty,
        debug_penalty=args.debug_penalty,
        empty_summary_penalty=args.empty_summary_penalty,
        existing_memory_relevance_weight=args.existing_memory_relevance_weight,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default=path("paths.memory_candidates"))
    parser.add_argument("--decisions", default=path("paths.memory_decisions"))
    parser.add_argument("--selected", default=path("paths.selected_memories"))
    parser.add_argument("--deferred", default=path("paths.deferred_memories"))
    parser.add_argument("--discarded", default=path("paths.discarded_memories"))
    parser.add_argument("--daemon", action="store_true", default=False)
    parser.add_argument("--poll-s", type=float, default=get("memory.selector.poll_s"))
    parser.add_argument("--append", action="store_true", default=False)
    parser.add_argument("--store-threshold", type=float, default=get("memory.selector.store_threshold"))
    parser.add_argument("--defer-threshold", type=float, default=get("memory.selector.defer_threshold"))
    parser.add_argument("--salience-weight", type=float, default=get("memory.selector.salience_weight"))
    parser.add_argument("--speech-bonus", type=float, default=get("memory.selector.speech_bonus"))
    parser.add_argument("--person-bonus", type=float, default=get("memory.selector.person_bonus"))
    parser.add_argument("--artifact-bonus", type=float, default=get("memory.selector.artifact_bonus"))
    parser.add_argument("--conversation-bonus", type=float, default=get("memory.selector.conversation_bonus"))
    parser.add_argument("--structured-memory-bonus", type=float, default=get("memory.selector.structured_memory_bonus"))
    parser.add_argument("--explicit-teaching-bonus", type=float, default=get("memory.selector.explicit_teaching_bonus"))
    parser.add_argument("--correction-bonus", type=float, default=get("memory.selector.correction_bonus"))
    parser.add_argument("--error-penalty", type=float, default=get("memory.selector.error_penalty"))
    parser.add_argument("--debug-penalty", type=float, default=get("memory.selector.debug_penalty"))
    parser.add_argument("--empty-summary-penalty", type=float, default=get("memory.selector.empty_summary_penalty"))
    parser.add_argument("--existing-memory-relevance-weight", type=float, default=0.0)
    return parser.parse_args()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def coerce_float(value: Any, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except Exception:
        return default


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    if args.daemon:
        import asyncio
        asyncio.run(run_daemon(
            candidates_path=args.candidates,
            decisions_path=args.decisions,
            selected_path=args.selected,
            deferred_path=args.deferred,
            discarded_path=args.discarded,
            config=config,
            poll_s=args.poll_s,
        ))
    else:
        results = run_once(
            candidates_path=args.candidates,
            decisions_path=args.decisions,
            selected_path=args.selected,
            deferred_path=args.deferred,
            discarded_path=args.discarded,
            config=config,
            append=args.append,
        )
        print(
            "[memory_selector] "
            f"decisions={results['decisions']} "
            f"selected={results['selected']} "
            f"deferred={results['deferred']} "
            f"discarded={results['discarded']}"
        )


if __name__ == "__main__":
    main()
