#!/usr/bin/env python3
"""
Selection quality metrics for Zero memory selector outputs.

This utility is read-only. It summarizes candidate and bucket JSONL files
written by memory_selector.py and can optionally write a JSON metrics snapshot.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
from ..config import path

BUCKETS = ("selected", "deferred", "discarded")
DECISIONS = ("store", "defer", "discard")
SCORE_BINS = (
    (0.0, 0.2),
    (0.2, 0.4),
    (0.4, 0.6),
    (0.6, 0.8),
    (0.8, 1.0),
    (1.0, math.inf),
)


def warn(message: str) -> None:
    print(f"[memory_selection_metrics] warning: {message}", file=sys.stderr)


def read_jsonl(path: str | Path, *, label: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    path = Path(path)
    if not path.exists():
        warn(f"{label} file not found: {path}")
        return records

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except Exception as exc:
                warn(f"{label}:{line_no}: bad json skipped: {exc!r}")
                continue
            if not isinstance(obj, dict):
                warn(f"{label}:{line_no}: non-object json skipped")
                continue
            records.append(obj)
    return records


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def entity_id(entity: dict[str, Any]) -> str:
    return str(entity.get("entity_id") or "").strip()


def entity_type(entity: dict[str, Any]) -> str:
    return str(entity.get("entity_type") or "unknown").strip() or "unknown"


def record_entities(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [x for x in as_list(record.get("entities")) if isinstance(x, dict)]


def has_values(record: dict[str, Any], field: str) -> bool:
    return bool(as_list(record.get(field)))


def has_summary(record: dict[str, Any]) -> bool:
    return bool(str(record.get("summary") or "").strip())


def has_source_episode(record: dict[str, Any]) -> bool:
    return bool(str(record.get("source_episode_id") or "").strip())


def has_claim_candidates(record: dict[str, Any]) -> bool:
    return bool(as_list(record.get("claim_candidates")))


def tags(record: dict[str, Any]) -> list[str]:
    return [str(x) for x in as_list(record.get("tags")) if str(x)]


def evidence_event_types(record: dict[str, Any]) -> list[str]:
    event_types = as_dict(as_dict(record.get("evidence")).get("event_types"))
    return [str(k) for k in event_types]


def is_speech_memory(record: dict[str, Any]) -> bool:
    tag_set = set(tags(record))
    if tag_set.intersection({"speech", "dialogue", "zero_response"}):
        return True
    return any(
        "utterance" in event_type
        or event_type.startswith("dialogue.")
        or event_type.startswith("tts.")
        for event_type in evidence_event_types(record)
    )


def is_face_memory(record: dict[str, Any]) -> bool:
    tag_set = set(tags(record))
    if tag_set.intersection({"face", "unknown_person", "known_person", "target:face"}):
        return True
    if any(entity_type(entity) == "person_track" for entity in record_entities(record)):
        return True
    return any("face_detected" in event_type for event_type in evidence_event_types(record))


def percentile(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(count * 100.0 / total, 2)


def numeric_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "average": None, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "average": round(statistics.fmean(values), 4),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def top_counter(counter: Counter[str], limit: int) -> list[dict[str, Any]]:
    return [{"value": value, "count": count} for value, count in counter.most_common(limit)]


def duplicate_ids(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(record.get("memory_id") or "") for record in records)
    counts.pop("", None)
    duplicates = {memory_id: count for memory_id, count in counts.items() if count > 1}
    return {
        "duplicate_id_count": len(duplicates),
        "duplicate_record_count": sum(count - 1 for count in duplicates.values()),
        "top": top_counter(Counter(duplicates), 25),
    }


def bucket_metrics(records: list[dict[str, Any]], *, top_n: int) -> dict[str, Any]:
    total = len(records)
    salience_values = [as_float(record.get("salience"), 0.0) for record in records]
    tag_counts: Counter[str] = Counter()
    entity_id_counts: Counter[str] = Counter()
    entity_type_counts: Counter[str] = Counter()
    person_ids: Counter[str] = Counter()
    person_track_ids: Counter[str] = Counter()
    unique_entity_ids: set[str] = set()

    for record in records:
        tag_counts.update(tags(record))
        for entity in record_entities(record):
            eid = entity_id(entity)
            etype = entity_type(entity)
            entity_type_counts[etype] += 1
            if eid:
                entity_id_counts[eid] += 1
                unique_entity_ids.add(eid)
                if etype == "person":
                    person_ids[eid] += 1
                elif etype == "person_track":
                    person_track_ids[eid] += 1

    artifact_count = sum(1 for record in records if has_values(record, "artifact_ids"))
    conversation_count = sum(1 for record in records if has_values(record, "conversation_ids"))
    claim_count = sum(1 for record in records if has_claim_candidates(record))
    event_count = sum(1 for record in records if has_values(record, "event_ids"))
    speech_count = sum(1 for record in records if is_speech_memory(record))
    face_count = sum(1 for record in records if is_face_memory(record))
    person_memory_count = sum(
        1 for record in records if any(entity_type(entity) == "person" for entity in record_entities(record))
    )
    person_track_memory_count = sum(
        1 for record in records if any(entity_type(entity) == "person_track" for entity in record_entities(record))
    )

    return {
        "count": total,
        "salience": numeric_summary(salience_values),
        "top_tags": top_counter(tag_counts, top_n),
        "top_entity_ids": top_counter(entity_id_counts, top_n),
        "top_entity_types": top_counter(entity_type_counts, top_n),
        "unique_entities": len(unique_entity_ids),
        "person_entities": {
            "mentions": sum(person_ids.values()),
            "unique": len(person_ids),
            "memory_count": person_memory_count,
            "memory_percent": percentile(person_memory_count, total),
        },
        "person_track_entities": {
            "mentions": sum(person_track_ids.values()),
            "unique": len(person_track_ids),
            "memory_count": person_track_memory_count,
            "memory_percent": percentile(person_track_memory_count, total),
            "top_ids": top_counter(person_track_ids, 25),
        },
        "artifact_coverage": {
            "count": artifact_count,
            "percent": percentile(artifact_count, total),
            "unique_artifacts": len({x for record in records for x in as_list(record.get("artifact_ids"))}),
        },
        "conversation_id_coverage": {
            "count": conversation_count,
            "percent": percentile(conversation_count, total),
            "unique_conversations": len({x for record in records for x in as_list(record.get("conversation_ids"))}),
        },
        "claim_candidate_coverage": {
            "count": claim_count,
            "percent": percentile(claim_count, total),
        },
        "provenance_coverage": {
            "with_event_ids": {"count": event_count, "percent": percentile(event_count, total)},
            "with_artifact_ids": {"count": artifact_count, "percent": percentile(artifact_count, total)},
            "with_conversation_ids": {"count": conversation_count, "percent": percentile(conversation_count, total)},
        },
        "missing_source_episode_id": sum(1 for record in records if not has_source_episode(record)),
        "missing_summary": sum(1 for record in records if not has_summary(record)),
        "duplicates": duplicate_ids(records),
        "speech_count": speech_count,
        "speech_percent": percentile(speech_count, total),
        "face_count": face_count,
        "face_percent": percentile(face_count, total),
    }


def decision_metrics(decisions: list[dict[str, Any]], *, top_n: int) -> dict[str, Any]:
    by_decision: dict[str, list[float]] = {decision: [] for decision in DECISIONS}
    reason_counts: Counter[str] = Counter()
    reason_sums: Counter[str] = Counter()
    score_bins: dict[str, Counter[str]] = {decision: Counter() for decision in DECISIONS}

    for decision in decisions:
        dtype = str(decision.get("decision") or "unknown")
        score = as_float(decision.get("score"), 0.0)
        by_decision.setdefault(dtype, []).append(score)
        score_bins.setdefault(dtype, Counter())[score_bin(score)] += 1
        reasons = as_dict(decision.get("reasons"))
        for reason, value in reasons.items():
            reason = str(reason)
            reason_counts[reason] += 1
            reason_sums[reason] += as_float(value, 0.0)

    return {
        "count": len(decisions),
        "counts": dict(Counter(str(d.get("decision") or "unknown") for d in decisions)),
        "top_reasons": [
            {
                "reason": reason,
                "count": count,
                "total_weight": round(reason_sums[reason], 4),
                "average_weight": round(reason_sums[reason] / count, 4) if count else 0.0,
            }
            for reason, count in reason_counts.most_common(top_n)
        ],
        "score_distribution": {
            decision: {
                "scores": numeric_summary(scores),
                "bins": dict(bins),
            }
            for decision, scores in sorted(by_decision.items())
            for bins in [score_bins.get(decision, Counter())]
        },
    }


def score_bin(score: float) -> str:
    for low, high in SCORE_BINS:
        if low <= score < high:
            if math.isinf(high):
                return "1.0+"
            return f"{low:.1f}-{high:.1f}"
    return "<0.0"


def face_recognition_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    person_ids: Counter[str] = Counter()
    person_track_ids: Counter[str] = Counter()
    for record in records:
        for entity in record_entities(record):
            eid = entity_id(entity)
            if not eid:
                continue
            etype = entity_type(entity)
            if etype == "person":
                person_ids[eid] += 1
            elif etype == "person_track":
                person_track_ids[eid] += 1

    person_unique = len(person_ids)
    track_unique = len(person_track_ids)
    return {
        "unique_person_entities": person_unique,
        "unique_person_track_entities": track_unique,
        "person_track_to_person_ratio": round(track_unique / person_unique, 4) if person_unique else None,
        "person_track_to_person_ratio_label": (
            f"{track_unique / person_unique:.4f}" if person_unique else "undefined (0 person entities)"
        ),
        "person_mentions": sum(person_ids.values()),
        "person_track_mentions": sum(person_track_ids.values()),
        "top_person_track_ids": top_counter(person_track_ids, 25),
    }


def build_metrics(args: argparse.Namespace) -> dict[str, Any]:
    candidates = read_jsonl(args.candidates, label="candidates")
    buckets = {
        "selected": read_jsonl(args.selected, label="selected"),
        "deferred": read_jsonl(args.deferred, label="deferred"),
        "discarded": read_jsonl(args.discarded, label="discarded"),
    }
    decisions = read_jsonl(args.decisions, label="decisions")

    bucket_summaries = {
        name: bucket_metrics(records, top_n=args.top_n)
        for name, records in buckets.items()
    }
    all_bucket_records = [record for records in buckets.values() for record in records]
    candidate_count = len(candidates)
    selected_count = len(buckets["selected"])
    bucket_total = len(all_bucket_records)

    metrics = {
        "inputs": {
            "candidates": str(args.candidates),
            "selected": str(args.selected),
            "deferred": str(args.deferred),
            "discarded": str(args.discarded),
            "decisions": str(args.decisions),
        },
        "total_candidates": candidate_count,
        "bucket_counts": {name: len(records) for name, records in buckets.items()},
        "bucket_total": bucket_total,
        "compression_ratio": round(selected_count / candidate_count, 6) if candidate_count else 0.0,
        "candidate_metrics": bucket_metrics(candidates, top_n=args.top_n),
        "buckets": bucket_summaries,
        "decisions": decision_metrics(decisions, top_n=args.top_n),
        "duplicates": {
            "candidates": duplicate_ids(candidates),
            "all_buckets": duplicate_ids(all_bucket_records),
        },
        "face_recognition_check": face_recognition_metrics(candidates),
        "diagnostics": diagnostics(candidate_count, bucket_summaries, face_recognition_metrics(candidates)),
    }
    return metrics


def diagnostics(
    candidate_count: int,
    bucket_summaries: dict[str, dict[str, Any]],
    face_metrics: dict[str, Any],
) -> dict[str, Any]:
    selected = bucket_summaries.get("selected", {})
    selected_count = int(selected.get("count") or 0)
    speech_percent = as_float(selected.get("speech_percent"), 0.0)
    face_percent = as_float(selected.get("face_percent"), 0.0)
    track_memory_percent = as_float(as_dict(selected.get("person_track_entities")).get("memory_percent"), 0.0)
    ratio = face_metrics.get("person_track_to_person_ratio")

    flags: list[str] = []
    if candidate_count == 0:
        flags.append("No candidates found.")
    if selected_count == 0 and candidate_count:
        flags.append("No memories selected from non-empty candidates.")
    if speech_percent >= 60.0:
        flags.append(f"Selected bucket is speech-heavy ({speech_percent:.2f}% speech/dialogue).")
    if face_percent >= 60.0:
        flags.append(f"Selected bucket is face-heavy ({face_percent:.2f}% face/person-track).")
    if track_memory_percent >= 50.0:
        flags.append(
            f"Selected bucket is dominated by person_track entities "
            f"({track_memory_percent:.2f}% of selected memories)."
        )
    if isinstance(ratio, (int, float)) and ratio >= 3.0:
        flags.append(
            f"Person tracking appears unstable: {ratio:.2f} unique person_track IDs per unique person ID."
        )
    elif face_metrics.get("unique_person_track_entities") and not face_metrics.get("unique_person_entities"):
        flags.append(
            "Person tracking appears unstable: person_track entities exist but no stable person entities were found."
        )
    if not flags:
        flags.append("No high-level dominance warning triggered by default thresholds.")

    return {
        "selected_speech_percent": speech_percent,
        "selected_face_percent": face_percent,
        "selected_person_track_memory_percent": track_memory_percent,
        "flags": flags,
    }


def format_count_percent(coverage: dict[str, Any]) -> str:
    return f"{coverage.get('count', 0)} ({as_float(coverage.get('percent'), 0.0):.2f}%)"


def format_top(items: list[dict[str, Any]], *, key: str = "value", limit: int = 10) -> str:
    if not items:
        return "none"
    return ", ".join(f"{item.get(key)}={item.get('count')}" for item in items[:limit])


def print_report(metrics: dict[str, Any], *, top_n: int) -> None:
    counts = metrics["bucket_counts"]
    print("Memory Selection Metrics")
    print("========================")
    print(f"Total candidates: {metrics['total_candidates']}")
    print(
        "Buckets: "
        f"selected={counts.get('selected', 0)}, "
        f"deferred={counts.get('deferred', 0)}, "
        f"discarded={counts.get('discarded', 0)}"
    )
    print(f"Compression ratio: {metrics['compression_ratio']:.4f} selected/candidate")
    print()

    print("Bucket Quality")
    print("--------------")
    for name in BUCKETS:
        bucket = metrics["buckets"][name]
        salience = bucket["salience"]
        print(f"{name}: count={bucket['count']}")
        print(
            "  salience: "
            f"avg={value_or_na(salience['average'])}, "
            f"median={value_or_na(salience['median'])}, "
            f"min={value_or_na(salience['min'])}, "
            f"max={value_or_na(salience['max'])}"
        )
        print(f"  top tags: {format_top(bucket['top_tags'], limit=top_n)}")
        print(f"  top entity ids: {format_top(bucket['top_entity_ids'], limit=top_n)}")
        print(f"  top entity types: {format_top(bucket['top_entity_types'], limit=top_n)}")
        print(f"  unique entities: {bucket['unique_entities']}")
        print(
            "  person/person_track: "
            f"person_unique={bucket['person_entities']['unique']}, "
            f"person_mentions={bucket['person_entities']['mentions']}, "
            f"person_track_unique={bucket['person_track_entities']['unique']}, "
            f"person_track_mentions={bucket['person_track_entities']['mentions']}"
        )
        print(f"  artifact coverage: {format_count_percent(bucket['artifact_coverage'])}")
        print(f"  conversation_id coverage: {format_count_percent(bucket['conversation_id_coverage'])}")
        print(f"  claim candidate coverage: {format_count_percent(bucket['claim_candidate_coverage'])}")
        print(
            "  provenance: "
            f"event_ids={format_count_percent(bucket['provenance_coverage']['with_event_ids'])}, "
            f"artifact_ids={format_count_percent(bucket['provenance_coverage']['with_artifact_ids'])}, "
            f"conversation_ids={format_count_percent(bucket['provenance_coverage']['with_conversation_ids'])}"
        )
        print(
            "  quality checks: "
            f"missing_source_episode_id={bucket['missing_source_episode_id']}, "
            f"missing_summary={bucket['missing_summary']}, "
            f"duplicate_memory_ids={bucket['duplicates']['duplicate_id_count']}"
        )
        print(
            "  dominance: "
            f"speech={bucket['speech_count']} ({bucket['speech_percent']:.2f}%), "
            f"face={bucket['face_count']} ({bucket['face_percent']:.2f}%), "
            f"person_track_memories={bucket['person_track_entities']['memory_count']} "
            f"({bucket['person_track_entities']['memory_percent']:.2f}%)"
        )
        print()

    print("Decision Quality")
    print("----------------")
    decisions = metrics["decisions"]
    print(f"Decisions: count={decisions['count']} counts={decisions['counts']}")
    print("Top reasons:")
    for reason in decisions["top_reasons"][:top_n]:
        print(
            f"  {reason['reason']}: count={reason['count']}, "
            f"avg_weight={reason['average_weight']}, total_weight={reason['total_weight']}"
        )
    print("Score distribution:")
    for decision, dist in decisions["score_distribution"].items():
        scores = dist["scores"]
        print(
            f"  {decision}: count={scores['count']}, "
            f"avg={value_or_na(scores['average'])}, median={value_or_na(scores['median'])}, "
            f"min={value_or_na(scores['min'])}, max={value_or_na(scores['max'])}, "
            f"bins={dist['bins']}"
        )
    print()

    print("Duplicate And Missing Data")
    print("--------------------------")
    candidate_metrics = metrics["candidate_metrics"]
    print(
        "Candidates: "
        f"duplicate_memory_ids={metrics['duplicates']['candidates']['duplicate_id_count']}, "
        f"duplicate_records={metrics['duplicates']['candidates']['duplicate_record_count']}, "
        f"missing_source_episode_id={candidate_metrics['missing_source_episode_id']}, "
        f"missing_summary={candidate_metrics['missing_summary']}"
    )
    print(
        "Bucket outputs: "
        f"duplicate_memory_ids={metrics['duplicates']['all_buckets']['duplicate_id_count']}, "
        f"duplicate_records={metrics['duplicates']['all_buckets']['duplicate_record_count']}"
    )
    print()

    print("Face Recognition Check")
    print("----------------------")
    face = metrics["face_recognition_check"]
    ratio = face["person_track_to_person_ratio"]
    print(f"Unique person entities: {face['unique_person_entities']}")
    print(f"Unique person_track entities: {face['unique_person_track_entities']}")
    print(f"person_track/person ratio: {face.get('person_track_to_person_ratio_label') or value_or_na(ratio)}")
    print(f"Person mentions: {face['person_mentions']}")
    print(f"Person_track mentions: {face['person_track_mentions']}")
    print("Top 25 person_track IDs:")
    if face["top_person_track_ids"]:
        for item in face["top_person_track_ids"]:
            print(f"  {item['value']}: {item['count']}")
    else:
        print("  none")
    print()

    print("Diagnostics")
    print("-----------")
    for flag in metrics["diagnostics"]["flags"]:
        print(f"- {flag}")


def value_or_na(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze memory_selector.py outputs and report memory selection quality."
    )
    parser.add_argument("--candidates", type=Path, default=path("paths.memory_candidates"))
    parser.add_argument("--selected", type=Path, default=path("paths.selected_memories"))
    parser.add_argument("--deferred", type=Path, default=path("paths.deferred_memories"))
    parser.add_argument("--discarded", type=Path, default=path("paths.discarded_memories"))
    parser.add_argument("--decisions", type=Path, default=path("paths.memory_decisions"))
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=10, help="Number of top tags/entities/reasons to show.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = build_metrics(args)
    print_report(metrics, top_n=args.top_n)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
        print()
        print(f"Wrote JSON metrics: {args.json_out}")


if __name__ == "__main__":
    main()
