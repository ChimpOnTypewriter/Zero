# event_logger.py

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class LoggedEvent:
    sequence: int
    logged_at: str
    event_id: str
    event_type: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "logged_at": self.logged_at,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "payload": self.payload,
        }


class EventLogger:
    """
    Append-only JSONL event ledger.

    V1 goals:
        - Never block the event bus.
        - Never interpret events.
        - Never delete events.
        - Never crash because of a weird payload.

    Future systems can build memories from this.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        flush_every: int = 1,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.flush_every = flush_every
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.sequence = 0
    async def log_event(
        self,
        event_type: str,
        payload: dict[str, Any],
    ) -> None:
        self.sequence += 1
        record = LoggedEvent(
            sequence = self.sequence,
            logged_at=utc_now(),
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            payload=self._sanitize_payload(payload),
        )

        await self.queue.put(record.to_dict())

    async def run(self) -> None:
        pending_flushes = 0
        print("[event_logger] starting", self.path.resolve())
        with self.path.open("a+", encoding="utf-8") as f:
            while True:
                record = await self.queue.get()

                try:
                    f.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    )
                    f.write("\n")

                    pending_flushes += 1

                    if pending_flushes >= self.flush_every:
                        f.flush()
                        pending_flushes = 0

                except Exception as exc:
                    print(
                        f"[event_logger] failed to write event: {exc!r}"
                    )

    def _sanitize_payload(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Prevent giant blobs from polluting the ledger.

        Audio, images, embeddings, etc. should eventually
        live in dedicated stores and be referenced by ID.
        """

        sanitized: dict[str, Any] = {}

        for key, value in payload.items():

            lowered = key.lower()

            if any(
                token in lowered
                for token in (
                    "audio_b64",
                    "image_b64",
                    "jpeg",
                    "png",
                    "frame_bytes",
                    "embedding",
                    "gaze_raw",
                    "landmarks",
                )
            ):
                sanitized[key] = "<omitted>"
                continue

            try:
                json.dumps(value)
                sanitized[key] = value
            except Exception:
                sanitized[key] = repr(value)

        return sanitized
