import asyncio
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from time import time
from typing import Any
from .event_logger import EventLogger
from ..config import path

@dataclass(slots=True)
class Event:
    type: str
    source: str
    payload: dict[str, Any] = field(default_factory=dict)
    priority: float = 0.5
    timestamp: float = field(default_factory=time)
    ttl_ms: int | None = None
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "source": self.source,
            "timestamp": self.timestamp,
            "priority": self.priority,
            "ttl_ms": self.ttl_ms,
            "payload": self.payload,
        }


class EventBus:
    """Tiny async pub/sub bus.

    Patterns supported:
    - "*" receives all events
    - "vision.*" receives all events with that prefix
    - "vision.face_detected" receives exact matches
    """

    def __init__(self, queue_size: int = 100, logger: EventLogger | None = None):
        self._subscribers: dict[str, list[asyncio.Queue[Event]]] = defaultdict(list)
        self._queue_size = queue_size
        self.logger = (
            logger
            if logger is not None
            else EventLogger(path("paths.events"))
        )

    def subscribe(self, *patterns: str) -> asyncio.Queue[Event]:
        if not patterns:
            patterns = ("*",)

        q: asyncio.Queue[Event] = asyncio.Queue(maxsize=self._queue_size)

        for pattern in patterns:
            self._subscribers[pattern].append(q)

        return q

    async def publish(self, event: Event) -> None:
        await self.logger.log_event(event.type,event.payload)
        print("[event_logger] queued", event.type)
        for pattern, queues in list(self._subscribers.items()):
            if self.matches(pattern, event.type):
                for q in list(queues):
                    try:
                        q.put_nowait(event)
                    except asyncio.QueueFull:
                        try:
                            _ = q.get_nowait()
                            q.put_nowait(event)
                        except asyncio.QueueEmpty:
                            pass

    @staticmethod
    def matches(pattern: str, event_type: str) -> bool:
        if pattern == "*":
            return True
        if pattern.endswith(".*"):
            return event_type.startswith(pattern[:-2])
        return pattern == event_type
