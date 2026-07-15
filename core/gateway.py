import json
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import websockets

from ..perception.attention import AttentionState
from .event_bus import Event, EventBus
from .event_types import (
    DIALOGUE_CANCEL_REQUESTED,
    DIALOGUE_USER_UTTERANCE_FINAL,
    DIALOGUE_ZERO_RESPONSE_CANCELLED,
    DIALOGUE_ZERO_RESPONSE_CHUNK,
    DIALOGUE_ZERO_RESPONSE_ERROR,
    DIALOGUE_ZERO_RESPONSE_FINAL,
    DIALOGUE_ZERO_RESPONSE_STARTED,
    DIALOGUE_ZERO_TOKEN,
    OP_CONVERSATION_CANCEL,
    OP_CONVERSATION_CANCELLED,
    OP_CONVERSATION_CHUNK,
    OP_CONVERSATION_DELTA,
    OP_CONVERSATION_DONE,
    OP_CONVERSATION_ERROR,
    OP_CONVERSATION_STARTED,
    OP_CONVERSATION_TURN,
)

try:
    from .conversation_manager import ConversationManager
except ImportError:
    ConversationManager = Any  # type: ignore

try:
    from ..perception.perception_state import PerceptionState
except ImportError:
    PerceptionState = Any  # type: ignore


ALLOWED_EXTERNAL_EVENT_PREFIXES = {
    "external.",
    "dialogue.",
    "control.",
    "vision.",
    "tts.",
    "audio.",
    "memory.",
    "perception.",
}

STREAM_EVENT_MAP = {
    DIALOGUE_ZERO_RESPONSE_STARTED: OP_CONVERSATION_STARTED,
    DIALOGUE_ZERO_TOKEN: OP_CONVERSATION_DELTA,
    DIALOGUE_ZERO_RESPONSE_CHUNK: OP_CONVERSATION_CHUNK,
    DIALOGUE_ZERO_RESPONSE_FINAL: OP_CONVERSATION_DONE,
    DIALOGUE_ZERO_RESPONSE_ERROR: OP_CONVERSATION_ERROR,
    DIALOGUE_ZERO_RESPONSE_CANCELLED: OP_CONVERSATION_CANCELLED,
}


class ExternalEventDeduplicator:
    def __init__(self, maxsize: int = 8192):
        self.maxsize = max(1, int(maxsize))
        self._seen: OrderedDict[str, None] = OrderedDict()

    def contains(self, event_id: str | None) -> bool:
        if not event_id:
            return False
        key = str(event_id)
        if key not in self._seen:
            return False
        self._seen.move_to_end(key)
        return True

    def add(self, event_id: str | None) -> None:
        if not event_id:
            return
        key = str(event_id)
        self._seen[key] = None
        self._seen.move_to_end(key)
        while len(self._seen) > self.maxsize:
            self._seen.popitem(last=False)


@dataclass(eq=False)
class ClientSession:
    websocket: Any
    subscriptions: set[str] = field(default_factory=set)

    # Conversation stream ownership/routing.
    owned_request_ids: set[str] = field(default_factory=set)
    owned_conversation_ids: set[str] = field(default_factory=set)
    stream_granularity_by_request: dict[str, str] = field(default_factory=dict)

    # Default conversation for this websocket client.
    active_conversation_id: str | None = None


def event_allowed_from_external(event_type: str) -> bool:
    return any(event_type.startswith(prefix) for prefix in ALLOWED_EXTERNAL_EVENT_PREFIXES)


def new_conversation_id() -> str:
    return f"conv_{uuid.uuid4().hex[:12]}"


def short_request_id() -> str:
    return uuid.uuid4().hex[:8]


async def websocket_gateway(
    bus: EventBus,
    attention_state: AttentionState,
    host: str = "0.0.0.0",
    port: int = 9000,
    conversations: ConversationManager | None = None,
    perception_state: PerceptionState | None = None,
) -> None:
    """WebSocket gateway in front of Zero's event bus.

    Exposes:
    - subscribe / unsubscribe
    - emit allowed external events
    - conversation.turn
    - conversation.cancel
    - conversation.new / conversation.use
    - state.get

    Translates internal dialogue.zero_* events into client-friendly
    conversation.* stream messages.
    """
    clients: set[ClientSession] = set()
    external_event_ids = ExternalEventDeduplicator()

    async def send_json(ws, obj: dict[str, Any]) -> None:
        await ws.send(json.dumps(obj))

    def client_wants_stream(client: ClientSession, event: Event) -> bool:
        payload = event.payload or {}
        request_id = payload.get("request_id")
        conversation_id = payload.get("conversation_id")

        # Primary routing: send streams back to the client that created the turn.
        if request_id and request_id in client.owned_request_ids:
            granularity = client.stream_granularity_by_request.get(request_id, "chunk")
            if event.type == DIALOGUE_ZERO_TOKEN and granularity != "token":
                return False
            if event.type == DIALOGUE_ZERO_RESPONSE_CHUNK and granularity not in {"chunk", "token"}:
                return False
            return True

        # Secondary routing: if a client owns the conversation, it can receive
        # stream events for that session. This helps after reconnects or when
        # request ownership is not available.
        if conversation_id and conversation_id in client.owned_conversation_ids:
            if event.type == DIALOGUE_ZERO_TOKEN:
                return False
            return True

        # Debug route: explicit subscriptions to conversation.* or dialogue.*.
        external_op = STREAM_EVENT_MAP.get(event.type)
        if external_op and any(EventBus.matches(topic, external_op) for topic in client.subscriptions):
            return True
        if any(EventBus.matches(topic, event.type) for topic in client.subscriptions):
            return True
        return False

    def stream_message_for_event(event: Event) -> dict[str, Any]:
        op = STREAM_EVENT_MAP[event.type]
        payload = event.payload or {}
        msg: dict[str, Any] = {
            "op": op,
            "request_id": payload.get("request_id"),
            "conversation_id": payload.get("conversation_id"),
        }

        if event.type in {DIALOGUE_ZERO_TOKEN, DIALOGUE_ZERO_RESPONSE_CHUNK}:
            msg["text"] = payload.get("text", "")
            msg["index"] = payload.get("index")
        elif event.type == DIALOGUE_ZERO_RESPONSE_FINAL:
            msg["text"] = payload.get("text", "")
            msg["finish_reason"] = payload.get("finish_reason", "stop")
        elif event.type == DIALOGUE_ZERO_RESPONSE_ERROR:
            msg["error"] = payload.get("error", "Unknown dialogue error")

        return msg

    async def broadcaster() -> None:
        q = bus.subscribe("*")
        while True:
            event = await q.get()
            dead: list[ClientSession] = []

            is_stream_event = event.type in STREAM_EVENT_MAP
            generic_event_msg = {"op": "event", "event": event.to_dict()}

            for client in list(clients):
                try:
                    if is_stream_event and client_wants_stream(client, event):
                        msg = stream_message_for_event(event)
                        conversation_id = msg.get("conversation_id")
                        if conversation_id:
                            client.active_conversation_id = conversation_id
                            client.owned_conversation_ids.add(conversation_id)
                        await send_json(client.websocket, msg)

                    # Preserve raw event subscriptions for debugging.
                    elif any(EventBus.matches(topic, event.type) for topic in client.subscriptions):
                        await send_json(client.websocket, generic_event_msg)
                except Exception:
                    dead.append(client)

            for client in dead:
                clients.discard(client)

    async def handler(websocket) -> None:
        client = ClientSession(websocket=websocket)
        clients.add(client)
        client_ip = websocket.remote_address
        print(f"Hit from {client_ip}")
        try:
            async for raw in websocket:
                print(f"Hit from {client_ip}")
                msg: dict[str, Any] | None = None
                try:
                    msg = json.loads(raw)
                    op = msg.get("op")
                    request_id = msg.get("request_id")

                    if op == "ping":
                        await send_json(websocket, {
                            "op": "pong",
                            "request_id": request_id,
                            "active_conversation_id": client.active_conversation_id,
                        })

                    elif op == "subscribe":
                        topics = set(msg.get("topics", []))
                        client.subscriptions.update(topics)
                        await send_json(websocket, {
                            "op": "ack",
                            "request_id": request_id,
                            "ok": True,
                            "subscriptions": sorted(client.subscriptions),
                            "active_conversation_id": client.active_conversation_id,
                        })

                    elif op == "unsubscribe":
                        for topic in msg.get("topics", []):
                            client.subscriptions.discard(topic)
                        await send_json(websocket, {
                            "op": "ack",
                            "request_id": request_id,
                            "ok": True,
                            "subscriptions": sorted(client.subscriptions),
                            "active_conversation_id": client.active_conversation_id,
                        })

                    elif op == "emit":
                        event_data = msg["event"]
                        event_type = event_data["type"]
                        external_event_id = event_data.get("id")

                        if not event_allowed_from_external(event_type):
                            await send_json(websocket, {
                                "op": "error",
                                "request_id": request_id,
                                "error": f"External clients may not emit {event_type}",
                            })
                            continue

                        if (
                            external_event_id
                            and external_event_ids.contains(str(external_event_id))
                        ):
                            await send_json(websocket, {
                                "op": "ack",
                                "request_id": request_id,
                                "ok": True,
                                "active_conversation_id": client.active_conversation_id,
                            })
                            continue

                        event = Event(
                            type=event_type,
                            source=event_data.get("source", "external_ws"),
                            priority=event_data.get("priority", 0.5),
                            ttl_ms=event_data.get("ttl_ms"),
                            payload=event_data.get("payload", {}),
                        )
                        if external_event_id:
                            event.id = str(external_event_id)
                        await bus.publish(event)
                        external_event_ids.add(external_event_id)
                        await send_json(websocket, {
                            "op": "ack",
                            "request_id": request_id,
                            "ok": True,
                            "active_conversation_id": client.active_conversation_id,
                        })

                    elif op == OP_CONVERSATION_TURN:
                        request_id = request_id or short_request_id()

                        # Use provided conversation_id when present. Otherwise,
                        # continue this client's active conversation. Otherwise,
                        # create a new conversation ID.
                        conversation_id = (
                            msg.get("conversation_id")
                            or client.active_conversation_id
                            or new_conversation_id()
                        )

                        client.active_conversation_id = conversation_id
                        client.owned_conversation_ids.add(conversation_id)

                        granularity = msg.get("stream_granularity", "chunk")
                        client.owned_request_ids.add(request_id)
                        client.stream_granularity_by_request[request_id] = granularity

                        await bus.publish(Event(
                            type=DIALOGUE_USER_UTTERANCE_FINAL,
                            source="external_ws",
                            priority=0.8,
                            payload={
                                "text": msg["text"],
                                "mode": "text",
                                "request_id": request_id,
                                "conversation_id": conversation_id,
                                "stream": msg.get("stream", True),
                                "stream_granularity": granularity,
                            },
                        ))
                        await send_json(websocket, {
                            "op": "ack",
                            "request_id": request_id,
                            "conversation_id": conversation_id,
                            "ok": True,
                        })

                    elif op == OP_CONVERSATION_CANCEL:
                        target_request_id = msg.get("target_request_id")
                        target_conversation_id = (
                            msg.get("conversation_id")
                            or client.active_conversation_id
                        )

                        payload: dict[str, Any] = {}
                        if target_request_id:
                            payload["request_id"] = target_request_id
                        if target_conversation_id:
                            payload["conversation_id"] = target_conversation_id

                        await bus.publish(Event(
                            type=DIALOGUE_CANCEL_REQUESTED,
                            source="external_ws",
                            priority=0.9,
                            payload=payload,
                        ))
                        await send_json(websocket, {
                            "op": "ack",
                            "request_id": request_id,
                            "conversation_id": target_conversation_id,
                            "ok": True,
                        })

                    elif op == "conversation.new":
                        conversation_id = msg.get("conversation_id") or new_conversation_id()
                        client.active_conversation_id = conversation_id
                        client.owned_conversation_ids.add(conversation_id)

                        if conversations is not None:
                            conversations.get_or_create(conversation_id)

                        await send_json(websocket, {
                            "op": "conversation.created",
                            "request_id": request_id,
                            "conversation_id": conversation_id,
                            "ok": True,
                        })

                    elif op == "conversation.use":
                        conversation_id = msg.get("conversation_id")
                        if not conversation_id:
                            await send_json(websocket, {
                                "op": "error",
                                "request_id": request_id,
                                "error": "conversation.use requires conversation_id",
                            })
                            continue

                        client.active_conversation_id = conversation_id
                        client.owned_conversation_ids.add(conversation_id)

                        if conversations is not None:
                            conversations.get_or_create(conversation_id)

                        await send_json(websocket, {
                            "op": "ack",
                            "request_id": request_id,
                            "conversation_id": conversation_id,
                            "ok": True,
                        })

                    elif op == "state.get":
                        keys = set(msg.get("keys", ["attention"]))
                        state: dict[str, Any] = {}

                        if "attention" in keys:
                            state["attention"] = attention_state.snapshot()

                        if "perception" in keys:
                            state["perception"] = (
                                perception_state.snapshot()
                                if perception_state is not None
                                else None
                            )

                        if conversations is not None:
                            if "conversations" in keys:
                                state["conversations"] = conversations.list_sessions()

                            if "conversation" in keys:
                                cid = msg.get("conversation_id") or client.active_conversation_id
                                state["conversation"] = (
                                    conversations.snapshot(cid) if cid else None
                                )

                        await send_json(websocket, {
                            "op": "state.snapshot",
                            "request_id": request_id,
                            "conversation_id": client.active_conversation_id,
                            "state": state,
                        })

                    else:
                        await send_json(websocket, {
                            "op": "error",
                            "request_id": request_id,
                            "error": f"Unknown op: {op}",
                        })

                except Exception as exc:
                    await send_json(websocket, {
                        "op": "error",
                        "request_id": msg.get("request_id") if isinstance(msg, dict) else None,
                        "error": repr(exc),
                    })

        finally:
            clients.discard(client)

    async with websockets.serve(handler, host, port):
        await broadcaster()
