import asyncio
from ..config import get
import base64
import json
from dataclasses import dataclass
from typing import Any
import httpx

from ..core.conversation_manager import ConversationManager
from ..core.event_bus import Event, EventBus
from ..core.event_types import (
    DIALOGUE_CANCEL_REQUESTED,
    DIALOGUE_USER_UTTERANCE_FINAL,
    DIALOGUE_ZERO_RESPONSE_CANCELLED,
    DIALOGUE_ZERO_RESPONSE_CHUNK,
    DIALOGUE_ZERO_RESPONSE_ERROR,
    DIALOGUE_ZERO_RESPONSE_FINAL,
    DIALOGUE_ZERO_RESPONSE_STARTED,
    DIALOGUE_ZERO_THINKING,
    DIALOGUE_ZERO_TOKEN,
)

try:
    from ..vision.vision_clients import VisionClient
except Exception:
    VisionClient = None  # type: ignore


SYSTEM_PROMPT = """You are Zero, an embodied local companion system.
You are situated in the room with the user.
Speak briefly, naturally, and from your embodied perspective.
Do not claim abilities you do not have.
Use available perception and memory when provided.
When an image is provided, treat it as your current visual perspective.
Do not narrate visual details unless they are relevant to the conversation.
"""


@dataclass(slots=True)
class TextChunk:
    index: int
    text: str
    final: bool = False


@dataclass(slots=True)
class AudioChunk:
    index: int
    audio: bytes
    final: bool = False


def extract_openai_sse_token(data: str) -> str:
    obj = json.loads(data)
    choices = obj.get("choices", [])
    if not choices:
        return ""
    delta = choices[0].get("delta", {})
    return delta.get("content", "") or ""


def should_flush_chunk(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if len(stripped) >= 160:
        return True
    if stripped.endswith((".", "!", "?", "…", "\n")) and len(stripped) >= 40:
        return True
    if stripped.endswith((",", ";", ":")) and len(stripped) >= 80:
        return True
    return False


def image_content_block(jpeg: bytes) -> dict[str, Any]:
    encoded = base64.b64encode(jpeg).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{encoded}",
        },
    }


async def maybe_get_latest_frame(*, vision_client: Any | None) -> Any | None:
    if vision_client is None:
        return None
    try:
        prompt_frame = getattr(vision_client, "latest_prompt_frame", None)
        if prompt_frame is not None:
            return await prompt_frame()
        return await vision_client.latest_frame()
    except Exception as exc:
        print(f"[dialogue] vision frame unavailable: {exc!r}")
        return None


def attach_frame_to_latest_user_message(
    messages: list[dict[str, Any]],
    *,
    user_text: str,
    frame: Any | None,
) -> None:
    if frame is None:
        return

    for message in reversed(messages):
        if message.get("role") == "user":
            message["content"] = [
                {"type": "text", "text": user_text},
                image_content_block(frame.jpeg),
            ]
            return


async def stream_llm(
    *,
    bus: EventBus,
    messages: list[dict[str, Any]],
    text_queue: asyncio.Queue[TextChunk],
    llm_url: str,
    model: str,
    request_id: str | None,
    conversation_id: str | None,
) -> str:
    buffer = ""
    full_text_parts: list[str] = []
    token_index = 0
    chunk_index = 0

    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream(
            "POST",
            llm_url,
            json={
                "model": model,
                "messages": messages,
                "stream": True,
            },
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue

                data = line.removeprefix("data: ").strip()
                if data == "[DONE]":
                    break

                token = extract_openai_sse_token(data)
                if not token:
                    continue

                full_text_parts.append(token)
                buffer += token

                await bus.publish(Event(
                    type=DIALOGUE_ZERO_TOKEN,
                    source="dialogue",
                    payload={
                        "request_id": request_id,
                        "conversation_id": conversation_id,
                        "text": token,
                        "index": token_index,
                    },
                ))
                token_index += 1

                if should_flush_chunk(buffer):
                    await text_queue.put(TextChunk(index=chunk_index, text=buffer))
                    await bus.publish(Event(
                        type=DIALOGUE_ZERO_RESPONSE_CHUNK,
                        source="dialogue",
                        payload={
                            "request_id": request_id,
                            "conversation_id": conversation_id,
                            "text": buffer,
                            "index": chunk_index,
                        },
                    ))
                    chunk_index += 1
                    buffer = ""

    if buffer.strip():
        await text_queue.put(TextChunk(index=chunk_index, text=buffer))
        await bus.publish(Event(
            type=DIALOGUE_ZERO_RESPONSE_CHUNK,
            source="dialogue",
            payload={
                "request_id": request_id,
                "conversation_id": conversation_id,
                "text": buffer,
                "index": chunk_index,
            },
        ))
        chunk_index += 1

    await text_queue.put(TextChunk(index=chunk_index, text="", final=True))
    return "".join(full_text_parts)


async def tts_worker(
    bus: EventBus,
    text_queue: asyncio.Queue[TextChunk],
    request_id: str | None,
    conversation_id: str | None,
) -> None:
    while True:
        chunk = await text_queue.get()
        if chunk.final:
            return

        await bus.publish(Event(
            type="tts.say",
            source="dialogue",
            payload={
                "request_id": request_id,
                "conversation_id": conversation_id,
                "text": chunk.text,
            },
        ))

async def speak_response(
    *,
    bus: EventBus,
    messages: list[dict[str, Any]],
    request_id: str | None,
    conversation_id: str | None,
    llm_url: str = get("services.llm.chat_url"),
    model: str = get("services.llm.model"),
) -> str:
    text_queue: asyncio.Queue[TextChunk] = asyncio.Queue(maxsize=8)

    llm_task = asyncio.create_task(stream_llm(
        bus=bus,
        messages=messages,
        text_queue=text_queue,
        llm_url=llm_url,
        model=model,
        request_id=request_id,
        conversation_id=conversation_id,
    ))
    tts_task = asyncio.create_task(tts_worker(bus, text_queue, request_id, conversation_id))

    try:
        full_text = await llm_task
        await tts_task
        return full_text
    except asyncio.CancelledError:
        for task in (llm_task, tts_task):
            task.cancel()
        raise


async def run_dialogue_turn(
    *,
    bus: EventBus,
    event: Event,
    conversations: ConversationManager,
    llm_url: str,
    model: str,
    system_prompt: str,
    max_recent_turns: int,
    vision_client: Any | None = None,
    attach_latest_frame: bool = True,
) -> None:
    text = event.payload.get("text", "").strip()
    request_id = event.payload.get("request_id")
    conversation_id = event.payload.get("conversation_id")
    if not text:
        return

    frame = None
    frame_ref = None

    if attach_latest_frame:
        frame = await maybe_get_latest_frame(vision_client=vision_client)
        if frame is not None:
            frame_ref = frame.ref()

    user_metadata: dict[str, Any] = {
        "request_id": request_id,
        "source": event.source,
    }
    if frame_ref is not None:
        user_metadata["frame"] = frame_ref

    session = conversations.add_user_turn(
        conversation_id=conversation_id,
        content=text,
        metadata=user_metadata,
    )
    conversation_id = session.conversation_id

    current_task = asyncio.current_task()
    if current_task is not None and request_id:
        conversations.set_active_task(
            conversation_id=conversation_id,
            request_id=request_id,
            task=current_task,
        )

    messages = conversations.build_messages(
        conversation_id=conversation_id,
        system_prompt=system_prompt,
        max_recent_turns=max_recent_turns,
    )

    attach_frame_to_latest_user_message(
        messages,
        user_text=text,
        frame=frame,
    )

    await bus.publish(Event(
        type=DIALOGUE_ZERO_RESPONSE_STARTED,
        source="dialogue",
        payload={
            "request_id": request_id,
            "conversation_id": conversation_id,
            "frame": frame_ref,
        },
    ))
    await bus.publish(Event(
        type=DIALOGUE_ZERO_THINKING,
        source="dialogue",
        payload={"request_id": request_id, "conversation_id": conversation_id},
    ))

    try:
        full_text = await speak_response(
            bus=bus,
            messages=messages,
            request_id=request_id,
            conversation_id=conversation_id,
            llm_url=llm_url,
            model=model,
        )

        if full_text.strip():
            conversations.add_assistant_turn(
                conversation_id=conversation_id,
                content=full_text.strip(),
                metadata={"request_id": request_id},
            )

        await bus.publish(Event(
            type=DIALOGUE_ZERO_RESPONSE_FINAL,
            source="dialogue",
            payload={
                "request_id": request_id,
                "conversation_id": conversation_id,
                "text": full_text,
                "finish_reason": "stop",
                "frame": frame_ref,
            },
        ))
    except asyncio.CancelledError:
        await bus.publish(Event(
            type=DIALOGUE_ZERO_RESPONSE_CANCELLED,
            source="dialogue",
            payload={"request_id": request_id, "conversation_id": conversation_id},
        ))
        raise
    except Exception as exc:
        await bus.publish(Event(
            type=DIALOGUE_ZERO_RESPONSE_ERROR,
            source="dialogue",
            priority=0.9,
            payload={
                "request_id": request_id,
                "conversation_id": conversation_id,
                "error": repr(exc),
            },
        ))
    finally:
        if request_id:
            conversations.clear_active_task(
                conversation_id=conversation_id,
                request_id=request_id,
            )


async def dialogue_loop(
    bus: EventBus,
    conversations: ConversationManager | None = None,
    llm_url: str = get("services.llm.chat_url"),
    model: str = get("services.llm.model"),
    system_prompt: str = SYSTEM_PROMPT,
    max_recent_turns: int = 8,
    vision_url: str | None = None,
    attach_latest_frame: bool = True,
) -> None:
    q = bus.subscribe("dialogue.*")
    active: dict[str, asyncio.Task] = {}
    conversations = conversations or ConversationManager(max_turns_per_session=16)

    vision_client = None
    if vision_url and VisionClient is not None:
        vision_client = VisionClient(vision_url)

    try:
        while True:
            event = await q.get()

            if event.type == DIALOGUE_USER_UTTERANCE_FINAL:
                request_id = event.payload.get("request_id") or event.id
                event.payload["request_id"] = request_id

                for task in list(active.values()):
                    if not task.done():
                        task.cancel()
                active.clear()

                task = asyncio.create_task(run_dialogue_turn(
                    bus=bus,
                    event=event,
                    conversations=conversations,
                    llm_url=llm_url,
                    model=model,
                    system_prompt=system_prompt,
                    max_recent_turns=max_recent_turns,
                    vision_client=vision_client,
                    attach_latest_frame=attach_latest_frame,
                ))
                active[request_id] = task

            elif event.type == DIALOGUE_CANCEL_REQUESTED:
                request_id = event.payload.get("request_id")
                conversation_id = event.payload.get("conversation_id")

                if conversation_id:
                    conversations.cancel_active(conversation_id, request_id=request_id)

                if request_id and request_id in active:
                    active[request_id].cancel()
                    active.pop(request_id, None)
                elif not request_id:
                    for task in list(active.values()):
                        task.cancel()
                    active.clear()

            for req_id, task in list(active.items()):
                if task.done():
                    active.pop(req_id, None)

    finally:
        if vision_client is not None:
            await vision_client.close()
