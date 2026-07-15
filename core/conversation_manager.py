"""
conversation_manager.py

Small session manager for Zero's conversation handling.

Responsibilities:
- Create/retrieve conversation sessions
- Store recent turn history
- Track active request/task IDs for cancellation
- Keep the dialogue worker from becoming a state swamp

This module intentionally does NOT:
- talk to the event bus
- call the LLM
- retrieve long-term memory
- know about WebSockets
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal


Role = Literal["system", "user", "assistant"]


def new_id(prefix: str = "conv") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class ConversationTurn:
    role: Role
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_message(self) -> dict[str, str]:
        """Return OpenAI/llama-server-style message shape."""
        return {
            "role": self.role,
            "content": self.content,
        }


@dataclass
class ConversationSession:
    conversation_id: str
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    turns: list[ConversationTurn] = field(default_factory=list)

    current_request_id: str | None = None
    current_task: asyncio.Task | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def touch(self) -> None:
        self.updated_at = time.time()

    def add_turn(
        self,
        role: Role,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationTurn:
        turn = ConversationTurn(
            role=role,
            content=content,
            metadata=metadata or {},
        )
        self.turns.append(turn)
        self.touch()
        return turn

    def recent_messages(self, max_turns: int = 8) -> list[dict[str, str]]:
        """Return recent turns in chat message format."""
        return [turn.as_message() for turn in self.turns[-max_turns:]]

    def clear_active_task(self) -> None:
        self.current_request_id = None
        self.current_task = None


class ConversationManager:
    def __init__(
        self,
        max_turns_per_session: int = 16,
        session_ttl_s: float | None = 60 * 60 * 6,
    ):
        self.sessions: dict[str, ConversationSession] = {}
        self.max_turns_per_session = max_turns_per_session
        self.session_ttl_s = session_ttl_s

    def get_or_create(
        self,
        conversation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationSession:
        if conversation_id and conversation_id in self.sessions:
            session = self.sessions[conversation_id]
            session.touch()
            if metadata:
                session.metadata.update(metadata)
            return session

        cid = conversation_id or new_id("conv")
        session = ConversationSession(
            conversation_id=cid,
            metadata=metadata or {},
        )
        self.sessions[cid] = session
        return session

    def get(self, conversation_id: str) -> ConversationSession | None:
        session = self.sessions.get(conversation_id)
        if session:
            session.touch()
        return session

    def add_user_turn(
        self,
        conversation_id: str | None,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationSession:
        session = self.get_or_create(conversation_id)
        session.add_turn("user", content, metadata=metadata)
        self._trim(session)
        return session

    def add_assistant_turn(
        self,
        conversation_id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationSession:
        session = self.get_or_create(conversation_id)
        session.add_turn("assistant", content, metadata=metadata)
        self._trim(session)
        return session

    def build_messages(
        self,
        conversation_id: str,
        system_prompt: str,
        user_text: str | None = None,
        memories: list[str] | None = None,
        perception: str | None = None,
        max_recent_turns: int = 8,
    ) -> list[dict[str, str]]:
        """
        Build a compact prompt for small local models.

        Typical use:
            session = conversations.add_user_turn(...)
            messages = conversations.build_messages(
                conversation_id=session.conversation_id,
                system_prompt=SYSTEM_PROMPT,
                memories=[...],
                perception="Room is dark. Face detected center.",
            )

        If user_text is provided, it is appended as the final user message without
        storing it. This is useful if you want to build before committing.
        If you've already called add_user_turn, omit user_text.
        """
        session = self.get_or_create(conversation_id)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt.strip()}
        ]

        if perception:
            messages.append({
                "role": "system",
                "content": f"Current perception:\n{perception.strip()}",
            })

        if memories:
            memory_text = "\n".join(f"- {m}" for m in memories if m.strip())
            if memory_text:
                messages.append({
                    "role": "system",
                    "content": f"Relevant memories:\n{memory_text}",
                })

        messages.extend(session.recent_messages(max_recent_turns))

        if user_text:
            messages.append({"role": "user", "content": user_text})

        return messages

    def set_active_task(
        self,
        conversation_id: str,
        request_id: str,
        task: asyncio.Task,
    ) -> None:
        session = self.get_or_create(conversation_id)
        session.current_request_id = request_id
        session.current_task = task
        session.touch()

    def clear_active_task(
        self,
        conversation_id: str,
        request_id: str | None = None,
    ) -> None:
        session = self.get(conversation_id)
        if not session:
            return

        if request_id is None or session.current_request_id == request_id:
            session.clear_active_task()
            session.touch()

    def cancel_active(
        self,
        conversation_id: str,
        request_id: str | None = None,
    ) -> bool:
        """
        Cancel the active response task for a conversation.

        If request_id is provided, only cancels if it matches the active request.
        Returns True if a task was cancelled.
        """
        session = self.get(conversation_id)
        if not session or not session.current_task:
            return False

        if request_id is not None and session.current_request_id != request_id:
            return False

        if not session.current_task.done():
            session.current_task.cancel()
            cancelled = True
        else:
            cancelled = False

        session.clear_active_task()
        session.touch()
        return cancelled

    def cancel_by_request_id(self, request_id: str) -> tuple[bool, str | None]:
        """Find and cancel an active task by request_id."""
        for conversation_id, session in self.sessions.items():
            if session.current_request_id == request_id:
                return self.cancel_active(conversation_id, request_id), conversation_id
        return False, None

    def snapshot(self, conversation_id: str) -> dict[str, Any] | None:
        session = self.get(conversation_id)
        if not session:
            return None

        return {
            "conversation_id": session.conversation_id,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "turn_count": len(session.turns),
            "current_request_id": session.current_request_id,
            "has_active_task": bool(
                session.current_task and not session.current_task.done()
            ),
            "metadata": session.metadata,
            "recent_turns": [
                {
                    "role": turn.role,
                    "content": turn.content,
                    "timestamp": turn.timestamp,
                    "metadata": turn.metadata,
                }
                for turn in session.turns[-self.max_turns_per_session:]
            ],
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        return [
            {
                "conversation_id": session.conversation_id,
                "created_at": session.created_at,
                "updated_at": session.updated_at,
                "turn_count": len(session.turns),
                "current_request_id": session.current_request_id,
                "has_active_task": bool(
                    session.current_task and not session.current_task.done()
                ),
            }
            for session in sorted(
                self.sessions.values(),
                key=lambda s: s.updated_at,
                reverse=True,
            )
        ]

    def prune_expired(self) -> int:
        """Drop stale inactive sessions. Returns number pruned."""
        if self.session_ttl_s is None:
            return 0

        now = time.time()
        to_delete = []

        for conversation_id, session in self.sessions.items():
            active = session.current_task and not session.current_task.done()
            expired = now - session.updated_at > self.session_ttl_s

            if expired and not active:
                to_delete.append(conversation_id)

        for conversation_id in to_delete:
            del self.sessions[conversation_id]

        return len(to_delete)

    def _trim(self, session: ConversationSession) -> None:
        """
        Keep bounded recent history.

        This intentionally trims by turn count, not tokens. Later you can replace
        this with token-aware trimming or summarization.
        """
        max_turns = self.max_turns_per_session
        if len(session.turns) > max_turns:
            session.turns = session.turns[-max_turns:]
            session.touch()
