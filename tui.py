#!/usr/bin/env python3
"""
zero_gateway_tui.py

A small Textual TUI client for Zero's WebSocket gateway.

Install:
    pip install textual websockets

Run:
    python zero_gateway_tui.py --url ws://localhost:9000

Commands:
    /connect
    /disconnect
    /sub dialogue.* vision.* conversation.*
    /unsub vision.*

    /new                         # create/switch to a new conversation
    /use <conversation_id>        # switch active conversation
    /conversation                 # show active conversation id

    /say hello Zero
    /say-token hello Zero         # stream raw tokens instead of chunks
    /cancel [request_id]          # cancel request, or last request if omitted
    /cancel-conversation          # cancel active conversation

    /emit {"type":"control.wake","payload":{}}
    /state attention
    /state conversation
    /state conversations
    /ping
    /clear

Bare input defaults to /say.
"""

from __future__ import annotations

import argparse
from .config import get
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import websockets
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import Footer, Header, Input, RichLog, Static


def now_stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def rid() -> str:
    return str(uuid.uuid4())[:8]


@dataclass
class GatewayClient:
    url: str
    ws: Any | None = None
    recv_task: asyncio.Task | None = None
    connected: bool = False
    subscriptions: set[str] = field(default_factory=set)
    last_request_id: str | None = None
    active_conversation_id: str | None = None

    async def connect(self, on_message):
        if self.connected:
            return

        self.ws = await websockets.connect(self.url)
        self.connected = True

        async def recv_loop():
            try:
                async for raw in self.ws:
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        msg = {"op": "raw", "raw": raw}
                    await on_message(msg)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                await on_message({"op": "system.client_error", "error": repr(e)})
            finally:
                self.connected = False

        self.recv_task = asyncio.create_task(recv_loop())

    async def disconnect(self):
        if self.recv_task:
            self.recv_task.cancel()
            self.recv_task = None

        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass

        self.ws = None
        self.connected = False

    async def send(self, payload: dict[str, Any]):
        if not self.connected or not self.ws:
            raise RuntimeError("Not connected")
        await self.ws.send(json.dumps(payload))


class ZeroGatewayTUI(App):
    CSS = """
    Screen { layout: vertical; }

    #status {
        height: 4;
        padding: 0 1;
        border: solid $accent;
    }

    #main { height: 1fr; }

    #events {
        width: 2fr;
        border: solid $primary;
        padding: 0 1;
    }

    #help {
        width: 1fr;
        border: solid $secondary;
        padding: 0 1;
    }

    #command {
        height: 3;
        border: solid $accent;
    }
    """

    BINDINGS = [("q", "quit", "Quit"), ("ctrl+c", "quit", "Quit")]

    def __init__(self, url: str):
        super().__init__()
        self.client = GatewayClient(url=url)
        self.url = url
        self.response_buffers: dict[str, list[str]] = {}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("", id="status")
        with Horizontal(id="main"):
            yield RichLog(id="events", wrap=True, markup=True)
            yield Static(self.help_text(), id="help")
        yield Input(
            placeholder="/connect, /say hello Zero, /state conversation, /new",
            id="command",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.events = self.query_one("#events", RichLog)
        self.status = self.query_one("#status", Static)
        self.command = self.query_one("#command", Input)
        self.update_status()
        self.log_msg("Zero Gateway TUI ready. Type [bold]/connect[/bold] to begin.")

    def help_text(self) -> str:
        return """[b]Commands[/b]

/connect
/disconnect

/sub dialogue.* vision.*
/unsub vision.*

/new
/use <conversation_id>
/conversation

/say hello Zero
/say-token raw token stream
/cancel [request_id]
/cancel-conversation

/emit {"type":"control.wake","payload":{}}

/state attention
/state conversation
/state conversations
/ping
/clear

Bare text sends a conversation turn.

[b]Doctrine[/b]
Gateway translates.
Dialogue emits.
TUI displays.
Bus stays dumb."""

    def update_status(self) -> None:
        state = "connected" if self.client.connected else "disconnected"
        subs = ", ".join(sorted(self.client.subscriptions)) or "none"
        last = self.client.last_request_id or "none"
        conv = self.client.active_conversation_id or "none"
        self.status.update(
            f"[b]Gateway:[/b] {self.url}\n"
            f"[b]Status:[/b] {state}    [b]Subscriptions:[/b] {subs}\n"
            f"[b]Conversation:[/b] {conv}    [b]Last request:[/b] {last}"
        )

    def log_msg(self, message: str) -> None:
        self.events.write(f"[dim]{now_stamp()}[/dim] {message}")

    def absorb_conversation_id(self, msg: dict[str, Any]) -> None:
        conversation_id = msg.get("conversation_id")
        if conversation_id:
            self.client.active_conversation_id = conversation_id

    async def on_gateway_message(self, msg: dict[str, Any]):
        op = msg.get("op", "unknown")
        self.absorb_conversation_id(msg)

        if op == "event":
            event = msg.get("event", {})
            event_type = event.get("type", "unknown")
            source = event.get("source", "?")
            payload = event.get("payload", {})
            self.log_msg(
                f"[cyan]event[/cyan] [b]{event_type}[/b] [dim]from {source}[/dim]\n"
                f"{json.dumps(payload, indent=2)}"
            )

        elif op == "conversation.created":
            conversation_id = msg.get("conversation_id")
            self.log_msg(f"[green]conversation created[/green] [dim]{conversation_id}[/dim]")

        elif op == "conversation.started":
            request_id = msg.get("request_id") or "unknown"
            conversation_id = msg.get("conversation_id") or self.client.active_conversation_id or "unknown"
            self.response_buffers[request_id] = []
            self.log_msg(
                f"[green]Zero started[/green] "
                f"[dim]req={request_id} conv={conversation_id}[/dim]"
            )

        elif op in {"conversation.delta", "conversation.chunk"}:
            request_id = msg.get("request_id") or "unknown"
            text = msg.get("text", "")
            self.response_buffers.setdefault(request_id, []).append(text)
            label = "delta" if op.endswith("delta") else "chunk"
            self.log_msg(f"[magenta]{label}[/magenta] [dim]{request_id}[/dim] {text!r}")

        elif op == "conversation.done":
            request_id = msg.get("request_id") or "unknown"
            conversation_id = msg.get("conversation_id") or self.client.active_conversation_id or "unknown"
            text = msg.get("text") or "".join(self.response_buffers.get(request_id, []))
            self.log_msg(
                f"[bold green]Zero done[/bold green] "
                f"[dim]req={request_id} conv={conversation_id}[/dim]\n{text}"
            )

        elif op == "conversation.error":
            self.log_msg(f"[red]conversation error[/red] {json.dumps(msg, indent=2)}")

        elif op == "conversation.cancelled":
            self.log_msg(
                f"[yellow]conversation cancelled[/yellow] "
                f"[dim]req={msg.get('request_id')} conv={msg.get('conversation_id')}[/dim]"
            )

        elif op == "ack":
            self.log_msg(f"[green]ack[/green] {json.dumps(msg, indent=2)}")

        elif op == "pong":
            self.log_msg(f"[green]pong[/green] {json.dumps(msg, indent=2)}")

        elif op == "error":
            self.log_msg(f"[red]error[/red] {json.dumps(msg, indent=2)}")

        elif op == "state.snapshot":
            self.log_msg(f"[magenta]state[/magenta]\n{json.dumps(msg.get('state', {}), indent=2)}")

        elif op == "system.client_error":
            self.log_msg(f"[red]client error[/red] {msg.get('error')}")
            self.update_status()

        else:
            self.log_msg(f"[yellow]{op}[/yellow]\n{json.dumps(msg, indent=2)}")

        self.update_status()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        self.command.value = ""
        if not text:
            return

        try:
            await self.handle_command(text)
        except Exception as e:
            self.log_msg(f"[red]command failed[/red] {repr(e)}")

        self.update_status()

    async def send_turn(self, utterance: str, granularity: str = "chunk") -> None:
        request_id = rid()
        self.client.last_request_id = request_id
        self.response_buffers[request_id] = []

        payload = {
            "op": "conversation.turn",
            "request_id": request_id,
            "text": utterance,
            "stream": True,
            "stream_granularity": granularity,
        }

        if self.client.active_conversation_id:
            payload["conversation_id"] = self.client.active_conversation_id

        await self.client.send(payload)

        conv = self.client.active_conversation_id or "gateway-assigned"
        self.log_msg(f"[blue]you → Zero[/blue] [dim]req={request_id} conv={conv}[/dim] {utterance}")

    async def handle_command(self, text: str):
        if text == "/clear":
            self.events.clear()
            return

        if text == "/connect":
            await self.client.connect(self.on_gateway_message)
            self.log_msg(f"[green]connected[/green] to {self.url}")
            return

        if text == "/disconnect":
            await self.client.disconnect()
            self.log_msg("[yellow]disconnected[/yellow]")
            return

        if text.startswith("/sub "):
            topics = text.removeprefix("/sub ").split()
            self.client.subscriptions.update(topics)
            await self.client.send({"op": "subscribe", "request_id": rid(), "topics": topics})
            return

        if text.startswith("/unsub "):
            topics = text.removeprefix("/unsub ").split()
            for topic in topics:
                self.client.subscriptions.discard(topic)
            await self.client.send({"op": "unsubscribe", "request_id": rid(), "topics": topics})
            return

        if text == "/new":
            await self.client.send({"op": "conversation.new", "request_id": rid()})
            return

        if text.startswith("/use "):
            conversation_id = text.removeprefix("/use ").strip()
            if not conversation_id:
                raise ValueError("/use requires a conversation_id")
            await self.client.send({
                "op": "conversation.use",
                "request_id": rid(),
                "conversation_id": conversation_id,
            })
            return

        if text == "/conversation":
            self.log_msg(
                f"[cyan]active conversation[/cyan] "
                f"{self.client.active_conversation_id or 'none'}"
            )
            return

        if text.startswith("/say-token "):
            await self.send_turn(text.removeprefix("/say-token ").strip(), granularity="token")
            return

        if text.startswith("/say "):
            await self.send_turn(text.removeprefix("/say ").strip(), granularity="chunk")
            return

        if text == "/cancel-conversation":
            await self.client.send({
                "op": "conversation.cancel",
                "request_id": rid(),
                "conversation_id": self.client.active_conversation_id,
            })
            return

        if text.startswith("/cancel"):
            parts = text.split(maxsplit=1)
            target = parts[1].strip() if len(parts) > 1 else self.client.last_request_id
            await self.client.send({
                "op": "conversation.cancel",
                "request_id": rid(),
                "target_request_id": target,
                "conversation_id": self.client.active_conversation_id,
            })
            return

        if text.startswith("/emit "):
            raw = text.removeprefix("/emit ").strip()
            event_data = json.loads(raw)
            if "type" not in event_data:
                raise ValueError("Event JSON must contain a 'type' field")
            await self.client.send({
                "op": "emit",
                "request_id": rid(),
                "event": {
                    "type": event_data["type"],
                    "source": event_data.get("source", "tui"),
                    "priority": event_data.get("priority", 0.5),
                    "ttl_ms": event_data.get("ttl_ms"),
                    "payload": event_data.get("payload", {}),
                },
            })
            return

        if text.startswith("/state"):
            keys = text.removeprefix("/state").strip().split()
            if not keys:
                keys = ["attention"]
            payload = {"op": "state.get", "request_id": rid(), "keys": keys}
            if self.client.active_conversation_id:
                payload["conversation_id"] = self.client.active_conversation_id
            await self.client.send(payload)
            return

        if text == "/ping":
            await self.client.send({"op": "ping", "request_id": rid()})
            return

        await self.send_turn(text, granularity="chunk")

    async def action_quit(self) -> None:
        await self.client.disconnect()
        await super().action_quit()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=get("services.gateway.ws_url"))
    args = parser.parse_args()
    ZeroGatewayTUI(url=args.url).run()


if __name__ == "__main__":
    main()
