"""
eyes_serial.py

Async-friendly serial adapter for Zero's ESP32 eye firmware.

Expected firmware commands:
    LOOK x y
    GAZE x y
    EXPR name
    BLINK
    WAKE
    SLEEP
    COLOR r g b
    BG r g b
    STATUS

Install:
    pip install pyserial
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Iterable

try:
    import serial
except ImportError:  # lets mock mode still import without pyserial
    serial = None


@dataclass(slots=True)
class EyesSerialConfig:
    port: str | None = None
    baudrate: int = 115200
    timeout: float = 0.1
    write_timeout: float = 0.1
    mock: bool = False


class EyesSerial:
    def __init__(
        self,
        port: str | None = None,
        *,
        baudrate: int = 115200,
        timeout: float = 0.05,
        mock: bool | None = None,
    ):
        self.config = EyesSerialConfig(
            port=port,
            baudrate=baudrate,
            timeout=timeout,
            mock=(port is None if mock is None else mock),
        )
        self._serial = None
        self._lock = asyncio.Lock()

        if not self.config.mock:
            if serial is None:
                raise RuntimeError("pyserial is required for real eye serial output")
            self._serial = serial.Serial(
                self.config.port,
                self.config.baudrate,
                timeout=self.config.timeout,
                write_timeout=self.config.write_timeout,
            )

    async def close(self) -> None:
        if self._serial is not None:
            await asyncio.to_thread(self._serial.close)

    async def command(self, line: str, *, wait_ack: bool = False) -> str | None:
        line = line.strip()
        if not line:
            return None

        if self.config.mock:
            print(f"[eyes mock] {line}")
            return "OK MOCK"
        #print(f"[eyes] {line}")
        async with self._lock:
            assert self._serial is not None
            await asyncio.to_thread(self._serial.write, (line + "\n").encode("utf-8"))
            if wait_ack:
                raw = await asyncio.to_thread(self._serial.readline)
                return raw.decode("utf-8", errors="replace").strip()

        return None

    async def ping(self) -> str | None:
        return await self.command("PING", wait_ack=True)

    async def status(self) -> str | None:
        return await self.command("STATUS", wait_ack=True)

    async def wake(self) -> None:
        await self.command("WAKE")

    async def sleep(self) -> None:
        await self.command("SLEEP")

    async def look_at_screen_point(self, center: Iterable[float]) -> None:
        x, y = list(center)[:2]
        x = _clamp(float(x), 0.0, 1.0)
        y = _clamp(float(y), 0.0, 1.0)
        await self.command(f"LOOK {x:.2f} {y:.2f}")

    async def gaze(self, x: float, y: float) -> None:
        x = _clamp(float(x), -1.0, 1.0)
        y = _clamp(float(y), -1.0, 1.0)
        await self.command(f"GAZE {x:.2f} {y:.2f}")

    async def glance_randomly(self) -> None:
        # Bias toward small glances rather than wild rolling eyes.
        x = random.uniform(0.25, 0.75)
        y = random.uniform(0.30, 0.70)
        await self.look_at_screen_point((x, y))

    async def expression(self, name: str) -> None:
        safe = "".join(ch for ch in name.lower() if ch.isalnum() or ch in "_-")
        await self.command(f"EXPR {safe}")

    async def blink(self) -> None:
        await self.command("BLINK")

    async def lid(self, level: float) -> None:
        level = _clamp(float(level), 0.0, 1.0)
        await self.command(f"LID {level:.2f}")

    async def color(self, r: int, g: int, b: int) -> None:
        await self.command(f"COLOR {_clampi(r)} {_clampi(g)} {_clampi(b)}")

    async def background(self, r: int, g: int, b: int) -> None:
        await self.command(f"BG {_clampi(r)} {_clampi(g)} {_clampi(b)}")

    async def brightness(self, value: int) -> None:
        await self.command(f"BRIGHT {_clampi(value, 0, 255)}")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _clampi(v: int, lo: int = 0, hi: int = 255) -> int:
    return max(lo, min(hi, int(v)))
