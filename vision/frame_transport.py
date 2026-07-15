"""Same-host latest-frame transport backed by a double-buffered mmap file."""

from __future__ import annotations

import fcntl
import mmap
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


MAGIC = b"ZVISN2\0\0"
GLOBAL_HEADER = struct.Struct("<8sQI4x")
SLOT_HEADER = struct.Struct("<QddIII64s64sB7x")
from ..config import get

DEFAULT_SHARED_FRAME_PATH = get("vision_transport.shared_frame_path")
SLOT_COUNT = 2

# Byte-range advisory locks provide acquire/release ordering across processes,
# including Jetson's ARM CPUs. The lock bytes are advisory and do not modify
# the mmap contents.
GLOBAL_LOCK_OFFSET = 0
SLOT_LOCK_BASE = 1


def _encode_text(value: str) -> bytes:
    return value.encode("utf-8")[:63].ljust(64, b"\0")


def _decode_text(value: bytes) -> str:
    return value.split(b"\0", 1)[0].decode("utf-8", errors="replace")


@dataclass(slots=True)
class SharedFrame:
    frame_bgr: np.ndarray
    frame_id: str
    camera_id: str
    timestamp: float
    monotonic_timestamp: float | None = None
    generation: int | None = None
    committed: bool = True


class SharedFrameWriter:
    def __init__(self, path: str, *, max_width: int, max_height: int):
        self.path = Path(path)
        self.capacity = int(max_width) * int(max_height) * 3
        if self.capacity <= 0:
            raise ValueError("shared frame dimensions must be positive")
        self.slot_size = SLOT_HEADER.size + self.capacity
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w+b")
        self._file.truncate(GLOBAL_HEADER.size + SLOT_COUNT * self.slot_size)
        os.chmod(self.path, 0o660)
        self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_WRITE)
        self._generation = 0
        GLOBAL_HEADER.pack_into(self._mmap, 0, MAGIC, 0, 0)

    def write(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str,
        camera_id: str,
        timestamp: float,
        monotonic_timestamp: float | None = None,
        committed: bool = True,
    ) -> int:
        frame = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("shared frames must have shape (height, width, 3)")
        height, width = frame.shape[:2]
        payload_size = frame.nbytes
        if payload_size > self.capacity:
            raise ValueError(
                f"frame requires {payload_size} bytes; shared capacity is {self.capacity}"
            )

        self._generation += 1
        generation = self._generation
        slot = generation % SLOT_COUNT
        slot_offset = self._slot_offset(slot)
        mono = 0.0 if monotonic_timestamp is None else float(monotonic_timestamp)

        self._lock_slot(slot, exclusive=True)
        try:
            SLOT_HEADER.pack_into(
                self._mmap,
                slot_offset,
                generation,
                float(timestamp),
                mono,
                width,
                height,
                payload_size,
                _encode_text(camera_id),
                _encode_text(frame_id),
                int(bool(committed)),
            )
            payload_offset = slot_offset + SLOT_HEADER.size
            self._mmap[payload_offset : payload_offset + payload_size] = frame.reshape(-1)

            self._lock_global(exclusive=True)
            try:
                GLOBAL_HEADER.pack_into(self._mmap, 0, MAGIC, generation, slot)
            finally:
                self._unlock(GLOBAL_LOCK_OFFSET)
        finally:
            self._unlock(SLOT_LOCK_BASE + slot)
        return generation

    def mark_committed(self, frame_id: str, *, generation: int | None = None) -> bool:
        candidates = (
            [generation % SLOT_COUNT]
            if generation is not None
            else list(range(SLOT_COUNT))
        )
        for slot in candidates:
            self._lock_slot(slot, exclusive=True)
            try:
                values = list(SLOT_HEADER.unpack_from(self._mmap, self._slot_offset(slot)))
                slot_generation = int(values[0])
                if generation is not None and slot_generation != generation:
                    continue
                if _decode_text(values[7]) != frame_id:
                    continue
                values[8] = 1
                SLOT_HEADER.pack_into(self._mmap, self._slot_offset(slot), *values)
                return True
            finally:
                self._unlock(SLOT_LOCK_BASE + slot)
        return False

    def _slot_offset(self, slot: int) -> int:
        return GLOBAL_HEADER.size + slot * self.slot_size

    def _lock_global(self, *, exclusive: bool) -> None:
        self._lock(GLOBAL_LOCK_OFFSET, exclusive=exclusive)

    def _lock_slot(self, slot: int, *, exclusive: bool) -> None:
        self._lock(SLOT_LOCK_BASE + slot, exclusive=exclusive)

    def _lock(self, offset: int, *, exclusive: bool) -> None:
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.lockf(self._file.fileno(), operation, 1, offset, os.SEEK_SET)

    def _unlock(self, offset: int) -> None:
        fcntl.lockf(self._file.fileno(), fcntl.LOCK_UN, 1, offset, os.SEEK_SET)

    def close(self, *, unlink: bool = True) -> None:
        self._mmap.close()
        self._file.close()
        if unlink:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass


class SharedFrameReader:
    def __init__(self, path: str, *, max_age_s: float | None = None):
        self.path = Path(path)
        self.max_age_s = max_age_s
        self.stale_reads = 0
        self.contention_reads = 0
        self._file = None
        self._mmap = None
        self._capacity = 0
        self._slot_size = 0
        self._reuse_pixels: np.ndarray | None = None
        self.current_generation: int | None = None

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._file is not None:
            self._file.close()
            self._file = None
        self._capacity = 0
        self._slot_size = 0
        self.current_generation = None

    def read(
        self,
        *,
        attempts: int = 3,
        after_generation: int | None = None,
        reuse_buffer: bool = False,
    ) -> SharedFrame | None:
        mapping_opened = False
        if self._mmap is not None and not self._mapping_current():
            self.close()
        if self._mmap is None:
            if not self._open():
                return None
            mapping_opened = True
        assert self._mmap is not None and self._file is not None

        for attempt in range(max(1, attempts)):
            try:
                self._lock(GLOBAL_LOCK_OFFSET, exclusive=False)
                magic, generation, slot = GLOBAL_HEADER.unpack_from(self._mmap, 0)
                if magic != MAGIC or generation == 0 or slot >= SLOT_COUNT:
                    return None
                self.current_generation = int(generation)
                if (
                    not mapping_opened
                    and after_generation is not None
                    and generation == after_generation
                ):
                    return None
            except (OSError, ValueError, struct.error):
                self.close()
                return None
            finally:
                self._unlock_quietly(GLOBAL_LOCK_OFFSET)

            slot_locked = False
            try:
                self._lock(SLOT_LOCK_BASE + slot, exclusive=False)
                slot_locked = True
                self._lock(GLOBAL_LOCK_OFFSET, exclusive=False)
                try:
                    current = GLOBAL_HEADER.unpack_from(self._mmap, 0)
                finally:
                    self._unlock_quietly(GLOBAL_LOCK_OFFSET)
                if current[0] != MAGIC or current[1:] != (generation, slot):
                    shared = None
                else:
                    shared = self._read_locked_slot(
                        slot,
                        generation,
                        reuse_buffer=reuse_buffer,
                    )
            except (OSError, ValueError, struct.error):
                shared = None
            finally:
                if slot_locked:
                    self._unlock_quietly(SLOT_LOCK_BASE + slot)

            if shared is not None:
                if self._is_stale(shared):
                    self.stale_reads += 1
                    return None
                return shared
            self.contention_reads += 1
            if attempt + 1 < max(1, attempts):
                time.sleep(0)
        return None

    def commit_status(self, frame_id: str, generation: int | None) -> bool | None:
        if self._mmap is not None and not self._mapping_current():
            self.close()
        if self._mmap is None and not self._open():
            return None
        assert self._mmap is not None
        slots = [generation % SLOT_COUNT] if generation is not None else range(SLOT_COUNT)
        for slot in slots:
            self._lock(SLOT_LOCK_BASE + slot, exclusive=False)
            try:
                values = SLOT_HEADER.unpack_from(self._mmap, self._slot_offset(slot))
                if generation is not None and values[0] != generation:
                    continue
                if _decode_text(values[7]) == frame_id:
                    return bool(values[8])
            finally:
                self._unlock_quietly(SLOT_LOCK_BASE + slot)
        return None

    def _read_locked_slot(
        self,
        slot: int,
        generation: int,
        *,
        reuse_buffer: bool = False,
    ) -> SharedFrame | None:
        assert self._mmap is not None
        values = SLOT_HEADER.unpack_from(self._mmap, self._slot_offset(slot))
        (
            slot_generation,
            timestamp,
            monotonic_timestamp,
            width,
            height,
            payload_size,
            camera,
            frame,
            committed,
        ) = values
        if slot_generation != generation or width == 0 or height == 0:
            return None
        expected_size = width * height * 3
        if payload_size != expected_size or payload_size > self._capacity:
            return None
        payload_offset = self._slot_offset(slot) + SLOT_HEADER.size
        source = np.frombuffer(
            self._mmap, dtype=np.uint8, count=payload_size, offset=payload_offset
        )
        if reuse_buffer:
            if self._reuse_pixels is None or self._reuse_pixels.size < payload_size:
                self._reuse_pixels = np.empty(self._capacity, dtype=np.uint8)
            pixels = self._reuse_pixels[:payload_size]
            np.copyto(pixels, source)
        else:
            pixels = source.copy()
        return SharedFrame(
            pixels.reshape((height, width, 3)),
            _decode_text(frame),
            _decode_text(camera),
            timestamp,
            monotonic_timestamp or None,
            generation,
            bool(committed),
        )

    def _is_stale(self, frame: SharedFrame) -> bool:
        if self.max_age_s is None:
            return False
        if frame.monotonic_timestamp is not None:
            return time.monotonic() - frame.monotonic_timestamp > self.max_age_s
        return time.time() - frame.timestamp > self.max_age_s

    def _slot_offset(self, slot: int) -> int:
        return GLOBAL_HEADER.size + slot * self._slot_size

    def _mapping_current(self) -> bool:
        if self._file is None:
            return False
        try:
            return os.stat(self.path).st_ino == os.fstat(self._file.fileno()).st_ino
        except (FileNotFoundError, OSError, ValueError):
            return False

    def _open(self) -> bool:
        try:
            self._file = self.path.open("rb")
            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            magic, _, _ = GLOBAL_HEADER.unpack_from(self._mmap, 0)
            if magic != MAGIC:
                raise ValueError("unsupported shared-frame format")
            payload_bytes = len(self._mmap) - GLOBAL_HEADER.size
            if payload_bytes <= 0 or payload_bytes % SLOT_COUNT:
                raise ValueError("invalid shared-frame size")
            self._slot_size = payload_bytes // SLOT_COUNT
            self._capacity = self._slot_size - SLOT_HEADER.size
            if self._capacity <= 0:
                raise ValueError("invalid shared-frame capacity")
            return True
        except (FileNotFoundError, OSError, ValueError, struct.error):
            self.close()
            return False

    def _lock(self, offset: int, *, exclusive: bool) -> None:
        assert self._file is not None
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.lockf(self._file.fileno(), operation, 1, offset, os.SEEK_SET)

    def _unlock_quietly(self, offset: int) -> None:
        if self._file is None:
            return
        try:
            fcntl.lockf(
                self._file.fileno(), fcntl.LOCK_UN, 1, offset, os.SEEK_SET
            )
        except (OSError, ValueError):
            pass
