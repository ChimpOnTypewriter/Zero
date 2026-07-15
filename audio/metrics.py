"""Low-overhead internal metrics for the audio pipeline."""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Iterator


class StageMetrics:
    def __init__(self, component: str, *, sample_limit: int = 512):
        self.component = component
        self.sample_limit = max(16, int(sample_limit))
        self._lock = threading.Lock()
        self._samples: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.sample_limit)
        )
        self._counters: dict[str, int] = defaultdict(int)
        self._gauges: dict[str, float] = {}
        self._last_log_at = time.monotonic()

    def observe_ms(self, name: str, value_ms: float) -> None:
        if not math.isfinite(value_ms):
            return
        with self._lock:
            self._samples[name].append(float(value_ms))

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += int(amount)

    def gauge(self, name: str, value: float) -> None:
        if not math.isfinite(value):
            return
        with self._lock:
            self._gauges[name] = float(value)

    @contextmanager
    def timer(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.observe_ms(name, (time.perf_counter() - started) * 1000.0)

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            samples = {
                name: list(values)
                for name, values in self._samples.items()
            }
            counters = dict(self._counters)
            gauges = dict(self._gauges)

        timings: dict[str, dict[str, float | int]] = {}
        for name, values in samples.items():
            if not values:
                continue
            ordered = sorted(values)
            timings[name] = {
                "count": len(ordered),
                "p50_ms": _percentile(ordered, 0.50),
                "p95_ms": _percentile(ordered, 0.95),
                "p99_ms": _percentile(ordered, 0.99),
                "max_ms": ordered[-1],
            }
        return {
            "component": self.component,
            "timings": timings,
            "counters": counters,
            "gauges": gauges,
        }

    def maybe_log(self, interval_s: float) -> None:
        if interval_s <= 0:
            return
        now = time.monotonic()
        with self._lock:
            if now - self._last_log_at < interval_s:
                return
            self._last_log_at = now
        print(
            "[audio_metrics] "
            + json.dumps(
                self.snapshot(),
                separators=(",", ":"),
                sort_keys=True,
            )
        )


def _percentile(ordered: list[float], quantile: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    index = min(
        len(ordered) - 1,
        max(0, math.ceil(quantile * len(ordered)) - 1),
    )
    return ordered[index]


async def metrics_log_loop(
    metrics: StageMetrics,
    *,
    interval_s: float,
) -> None:
    interval_s = max(0.1, float(interval_s))
    while True:
        await asyncio.sleep(interval_s)
        metrics.maybe_log(interval_s)
