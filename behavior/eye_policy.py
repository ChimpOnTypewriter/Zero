"""
policy.py

Eye behavior policy for Zero.

Reads AttentionState and sends high-level commands to the eye/display adapter.

This layer should:
- consume attention state
- smooth target movement
- add small embodied behaviors
- avoid spamming redundant commands

This layer should NOT:
- inspect raw vision events
- run detection
- decide what matters socially
"""

from __future__ import annotations

import asyncio
import math
import random
from dataclasses import dataclass
from time import time
from typing import Any

from ..perception.attention import AttentionState


@dataclass(slots=True)
class EyePolicyConfig:
    tick_s: float = 0.08

    # Ignore tiny target movement to reduce jitter.
    deadzone: float = 0.035

    # Exponential smoothing factor for target center.
    # Higher = snappier, lower = smoother.
    smoothing_alpha: float = 0.28

    # Minimum time between sending look commands.
    min_command_interval_s: float = 0.08

    # Random idle behavior.
    idle_glance_probability: float = 0.025
    idle_glance_min_interval_s: float = 1.5

    # While attending to a face, occasionally glance away briefly.
    social_micro_glance_probability: float = 0.006
    social_micro_glance_duration_s: float = 0.25

    # Listening should feel more socially locked-in.
    listening_deadzone_scale: float = 0.6
    listening_smoothing_alpha_scale: float = 0.72

    # If true, eyes still orient toward target while speaking.
    look_while_speaking: bool = True


@dataclass
class EyePolicyRuntime:
    smoothed_center: tuple[float, float] | None = None
    last_command_at: float = 0.0
    last_idle_glance_at: float = 0.0
    last_mode: str | None = None
    last_target_id: str | None = None
    last_sent_center: tuple[float, float] | None = None

    micro_glance_until: float = 0.0
    micro_glance_return_target: tuple[float, float] | None = None


async def eye_policy_loop(
    state: AttentionState,
    eyes,
    *,
    config: EyePolicyConfig | None = None,
) -> None:
    """
    Read attention state and issue eye/display commands.

    Expected optional eye adapter methods:
        await eyes.look_at_screen_point((x, y))
        await eyes.glance_randomly()
        await eyes.expression("thinking")
        await eyes.expression("idle")
        await eyes.expression("speaking")
        await eyes.expression("attending")

    Existing minimal adapter support is fine:
        look_at_screen_point(), glance_randomly(), expression()
    """
    cfg = config or EyePolicyConfig()
    rt = EyePolicyRuntime()

    while True:
        now = time()

        try:
            await apply_eye_policy(state, eyes, cfg, rt, now)
        except Exception as exc:
            print(f"[eye_policy] error: {exc!r}")

        await asyncio.sleep(cfg.tick_s)


async def apply_eye_policy(
    state: AttentionState,
    eyes,
    cfg: EyePolicyConfig,
    rt: EyePolicyRuntime,
    now: float,
) -> None:
    mode = state.mode
    target = state.target

    mode_changed = mode != rt.last_mode
    target_id = target.get("id") if target else None
    target_changed = target_id != rt.last_target_id

    if mode_changed:
        rt.last_mode = mode
        await maybe_set_expression(eyes, mode)

    if target_changed:
        rt.last_target_id = target_id
        rt.smoothed_center = None
        rt.last_sent_center = None
        rt.micro_glance_until = 0.0
        rt.micro_glance_return_target = None

    if mode == "thinking":
        # Thinking expression is enough for now. Do not random-glance constantly.
        return

    if mode == "idle" or not target:
        await maybe_idle_glance(eyes, cfg, rt, now)
        return

    if mode == "speaking" and not cfg.look_while_speaking:
        return

    if mode in {"attending", "listening", "speaking"} and target:
        await attend_to_target(target, mode, eyes, cfg, rt, now)
        return


async def attend_to_target(
    target: dict[str, Any],
    mode: str,
    eyes,
    cfg: EyePolicyConfig,
    rt: EyePolicyRuntime,
    now: float,
) -> None:
    center = parse_center(target.get("center"))
    if center is None:
        return

    # Listening should feel more socially anchored.
    if mode == "listening":
        micro_glance_probability = 0.0
        smoothing_alpha = (
            cfg.smoothing_alpha
            * cfg.listening_smoothing_alpha_scale
        )
        deadzone = cfg.deadzone * cfg.listening_deadzone_scale
    else:
        micro_glance_probability = cfg.social_micro_glance_probability
        smoothing_alpha = cfg.smoothing_alpha
        deadzone = cfg.deadzone

    # Occasionally break gaze very briefly, then return.
    if now < rt.micro_glance_until:
        return

    if (
        target.get("kind") == "face"
        and random.random() < micro_glance_probability
    ):
        rt.micro_glance_until = now + cfg.social_micro_glance_duration_s
        rt.micro_glance_return_target = center
        await call_if_exists(eyes, "glance_randomly")
        return

    smoothed = smooth_center(rt.smoothed_center, center, smoothing_alpha)
    rt.smoothed_center = smoothed

    if rt.last_sent_center is not None:
        if distance(smoothed, rt.last_sent_center) < deadzone:
            return

    if now - rt.last_command_at < cfg.min_command_interval_s:
        return

    await call_if_exists(eyes, "look_at_screen_point", smoothed)

    rt.last_sent_center = smoothed
    rt.last_command_at = now


async def maybe_idle_glance(
    eyes,
    cfg: EyePolicyConfig,
    rt: EyePolicyRuntime,
    now: float,
) -> None:
    if now - rt.last_idle_glance_at < cfg.idle_glance_min_interval_s:
        return

    if random.random() < cfg.idle_glance_probability:
        await call_if_exists(eyes, "glance_randomly")
        rt.last_idle_glance_at = now


async def maybe_set_expression(eyes, mode: str) -> None:
    expression = {
        "idle": "idle",
        "attending": "attending",
        "listening": "attending",
        "thinking": "thinking",
        "speaking": "speaking",
    }.get(mode)

    if expression:
        await call_if_exists(eyes, "expression", expression)


async def call_if_exists(obj, method_name: str, *args):
    method = getattr(obj, method_name, None)
    if method is None:
        return None

    result = method(*args)

    if asyncio.iscoroutine(result):
        return await result

    return result


def parse_center(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None

    try:
        x = float(value[0])
        y = float(value[1])
    except (TypeError, ValueError):
        return None

    return (clamp(x, 0.0, 1.0), clamp(y, 0.0, 1.0))


def smooth_center(
    previous: tuple[float, float] | None,
    current: tuple[float, float],
    alpha: float,
) -> tuple[float, float]:
    if previous is None:
        return current

    alpha = clamp(alpha, 0.0, 1.0)
    return (
        previous[0] * (1.0 - alpha) + current[0] * alpha,
        previous[1] * (1.0 - alpha) + current[1] * alpha,
    )


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
