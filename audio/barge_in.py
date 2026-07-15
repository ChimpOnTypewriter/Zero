from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .audio_io import convert_to_16k_mono
from .echo_cancellation import EchoCanceller, NoOpEchoCanceller


@dataclass(slots=True)
class BargeInConfig:
    enabled: bool = False
    speech_threshold: float = 0.82
    trigger_ms: int = 320
    cooldown_ms: int = 1000
    frame_ms: int = 32
    pre_roll_ms: int = 500
    min_rms: float = 0.003


@dataclass(slots=True)
class BargeInEvent:
    timestamp: float
    vad_probability: float
    active_ms: int
    rms: float
    pre_roll_16k: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


class BargeInDetector:
    """Conservative interruption evidence detector, active while Zero speaks."""

    def __init__(
        self,
        vad,
        *,
        config: BargeInConfig | None = None,
        echo_canceller: EchoCanceller | None = None,
    ):
        self.vad = vad
        self.cfg = config or BargeInConfig()
        self.echo_canceller = echo_canceller or NoOpEchoCanceller()
        self.requires_reference = bool(
            getattr(self.echo_canceller, "requires_reference", True)
        )
        self.active_frames = 0
        self.cooldown_until = 0.0
        pre_roll_frames = max(1, int(round(self.cfg.pre_roll_ms / self.cfg.frame_ms)))
        self.pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)

    def reset(self, *, clear_pre_roll: bool = True) -> None:
        self.active_frames = 0
        if clear_pre_roll:
            self.pre_roll.clear()
        reset_method = getattr(self.echo_canceller, "reset", None)
        if reset_method is not None:
            reset_method()

    def process_frame(
        self,
        frame_audio: np.ndarray,
        *,
        input_sample_rate: int,
        model_sample_rate: int = 16000,
        ref_audio: np.ndarray | None = None,
        ref_sample_rate: int | None = None,
    ) -> BargeInEvent | None:
        if not self.cfg.enabled:
            return None

        now = time.time()

        mic_16k = convert_to_16k_mono(
            frame_audio,
            input_sample_rate=input_sample_rate,
            model_sample_rate=model_sample_rate,
        )
        if mic_16k.size == 0:
            return None

        self.pre_roll.append(mic_16k)

        if now < self.cooldown_until:
            return None

        ref_16k = None
        if self.requires_reference and ref_audio is not None:
            ref_16k = convert_to_16k_mono(
                ref_audio,
                input_sample_rate=ref_sample_rate or input_sample_rate,
                model_sample_rate=model_sample_rate,
            )

        cleaned = self.echo_canceller.process(mic_16k, ref_16k)
        cleaned = np.asarray(cleaned, dtype=np.float32).reshape(-1)

        if cleaned.size == 0:
            return None

        rms = float(np.sqrt(np.mean(np.square(cleaned)) + 1e-12))
        if rms < self.cfg.min_rms:
            self.active_frames = 0
            return None

        prob = float(self.vad.speech_prob(cleaned))

        if prob >= self.cfg.speech_threshold:
            self.active_frames += 1
        else:
            self.active_frames = 0

        active_ms = self.active_frames * self.cfg.frame_ms
        if active_ms < self.cfg.trigger_ms:
            return None

        self.active_frames = 0
        self.cooldown_until = now + (self.cfg.cooldown_ms / 1000.0)

        pre_roll = (
            np.concatenate(tuple(self.pre_roll))
            if self.pre_roll
            else np.zeros((0,), dtype=np.float32)
        )

        return BargeInEvent(
            timestamp=now,
            vad_probability=prob,
            active_ms=active_ms,
            rms=rms,
            pre_roll_16k=pre_roll,
            metadata={
                "echo_canceller": type(self.echo_canceller).__name__,
                "threshold": self.cfg.speech_threshold,
            },
        )
