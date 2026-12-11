# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Any

import numpy as np


class RealtimeAudioPreprocessor:
    """Optional ASR-only filtering; capture PCM remains untouched downstream."""

    def __init__(
        self,
        *,
        sample_rate: int,
        enabled: bool,
        highpass_hz: float,
        rms_gate: float,
        peak_gate_multiplier: float,
        vad_enabled: bool,
        vad_mode: int,
        vad_min_ratio: float,
        vad_rms_gate_multiplier: float,
    ) -> None:
        self._sample_rate = sample_rate
        self._enabled = enabled
        self._rms_gate = max(0.0, rms_gate)
        self._peak_gate_multiplier = max(1.0, peak_gate_multiplier)
        self._vad_min_ratio = max(0.0, min(1.0, vad_min_ratio))
        self._vad_rms_gate_multiplier = max(1.0, vad_rms_gate_multiplier)
        self._vad: Any = None
        self._hp_alpha = 0.0
        self._hp_prev_x = 0.0
        self._hp_prev_y = 0.0
        if highpass_hz > 0 and sample_rate > 0:
            rc = 1.0 / (2.0 * math.pi * highpass_hz)
            dt = 1.0 / sample_rate
            self._hp_alpha = rc / (rc + dt)
        if vad_enabled:
            for package in ("webrtcvad-wheels", "webrtcvad"):
                try:
                    self._vad = __import__(package).Vad(max(0, min(3, vad_mode)))
                    break
                except Exception:
                    continue

    def process(self, audio: bytes | memoryview, sample_rate: int) -> bytes | memoryview:
        if not self._enabled or not audio or sample_rate != self._sample_rate:
            return audio
        samples = np.frombuffer(audio, dtype=np.int16)
        if not samples.size:
            return audio
        values = samples.astype(np.float32) / 32768.0
        values -= float(np.mean(values))
        if self._hp_alpha > 0.0:
            values = self._highpass(values)
        rms = float(np.sqrt(np.mean(values * values))) if values.size else 0.0
        peak = float(np.max(np.abs(values))) if values.size else 0.0
        processed = np.clip(values * 32768.0, -32768, 32767).astype(np.int16).tobytes()
        muted = (
            self._rms_gate > 0.0
            and rms < self._rms_gate
            and peak < self._rms_gate * self._peak_gate_multiplier
        )
        if not muted and self._vad is not None:
            muted = (
                self._voiced_ratio(processed) < self._vad_min_ratio
                and rms < self._rms_gate * self._vad_rms_gate_multiplier
            )
        return b"\x00" * len(processed) if muted else processed

    def _highpass(self, values: np.ndarray) -> np.ndarray:
        result = np.empty_like(values)
        previous_x = self._hp_prev_x
        previous_y = self._hp_prev_y
        for index in range(values.size):
            current = float(values[index])
            filtered = self._hp_alpha * (previous_y + current - previous_x)
            result[index] = filtered
            previous_x, previous_y = current, filtered
        self._hp_prev_x, self._hp_prev_y = previous_x, previous_y
        return result

    def _voiced_ratio(self, audio: bytes) -> float:
        frame_bytes = int(self._sample_rate * 20 / 1000) * 2
        if frame_bytes <= 0 or len(audio) < frame_bytes:
            return 0.0
        frames = [
            audio[index:index + frame_bytes]
            for index in range(0, len(audio) - frame_bytes + 1, frame_bytes)
        ]
        return sum(self._vad.is_speech(frame, self._sample_rate) for frame in frames) / len(frames)
