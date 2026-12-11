# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Mechanical guard for the optional UWB reply posture on robot-mobile."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


TURN_THRESHOLD_DEG = 45.0
# body_state on robot-mobile typically arrives ~1 Hz; keep a margin above one period.
UWB_MAX_AGE_MS = 2000


@dataclass(frozen=True)
class UwbSample:
    available: bool
    angle_deg: float | None
    received_at_ms: int


@dataclass(frozen=True)
class SpeakerTurnDecision:
    turn: bool
    reason: str
    angle_deg: float | None = None
    sample_age_ms: int | None = None


class SpeakerTurnPolicy:
    def __init__(
        self,
        task_board: Any,
        user_speaking: Callable[[], bool],
        uwb_sample: Callable[[], UwbSample | None],
        *,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._tasks = task_board
        self._user_speaking = user_speaking
        self._uwb_sample = uwb_sample
        self._clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)

    def decide(self, *, current_task: Any | None = None) -> SpeakerTurnDecision:
        def reject(reason: str, angle: float | None = None, age_ms: int | None = None) -> SpeakerTurnDecision:
            return SpeakerTurnDecision(False, reason, angle, age_ms)

        if self._user_speaking():
            return reject("user_speaking")
        running = self._tasks.current_running()
        if running is not None and running is not current_task:
            return reject("task_running")
        sample = self._uwb_sample()
        now_ms = self._clock_ms()
        if sample is None:
            return reject("uwb_unavailable_no_sample")
        age_ms = now_ms - sample.received_at_ms if sample.received_at_ms > 0 else None
        if not sample.available:
            return reject("uwb_unavailable_false", sample.angle_deg, age_ms)
        if sample.received_at_ms <= 0 or age_ms is None or age_ms < -1000 or age_ms > UWB_MAX_AGE_MS:
            return reject("uwb_stale", None, age_ms)
        angle = sample.angle_deg
        if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle):
            return reject("uwb_invalid", None, age_ms)
        if abs(angle) > 180:
            return reject("uwb_invalid", None, age_ms)
        if abs(angle) <= TURN_THRESHOLD_DEG:
            return reject("angle_within_threshold", float(angle), age_ms)
        return SpeakerTurnDecision(True, "turn", float(angle), age_ms)
