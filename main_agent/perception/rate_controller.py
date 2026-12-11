# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from collections.abc import Callable

from main_agent.perception.config import load_perception_config


_MAX_CREDIT_FRAMES = 3.0
_CREDIT_EPSILON = 1e-9


@dataclass
class _RateState:
    last_timestamp_ms: int
    credits: float = 0.0


class PerceptionRateController:
    """Long-term source-timestamp rate policy for perception processors.

    Fractional frame credits preserve cadence phase across jitter.  Keeping a
    small bounded credit balance avoids the severe under-sampling caused by a
    strict minimum-gap check while preventing an idle source from accumulating
    an unbounded burst. Buffer samples and decision events each use a separate
    strict monotonic clock, with no accumulated credits.
    """

    def __init__(
        self,
        *,
        brain_image_fps: float | None = None,
        face_detection_fps: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        configured = load_perception_config().rate
        self._fps = {
            "brain.image": _positive_float(
                brain_image_fps,
                configured.brain_image_fps,
            ),
            "face.detect": _positive_float(
                face_detection_fps,
                configured.face_detection_fps,
            ),
        }
        self._states: dict[tuple[str, str], _RateState] = {}
        self._event_clock = clock
        self._last_event_at: dict[tuple[str, str], float] = {}
        self._last_sample_at: dict[str, float] = {}

    def sample_ready(self, channel: str) -> bool:
        """A separate shared hard ceiling for buffer admission, without idle credits."""
        fps = self._fps.get(channel)
        previous = self._last_sample_at.get(channel)
        return fps is None or previous is None or self._event_clock() - previous >= 1.0 / fps

    def allow_sample(self, channel: str) -> bool:
        if not self.sample_ready(channel):
            return False
        self._last_sample_at[channel] = self._event_clock()
        return True

    def sample_delivered(self, channel: str) -> None:
        """Start the full gap after delivery, including a slow asynchronous sink."""
        self._last_sample_at[channel] = self._event_clock()

    def allow_event(self, channel: str, *, source_id: str = "", force: bool = False) -> bool:
        """Hard emission ceiling without idle credits or capture-clock bypasses.

        Decision events use actual monotonic emission time so delayed
        processing cannot release a burst. Buffer admission has its own cap.
        A scheduled visual refresh may bypass the cap, while still recording
        delivery so an ordinary change cannot immediately duplicate it.
        """
        fps = self._fps.get(channel)
        if fps is None:
            return True
        key = (channel, source_id)
        now = self._event_clock()
        previous = self._last_event_at.get(key)
        if not force and previous is not None and now - previous < 1.0 / fps:
            return False
        self._last_event_at[key] = now
        return True

    def allow(self, channel: str, timestamp_ms: int, *, source_id: str = "") -> bool:
        fps = self._fps.get(channel)
        if fps is None:
            return True
        timestamp_ms = int(timestamp_ms or 0)
        if timestamp_ms <= 0:
            return True
        key = (channel, source_id)
        state = self._states.get(key)
        if state is None or timestamp_ms < state.last_timestamp_ms:
            self._states[key] = _RateState(last_timestamp_ms=timestamp_ms)
            return True
        if timestamp_ms == state.last_timestamp_ms:
            return False

        elapsed_ms = timestamp_ms - state.last_timestamp_ms
        state.last_timestamp_ms = timestamp_ms
        state.credits = min(
            _MAX_CREDIT_FRAMES,
            state.credits + elapsed_ms * fps / 1000.0,
        )
        if state.credits + _CREDIT_EPSILON < 1.0:
            return False
        state.credits = max(0.0, state.credits - 1.0)
        return True

    def fps(self, channel: str) -> float | None:
        return self._fps.get(channel)

    def snapshot(self) -> dict[str, float]:
        return dict(self._fps)


def _positive_float(explicit: float | None, configured: float) -> float:
    try:
        value = float(explicit if explicit is not None else configured)
        return value if math.isfinite(value) and value > 0 else float(configured)
    except (TypeError, ValueError):
        return float(configured)
