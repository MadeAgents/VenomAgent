# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Host-side stand-in for libAoa_robot (algo_uwb_aoa_merge).

The vendor ships only a static .a. Parameters and call order follow
libAoa_robot.h / the ROS example / Robot Monitor: window anti-jitter,
then a first-order low-pass, with a gap timeout that clears the buffer.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from .geometry import UwbFix, polar_to_xy, wrap_deg
from .protocol import UwbPosition

STATE_OK = 0
STATE_BAD = -1
STATE_BAD_DISTANCE = -2
STATE_BAD_ANGLE = -3


class AoaRobotFilter:
    """Cartesian median window + IIR, matching the documented libAoa knobs."""

    def __init__(self, config: Any | None = None) -> None:
        self.win_fil = _clamp_int(getattr(config, "win_fil", 5), 1, 20)
        self.stopband_rate = _clamp_float(
            getattr(config, "stopband_rate", 0.1), 0.1, 0.4
        )
        self.clean_buffer_time_sec = max(
            0.0, float(getattr(config, "clean_buffer_time_sec", 2.0) or 0.0)
        )
        self.antenna_up = bool(getattr(config, "antenna_up", True))
        self.angle_offset_deg = float(getattr(config, "angle_offset_deg", 0.0) or 0.0)
        self.distance_offset_m = float(getattr(config, "distance_offset_m", 0.0) or 0.0)
        self.use_pitch_within_m = float(getattr(config, "use_pitch_within_m", 2.0) or 0.0)
        self.station_offset_m = tuple(
            getattr(config, "station_offset_m", (0.0, 0.0)) or (0.0, 0.0)
        )
        self._window: deque[tuple[float, float]] = deque(maxlen=self.win_fil)
        self._filtered: tuple[float, float] | None = None
        self._last_ts_ms: int | None = None

    def reset(self) -> None:
        self._window.clear()
        self._filtered = None
        self._last_ts_ms = None

    def update(self, position: UwbPosition, sample_ts_ms: int) -> tuple[UwbFix | None, int]:
        if not math.isfinite(position.distance_m) or position.distance_m <= 0:
            return None, STATE_BAD_DISTANCE
        if not math.isfinite(position.angle_deg) or not -180.0 <= position.angle_deg <= 180.0:
            return None, STATE_BAD_ANGLE
        if self._gap_requires_reset(sample_ts_ms):
            self.reset()
        x_m, y_m, azimuth = polar_to_xy(
            position.distance_m,
            position.angle_deg,
            position.pitch_deg,
            antenna_up=self.antenna_up,
            angle_offset_deg=self.angle_offset_deg,
            distance_offset_m=self.distance_offset_m,
            use_pitch_within_m=self.use_pitch_within_m,
            station_offset_m=self.station_offset_m,
        )
        self._window.append((x_m, y_m))
        med_x, med_y = _median_xy(self._window)
        alpha = self.stopband_rate
        if self._filtered is None:
            filt_x, filt_y = med_x, med_y
        else:
            prev_x, prev_y = self._filtered
            filt_x = prev_x + alpha * (med_x - prev_x)
            filt_y = prev_y + alpha * (med_y - prev_y)
        self._filtered = (filt_x, filt_y)
        self._last_ts_ms = int(sample_ts_ms)
        radius = math.hypot(filt_x, filt_y)
        rad = math.atan2(filt_y, filt_x)
        return (
            UwbFix(
                sample_ts_ms=int(sample_ts_ms),
                tag_id=position.tag_id,
                distance_m=radius,
                raw_angle_deg=wrap_deg(math.degrees(rad)),
                pitch_deg=position.pitch_deg,
                quality=position.quality,
                x_m=filt_x,
                y_m=filt_y,
                available=True,
            ),
            STATE_OK,
        )

    def _gap_requires_reset(self, sample_ts_ms: int) -> bool:
        if self._last_ts_ms is None or self.clean_buffer_time_sec <= 0:
            return False
        gap_s = (int(sample_ts_ms) - self._last_ts_ms) / 1000.0
        return gap_s > self.clean_buffer_time_sec


def _median_xy(points: deque[tuple[float, float]]) -> tuple[float, float]:
    xs = sorted(point[0] for point in points)
    ys = sorted(point[1] for point in points)
    return _median(xs), _median(ys)


def _median(values: list[float]) -> float:
    count = len(values)
    mid = count // 2
    if count % 2:
        return values[mid]
    return 0.5 * (values[mid - 1] + values[mid])


def _clamp_int(value: Any, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = low
    return max(low, min(high, number))


def _clamp_float(value: Any, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = low
    if not math.isfinite(number):
        return low
    return max(low, min(high, number))
