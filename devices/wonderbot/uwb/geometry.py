# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Polar C5 observation → robot-frame XY (ONE1000 极坐标换算文档)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .protocol import UwbPosition

UWB_STALE_MS = 500
ROBOT_FRAME = "robot"


@dataclass(frozen=True, slots=True)
class UwbFix:
    sample_ts_ms: int
    tag_id: int
    distance_m: float
    raw_angle_deg: float
    pitch_deg: float
    quality: int
    x_m: float
    y_m: float
    available: bool = True

    def as_body_dict(self) -> dict[str, object]:
        return {
            "available": self.available,
            "distance_m": self.distance_m,
            "raw_angle_deg": self.raw_angle_deg,
            "quality": self.quality,
            "x_m": self.x_m,
            "y_m": self.y_m,
            "tag_id": self.tag_id,
            "timestamp_ms": self.sample_ts_ms,
            "frame_id": ROBOT_FRAME,
        }


def polar_to_xy(
    distance_m: float,
    angle_deg: float,
    pitch_deg: float,
    *,
    antenna_up: bool,
    angle_offset_deg: float = 0.0,
    distance_offset_m: float = 0.0,
    use_pitch_within_m: float = 2.0,
    station_offset_m: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float, float]:
    """Return (x_m, y_m, azimuth_deg) in the anchor/robot frame.

    Antenna facing up multiplies the device angle by -1, as in the vendor
    conversion note. Pitch is only used inside ``use_pitch_within_m``.
    """

    dist = float(distance_m) + float(distance_offset_m)
    azimuth = wrap_deg(float(angle_deg) + float(angle_offset_deg))
    if antenna_up:
        azimuth = wrap_deg(azimuth * -1.0)
    radian = math.radians(azimuth)
    horizontal = dist
    if (
        use_pitch_within_m > 0
        and 0 < dist <= use_pitch_within_m
        and math.isfinite(pitch_deg)
        and 0.0 < float(pitch_deg) <= 90.0
    ):
        horizontal = dist * math.sin(math.radians(float(pitch_deg)))
    x_m = horizontal * math.cos(radian) + float(station_offset_m[0])
    y_m = horizontal * math.sin(radian) + float(station_offset_m[1])
    return x_m, y_m, azimuth


def fix_from_position(
    position: UwbPosition,
    *,
    sample_ts_ms: int,
    antenna_up: bool,
    angle_offset_deg: float = 0.0,
    distance_offset_m: float = 0.0,
    use_pitch_within_m: float = 2.0,
    station_offset_m: tuple[float, float] = (0.0, 0.0),
) -> UwbFix:
    x_m, y_m, azimuth = polar_to_xy(
        position.distance_m,
        position.angle_deg,
        position.pitch_deg,
        antenna_up=antenna_up,
        angle_offset_deg=angle_offset_deg,
        distance_offset_m=distance_offset_m,
        use_pitch_within_m=use_pitch_within_m,
        station_offset_m=station_offset_m,
    )
    return UwbFix(
        sample_ts_ms=int(sample_ts_ms),
        tag_id=position.tag_id,
        distance_m=position.distance_m + float(distance_offset_m),
        raw_angle_deg=azimuth,
        pitch_deg=position.pitch_deg,
        quality=position.quality,
        x_m=x_m,
        y_m=y_m,
        available=True,
    )


def render_uwb_text(uwb: dict[str, Any] | UwbFix | None, *, stale: bool = False) -> str:
    if stale or uwb is None:
        return "UWB 无信号"
    payload = uwb.as_body_dict() if isinstance(uwb, UwbFix) else uwb
    if payload.get("available") is not True:
        return "UWB 无信号"
    distance = payload.get("distance_m")
    angle = payload.get("raw_angle_deg")
    quality = payload.get("quality")
    bits: list[str] = []
    if _is_number(distance):
        bits.append(f"{float(distance):.2f}m")
    if _is_number(angle):
        value = float(angle)
        direction = "正前方" if value == 0 else ("左侧" if value < 0 else "右侧")
        bits.append(f"{direction} {abs(value):.1f}°")
    text = "UWB 目标 " + ", ".join(bits) if bits else "UWB 目标"
    if _is_number(quality):
        text += f" (信号质量 {int(quality)})"
    return text


def wrap_deg(angle: float) -> float:
    wrapped = (float(angle) + 180.0) % 360.0 - 180.0
    if wrapped == -180.0:
        return 180.0
    return wrapped


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
