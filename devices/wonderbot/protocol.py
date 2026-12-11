# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""WonderBot ASCII-over-NUS protocol codecs."""

from __future__ import annotations

from dataclasses import dataclass

DIR_RIGHT = 0
DIR_RIGHT_FORWARD = 1
DIR_FORWARD = 2
DIR_LEFT_FORWARD = 3
DIR_LEFT = 4
DIR_LEFT_BACK = 5
DIR_BACKWARD = 6
DIR_RIGHT_BACK = 7
DIR_STOP = 8
DIR_ROTATE_LEFT = 9
DIR_ROTATE_RIGHT = 10
VALID_DIRECTIONS = frozenset(range(DIR_RIGHT, DIR_ROTATE_RIGHT + 1))
FRONT_APPROACH_DIRECTIONS = frozenset({DIR_FORWARD, DIR_LEFT_FORWARD, DIR_RIGHT_FORWARD})


def build_frame(*fields: str | int) -> bytes:
    """Return one ASCII command frame, including its trailing ``|$``."""
    if not fields:
        raise ValueError("a WonderBot frame requires a command")
    normalized = tuple(str(field).strip() for field in fields)
    if any(not field or "|" in field or "$" in field for field in normalized):
        raise ValueError("WonderBot fields must be non-empty and cannot contain | or $")
    return ("|".join(normalized) + "|$").encode("ascii")


def command_motion(direction: int) -> bytes:
    if direction not in VALID_DIRECTIONS:
        raise ValueError(f"invalid WonderBot direction: {direction}")
    return build_frame("A", direction)


def command_speed(speed: int) -> bytes:
    if not 0 <= speed <= 100:
        raise ValueError("WonderBot speed must be in [0, 100]")
    return build_frame("C", speed)


def command_rgb(red: int, green: int, blue: int) -> bytes:
    return build_frame("B", *(_clamp_byte(value) for value in (red, green, blue)))


def command_request_status() -> bytes:
    return build_frame("D")


def command_servo(angle: int) -> bytes:
    if not 0 <= angle <= 100:
        raise ValueError("WonderBot servo angle must be in [0, 100]")
    # The device's coordinate system is inverted relative to the Android UI.
    return build_frame("E", 100 - angle)


def command_avoidance(enabled: bool) -> bytes:
    return build_frame("F", 1 if enabled else 0)


def command_stop() -> bytes:
    return command_motion(DIR_STOP)


@dataclass(frozen=True)
class DistanceVoltage:
    distance: int
    voltage_mv: int


def parse_uplink(frame: bytes | str) -> DistanceVoltage | int | None:
    """Parse a complete WonderBot Notify frame.

    Status reports are ``$distance,voltage_mv$`` and speed echoes are
    ``C|speed|$``. Unknown or malformed reports are deliberately ignored.
    """
    try:
        text = frame.decode("ascii") if isinstance(frame, bytes) else str(frame)
    except UnicodeDecodeError:
        return None
    text = text.strip()
    if text.startswith("$") and text.endswith("$"):
        fields = text[1:-1].split(",")
        if len(fields) == 2:
            try:
                return DistanceVoltage(int(fields[0].strip()), int(fields[1].strip()))
            except ValueError:
                return None
    if text.startswith("C|") and text.endswith("|$"):
        fields = text.split("|")
        if len(fields) >= 3:
            try:
                return int(fields[1].strip())
            except ValueError:
                return None
    return None


def _clamp_byte(value: int) -> int:
    return max(0, min(255, int(value)))
