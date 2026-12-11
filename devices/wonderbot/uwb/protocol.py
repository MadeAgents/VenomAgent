# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""ONE1000 UART framing and C5 position TLV, matching g1_uwb_read.py."""

from __future__ import annotations

import binascii
import math
import struct
from collections.abc import Iterator
from dataclasses import dataclass

C5_POSITION = 0xC5
CONFIG_FIRA_RANGING = 0x60
RANGING_START = 0x01
RANGING_STOP = 0x02
DEFAULT_SESSION_ID = 0x00001111
_MIN_TLV = 2
_MAX_TLV = 4096
_MIN_C5_VALUE = 27


@dataclass(frozen=True, slots=True)
class UwbPosition:
    tag_id: int
    distance_m: float
    angle_deg: float
    pitch_deg: float
    quality: int


class One1000Parser:
    """Incremental 55 AA / CRC16-XMODEM frame splitter."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> Iterator[tuple[int, bytes]]:
        self._buf.extend(data)
        while len(self._buf) >= 7:
            pos = self._buf.find(b"\x55\xaa")
            if pos < 0:
                self._buf[:] = self._buf[-1:]
                return
            del self._buf[:pos]
            if len(self._buf) < 7:
                return
            total = int.from_bytes(self._buf[3:5], "little")
            if not _MIN_TLV <= total <= _MAX_TLV:
                del self._buf[0]
                continue
            if len(self._buf) < total + 7:
                return
            tlv = bytes(self._buf[5 : 5 + total])
            crc = int.from_bytes(self._buf[5 + total : 7 + total], "big")
            if binascii.crc_hqx(tlv, 0) != crc:
                del self._buf[0]
                continue
            del self._buf[: total + 7]
            yield from _iter_tlv(tlv)


def parse_c5_value(value: bytes) -> UwbPosition | None:
    """Parse NOTIFY_POSITION value. Offsets are from the C5 value start."""

    if len(value) < _MIN_C5_VALUE:
        return None
    distance, angle, pitch = struct.unpack_from("<fff", value, 14)
    if not (
        math.isfinite(distance)
        and distance > 0
        and math.isfinite(angle)
        and -180.0 <= angle <= 180.0
    ):
        return None
    rssi_len = value[26]
    if len(value) < 27 + rssi_len:
        return None
    quality_index = 27 + rssi_len + 4
    quality = value[quality_index] if len(value) > quality_index else 255
    tag_id = struct.unpack_from("<I", value, 8)[0]
    pitch_out = pitch if math.isfinite(pitch) else float("nan")
    return UwbPosition(
        tag_id=int(tag_id),
        distance_m=float(distance),
        angle_deg=float(angle),
        pitch_deg=float(pitch_out),
        quality=int(quality),
    )


def quality_accepted(position: UwbPosition | None, minimum: int) -> bool:
    if position is None:
        return False
    return minimum <= position.quality <= 100


def latest_c5(parser: One1000Parser, data: bytes) -> UwbPosition | None:
    """Keep only the last C5 in this chunk, matching g1_uwb_read.py."""

    latest: UwbPosition | None = None
    for kind, value in parser.feed(data):
        if kind == C5_POSITION:
            latest = parse_c5_value(value)
    return latest


def build_c5_frame(
    *,
    distance_m: float,
    angle_deg: float,
    pitch_deg: float = 0.0,
    quality: int = 90,
    tag_id: int = 0,
    seq: int = 1,
    rssi_len: int = 6,
) -> bytes:
    """Test helper: one well-formed C5 notify frame."""

    rssi = bytes([0] * max(0, int(rssi_len)))
    value = bytearray(27 + len(rssi) + 5)
    struct.pack_into("<I", value, 8, int(tag_id) & 0xFFFFFFFF)
    struct.pack_into("<fff", value, 14, float(distance_m), float(angle_deg), float(pitch_deg))
    value[26] = len(rssi)
    value[27 : 27 + len(rssi)] = rssi
    value[27 + len(rssi) + 4] = int(quality) & 0xFF
    tlv = bytes([C5_POSITION, len(value)]) + bytes(value)
    crc = binascii.crc_hqx(tlv, 0).to_bytes(2, "big")
    header = bytes([0x55, 0xAA, int(seq) & 0xFF]) + len(tlv).to_bytes(2, "little")
    return header + tlv + crc


def build_tlv_frame(type_id: int, value: bytes, *, seq: int = 0) -> bytes:
    tlv = bytes([int(type_id) & 0xFF, len(value) & 0xFF]) + bytes(value)
    crc = binascii.crc_hqx(tlv, 0).to_bytes(2, "big")
    return bytes([0x55, 0xAA, int(seq) & 0xFF]) + len(tlv).to_bytes(2, "little") + tlv + crc


def ranging_start_frame(
    *,
    session_id: int = DEFAULT_SESSION_ID,
    seq: int = 0,
) -> bytes:
    value = bytes([RANGING_START]) + int(session_id).to_bytes(4, "little")
    return build_tlv_frame(CONFIG_FIRA_RANGING, value, seq=seq)


def ranging_stop_frame(
    *,
    session_id: int = DEFAULT_SESSION_ID,
    seq: int = 1,
) -> bytes:
    value = bytes([RANGING_STOP]) + int(session_id).to_bytes(4, "little")
    return build_tlv_frame(CONFIG_FIRA_RANGING, value, seq=seq)


def _iter_tlv(tlv: bytes) -> Iterator[tuple[int, bytes]]:
    offset = 0
    items: list[tuple[int, bytes]] = []
    while offset + 2 <= len(tlv):
        kind, length = tlv[offset], tlv[offset + 1]
        end = offset + 2 + length
        if end > len(tlv):
            return
        items.append((kind, tlv[offset + 2 : end]))
        offset = end
    if offset == len(tlv):
        yield from items
