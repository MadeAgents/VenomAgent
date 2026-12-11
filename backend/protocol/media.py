# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Normalized media messages shared by WebSocket and WebRTC transports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import time


VIDEO_PACKET_TYPE = 0x01


@dataclass(frozen=True, slots=True)
class VideoFrame:
    data: bytes
    source_ts_ms: int
    transport: str


@dataclass(frozen=True, slots=True)
class AudioChunk:
    data: bytes
    sample_rate: int
    source_ts_ms: int
    transport: str
    received_monotonic: float = 0.0
    capture_age_ms: float = 0.0
    capture_epoch: int = 0
    sequence: int = 0


def websocket_audio_chunk(
    package: dict[str, Any], data: bytes, packet_source_ts: int,
) -> AudioChunk:
    """Use PCM capture time; legacy senders retain their packet timestamp."""
    return AudioChunk(
        data=data,
        sample_rate=int(package.get("audio_sample_rate") or 16000),
        source_ts_ms=int(package.get("audio_source_ts") or packet_source_ts),
        transport="websocket",
        received_monotonic=time.monotonic(),
        capture_age_ms=max(0.0, float(package.get("audio_capture_age_ms") or 0)),
        capture_epoch=int(package.get("audio_capture_epoch") or 0),
        sequence=int(package.get("audio_sequence") or 0),
    )


def decode_websocket_video_packet(payload: bytes) -> VideoFrame | None:
    """Decode the existing type-byte + epoch-ms + JPEG wire format."""

    if len(payload) < 9 or payload[0] != VIDEO_PACKET_TYPE:
        return None
    jpeg = payload[9:]
    if not jpeg:
        return None
    return VideoFrame(
        data=jpeg,
        source_ts_ms=int.from_bytes(payload[1:9], "big"),
        transport="websocket",
    )
