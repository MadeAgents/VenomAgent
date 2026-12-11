# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Binary packets used by the on-host venom-adapter IPC transport."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


IPC_AUDIO_UPLINK = 0x02
IPC_AUDIO_DOWNLINK = 0x03


@dataclass(frozen=True, slots=True)
class LocalAudioPacket:
    data: bytes
    sample_rate: int
    source_ts_ms: int


def decode_audio_uplink(payload: bytes) -> LocalAudioPacket | None:
    """Decode ``type + timestamp + sample-rate + PCM16``."""

    if len(payload) < 14 or payload[0] != IPC_AUDIO_UPLINK:
        return None
    pcm = payload[13:]
    if not pcm:
        return None
    return LocalAudioPacket(
        data=pcm,
        source_ts_ms=int.from_bytes(payload[1:9], "big"),
        sample_rate=int.from_bytes(payload[9:13], "big"),
    )


def encode_audio_downlink(metadata: dict[str, Any], wav_bytes: bytes) -> bytes:
    """Encode TTS metadata and raw WAV without base64 for local delivery."""

    header = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return bytes((IPC_AUDIO_DOWNLINK,)) + len(header).to_bytes(4, "big") + header + wav_bytes
