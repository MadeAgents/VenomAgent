# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""JSON media bindings for the ``venom-device/1`` protocol."""

from __future__ import annotations

import base64
from typing import Any, Callable


DEVICE_PROTOCOL = "venom-device/1"


def _decode_base64(data: str | None) -> bytes:
    if not data:
        return b""
    try:
        if "," in data and data[:32].lower().startswith("data:"):
            data = data.split(",", 1)[1]
        return base64.b64decode(data, validate=False)
    except Exception:
        return b""


def decode_media_payloads(
    package: dict[str, Any],
    *,
    decode_base64: Callable[[Any], bytes] = _decode_base64,
) -> tuple[bytes, bytes, int]:
    """Return latest JPEG/image, concatenated PCM audio and sample rate.

    The V1 stream array is preferred.  Top-level ``image`` / ``audio`` fields
    remain a migration fallback.
    """

    image = b""
    audio_parts: list[bytes] = []
    sample_rate = int(package.get("audio_sample_rate") or 16_000)
    streams = package.get("streams")
    if isinstance(streams, list):
        for stream in streams:
            if not isinstance(stream, dict):
                continue
            kind = str(stream.get("kind") or "").strip()
            data = decode_base64(stream.get("data"))
            if not data:
                continue
            if kind in {"video", "image"}:
                image = data
            elif kind == "audio":
                audio_parts.append(data)
                sample_rate = int(stream.get("sample_rate") or sample_rate)
        return image, b"".join(audio_parts), sample_rate
    return (
        decode_base64(package.get("image")),
        decode_base64(package.get("audio")),
        sample_rate,
    )


def device_output_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate backend output into the device protocol media vocabulary."""

    message_type = str(payload.get("type") or "")
    if message_type == "audio_chunk":
        streaming = bool(payload.get("streaming"))
        return {
            "protocol": DEVICE_PROTOCOL,
            "type": "media_packet",
            "session_id": str(payload.get("session_id") or ""),
            "source_ts": int(payload.get("source_ts") or 0),
            "streaming": streaming,
            "streams": [
                {
                    "stream_id": "speaker",
                    "kind": "audio",
                    "encoding": "wav",
                    "data": str(payload.get("audio_base64") or ""),
                    "task_id": str(payload.get("task_id") or ""),
                    "index": int(payload.get("index") or 0),
                    "sentence_index": int(payload.get("sentence_index") or 0),
                    "streaming": streaming,
                    "text": str(payload.get("text") or ""),
                }
            ],
        }
    if message_type == "stop_audio":
        stop = payload.get("payload")
        stop = stop if isinstance(stop, dict) else payload
        return {
            "protocol": DEVICE_PROTOCOL,
            "type": "media_stop",
            "session_id": str(payload.get("session_id") or stop.get("session_id") or "default"),
            "stream_id": "speaker",
            "task_id": str(stop.get("task_id") or ""),
            "reason": str(stop.get("reason") or ""),
        }
    return payload
