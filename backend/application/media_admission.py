# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Filter media before transport buffering without discarding accompanying controls."""
from __future__ import annotations

_ENVELOPE = {"type", "protocol", "session_id", "client_id", "device_id", "sdk_id",
             "audio_capture_age_ms", "audio_capture_epoch", "has_audio", "has_image", "has_video", "source_ts", "image_source_ts",
             "audio_source_ts", "audio_sample_rate", "audio_level", "image_age_ms", "audio_age_ms",
             "capture_age_ms", "capture_epoch", "audio_sequence", "sequence", "streams", "image", "audio"}


def filter_media_package(package, client_id, bindings, *, session_id="default"):
    if isinstance(package, bytes):
        kind = {1: "image", 2: "audio"}.get(package[0] if package else 0)
        return package if kind is None or bindings.admits_input(client_id, kind, session_id=session_id) else None
    if not isinstance(package, dict):
        return package
    result = dict(package)
    had_media = False
    kept_media = False
    if isinstance(package.get("streams"), list):
        streams = []
        for stream in package["streams"]:
            if not isinstance(stream, dict):
                streams.append(stream)
                continue
            kind = {"video": "image", "image": "image", "audio": "audio", "text": "text"}.get(stream.get("kind"))
            if kind and stream.get("data"):
                had_media = True
                if not bindings.admits_input(client_id, kind, str(stream.get("stream_id") or ""), session_id=session_id):
                    continue
                kept_media = True
            streams.append(stream)
        result["streams"] = streams
    for key, kind in (("image", "image"), ("audio", "audio")):
        if package.get(key):
            had_media = True
            if bindings.admits_input(client_id, kind, session_id=session_id):
                kept_media = True
            else:
                result.pop(key, None)
    if had_media and not kept_media and not (set(result) - _ENVELOPE):
        return None
    return result
