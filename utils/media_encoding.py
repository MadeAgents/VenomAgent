# Copyright 2026 OPPO

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import base64
import io
import os
import wave
from typing import Any

import cv2
import numpy as np


def numpy_to_base64_jpeg(image: np.ndarray, *, quality: int = 75) -> str:
    """Encode a BGR numpy image to base64 JPEG. Returns empty string on failure."""
    try:
        jpeg_quality = max(1, min(100, int(quality)))
        ok, buf = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )
        if ok:
            return base64.b64encode(buf.tobytes()).decode("utf-8")
    except Exception:
        pass
    return ""


def jpeg_bytes_to_data_url(image: Any) -> str | None:
    if not isinstance(image, (bytes, bytearray, memoryview)) or not image:
        return None
    data = base64.b64encode(bytes(image)).decode("utf-8")
    return f"data:image/jpeg;base64,{data}"


def audio_bytes_from_context(audio: Any) -> bytes:
    """Normalize audio input to raw bytes."""
    if isinstance(audio, bytes):
        return audio
    if isinstance(audio, bytearray):
        return bytes(audio)
    return b""


def audio_bytes_to_data_url(audio: bytes) -> str:
    """Convert audio bytes to a data URL (or raw base64, depending on env config)."""
    data = audio if audio.startswith(b"RIFF") else pcm_to_wav(audio)
    encoded = base64.b64encode(data).decode("ascii")
    if os.environ.get("QWEN_OMNI_INPUT_AUDIO_ENCODING", "data_url").lower() in {
        "base64",
        "raw_base64",
        "plain",
    }:
        return encoded
    return f"data:;base64,{encoded}"


def pcm_to_wav(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw PCM int16 bytes in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(max(1, int(channels or 1)))
        wf.setsampwidth(max(1, int(sample_width or 2)))
        wf.setframerate(max(1, int(sample_rate or 16000)))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()
