# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Queue WAV chunks from the Agent as a WebRTC audio track."""

from __future__ import annotations

import asyncio
import base64
import io
import wave
from fractions import Fraction
from typing import Any


WEBRTC_SAMPLE_RATE = 48_000
FRAME_SAMPLES = 960  # 20 ms at 48 kHz


def _imports() -> tuple[type, type, type]:
    from aiortc import MediaStreamTrack
    from av import AudioFrame, AudioResampler

    return MediaStreamTrack, AudioFrame, AudioResampler


try:
    _MediaStreamTrack, _AudioFrame, _AudioResampler = _imports()
except ImportError:  # Allows HTTP/WS operation before the optional extra is installed.
    class _MediaStreamTrack:  # type: ignore[no-redef]
        kind = "audio"

        def stop(self) -> None:
            return None

    _AudioFrame = None
    _AudioResampler = None


class AgentAudioTrack(_MediaStreamTrack):
    kind = "audio"

    def __init__(self) -> None:
        if _AudioFrame is None:
            raise RuntimeError("WebRTC requires the 'aiortc' dependency")
        super().__init__()
        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=128)
        self._buffer = bytearray()
        self._pts = 0

    async def enqueue_wav_base64(self, value: str) -> None:
        if not value:
            return
        pcm = self._wav_to_48k_mono(base64.b64decode(value))
        if not pcm:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self._queue.put_nowait(pcm)

    def clear(self) -> None:
        self._buffer.clear()
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    async def recv(self) -> Any:
        target_bytes = FRAME_SAMPLES * 2
        while len(self._buffer) < target_bytes:
            self._buffer.extend(await self._queue.get())
        pcm = bytes(self._buffer[:target_bytes])
        del self._buffer[:target_bytes]

        frame = _AudioFrame(format="s16", layout="mono", samples=FRAME_SAMPLES)
        frame.planes[0].update(pcm)
        frame.sample_rate = WEBRTC_SAMPLE_RATE
        frame.time_base = Fraction(1, WEBRTC_SAMPLE_RATE)
        frame.pts = self._pts
        self._pts += FRAME_SAMPLES
        return frame

    @staticmethod
    def _wav_to_48k_mono(data: bytes) -> bytes:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            raw = wav.readframes(wav.getnframes())
        if width != 2:
            raise ValueError(f"unsupported TTS WAV sample width: {width}")

        import numpy as np

        samples = np.frombuffer(raw, dtype="<i2")
        if channels > 1:
            samples = samples.reshape(-1, channels).astype(np.int32).mean(axis=1)
            samples = samples.astype(np.int16)
        source = _AudioFrame.from_ndarray(
            samples.reshape(1, -1),
            format="s16",
            layout="mono",
        )
        source.sample_rate = rate
        resampler = _AudioResampler(
            format="s16",
            layout="mono",
            rate=WEBRTC_SAMPLE_RATE,
        )
        frames = resampler.resample(source)
        return b"".join(frame.to_ndarray().tobytes() for frame in frames)
