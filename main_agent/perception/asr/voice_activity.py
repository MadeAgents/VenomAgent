# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import deque

import webrtcvad


class SpeechActivity:
    """Watchdog evidence only: never mute or discard audio sent to ASR."""

    def __init__(self, *, sample_rate: int, mode: int, min_voiced_ms: int,
                 silence_ms: int) -> None:
        self.sample_rate = sample_rate if sample_rate in {8000, 16000, 32000, 48000} else 16000
        self._mode = mode
        self.min_voiced_ms = min_voiced_ms
        self._silence_sec = silence_ms / 1000
        self.reset()

    def reset(self) -> None:
        self._vad = webrtcvad.Vad(self._mode)
        self._tail = b""
        self._recent: deque[tuple[bool, float]] = deque(maxlen=max(20, (self.min_voiced_ms + 19) // 20))
        self.started_at: float | None = None
        self.last_voice_at: float | None = None

    def mark_provider_speech(self, now: float) -> None:
        if self.started_at is None:
            self.started_at = now
        self.last_voice_at = max(self.last_voice_at or now, now)

    def process(self, audio: bytes | memoryview, *, now: float) -> None:
        data = self._tail + bytes(audio)
        frame_bytes = self.sample_rate * 20 // 1000 * 2
        consumed = len(data) // frame_bytes * frame_bytes
        for index in range(0, consumed, frame_bytes):
            frame = data[index:index + frame_bytes]
            at = now - (len(data) - index - frame_bytes) / (self.sample_rate * 2)
            # Silence still advances the VAD's hangover; widely separated
            # fragments must not accumulate into a confirmed utterance.
            voiced = self._vad.is_speech(frame, self.sample_rate) and any(frame)
            while self._recent and at - self._recent[0][1] > self._recent.maxlen * 0.02:
                self._recent.popleft()
            self._recent.append((voiced, at))
            if voiced:
                self.last_voice_at = at
            if self.started_at is None and sum(v for v, _ in self._recent) * 20 >= self.min_voiced_ms:
                self.started_at = next(t for v, t in self._recent if v) - 0.02
        self._tail = data[consumed:]

    def speaking(self, now: float) -> bool:
        return (self.started_at is not None and self.last_voice_at is not None
                and now - self.last_voice_at < self._silence_sec)
