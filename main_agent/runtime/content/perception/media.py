# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Rolling audio references, with the same receipt-time boundary as frames."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import replace

from main_agent.contracts import AudioBufferRef, BrainInput


class AudioWindow:
    def __init__(self, *, max_age_ms: int = 30_000, max_chunks: int = 1500,
                 max_bytes: int = 4_000_000) -> None:
        self.max_age_ms = max(1, max_age_ms)
        self.max_chunks = max(1, max_chunks)
        self.max_bytes = max(1, max_bytes)
        self._chunks: deque[BrainInput] = deque()
        self._bytes = 0

    def append(self, observation: BrainInput) -> BrainInput:
        if observation.audio is None or not isinstance(observation.audio.value, AudioBufferRef):
            raise ValueError("audio samples require an AudioBufferRef")
        now = int(time.time() * 1000)
        received = int(observation.metadata.get("received_timestamp_ms") or now)
        observation = replace(observation, metadata={**observation.metadata, "received_timestamp_ms": received})
        size = observation.audio.value.byte_length
        if size <= self.max_bytes:
            self._chunks.append(observation)
            self._bytes += size
        self._prune(now)
        return observation

    def _prune(self, now: int) -> None:
        # Arrival order and source clocks may differ across capture ports.
        retained = deque(item for item in self._chunks
                         if now - int(item.metadata["received_timestamp_ms"]) <= self.max_age_ms)
        self._chunks = retained
        self._bytes = sum(item.audio.value.byte_length for item in retained)
        while len(self._chunks) > self.max_chunks or self._bytes > self.max_bytes:
            self._bytes -= self._chunks.popleft().audio.value.byte_length

    def read(self, *, session_id: str = "default", anchor_timestamp_ms: int | None = None,
             max_age_ms: int | None = None, count: int | None = None) -> tuple[BrainInput, ...]:
        now = int(time.time() * 1000)
        self._prune(now)
        anchor = now if anchor_timestamp_ms is None else anchor_timestamp_ms
        age = self.max_age_ms if max_age_ms is None else min(self.max_age_ms, max(1, max_age_ms))
        items = tuple(item for item in self._chunks if item.session_id == session_id
                      and anchor - age <= int(item.metadata["received_timestamp_ms"]) <= anchor)
        return items if count is None else items[-max(1, count):]

    def clear(self) -> None:
        self._chunks.clear()
        self._bytes = 0
