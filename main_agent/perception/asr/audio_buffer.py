# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Iterable

from main_agent.contracts import AudioBufferRef


@dataclass
class _AudioChunk:
    data: memoryview
    session_id: str
    timestamp_ms: int
    sample_rate: int
    duration_ms: int
    stream_generation: int
    start_offset_ms: int
    end_offset_ms: int
    received_at: float
    capture_age_ms: float = 0.0
    submitted: bool = False
    synthetic: bool = False


class UtteranceAudioBuffer:
    """Maps provider offsets to capture time while retaining PCM by reference."""

    def __init__(self, *, retention_ms: int = 30_000) -> None:
        self._chunks: deque[_AudioChunk] = deque()
        self._retention_ms = max(1_000, int(retention_ms))
        self._stream_generation = 0
        self._sent_audio_ms = 0
        self._sent_duration_ms = 0.0
        self.latest_timestamp_ms = 0
        self.latest_session_id = "default"

    @property
    def sent_audio_ms(self) -> int:
        return self._sent_audio_ms

    def record(
        self,
        data: bytes | bytearray | memoryview,
        *,
        session_id: str,
        timestamp_ms: int,
        sample_rate: int,
        duration_ms: int,
        synthetic: bool = False,
        received_at: float | None = None,
        capture_age_ms: float = 0.0,
    ) -> None:
        view = _readonly_view(data)
        start_offset_ms = self._sent_audio_ms
        self._sent_duration_ms += len(view) * 1000 / (max(1, sample_rate) * 2)
        end_offset_ms = round(self._sent_duration_ms)
        chunk = _AudioChunk(
            data=view,
            session_id=session_id or "default",
            timestamp_ms=int(timestamp_ms or 0),
            sample_rate=max(1, int(sample_rate)),
            duration_ms=max(0, int(duration_ms)),
            stream_generation=self._stream_generation,
            start_offset_ms=start_offset_ms,
            end_offset_ms=end_offset_ms,
            received_at=time.monotonic() if received_at is None else received_at,
            capture_age_ms=max(0.0, capture_age_ms),
            submitted=bool(synthetic),
            synthetic=bool(synthetic),
        )
        self._chunks.append(chunk)
        self._sent_audio_ms = end_offset_ms
        self.latest_timestamp_ms = chunk.timestamp_ms
        self.latest_session_id = chunk.session_id
        self._prune()

    def map_offset_to_timestamp(self, offset_ms: int, *, boundary: str = "end") -> int | None:
        current = [
            chunk
            for chunk in self._chunks
            if chunk.stream_generation == self._stream_generation
        ]
        if not current:
            return None
        value = max(0, int(offset_ms))
        # At a capture gap, end(previous) == start(next) in provider offsets,
        # but those two wall-clock instants differ. Speech starts bind to the
        # newer chunk; speech ends bind to the preceding one.
        for chunk in (reversed(current) if boundary == "start" else current):
            if chunk.start_offset_ms <= value <= chunk.end_offset_ms:
                return (
                    chunk.timestamp_ms
                    - chunk.duration_ms
                    + max(0, value - chunk.start_offset_ms)
                )
        return None

    def result_age_ms(self, offset_ms: int, *, now: float | None = None) -> float | None:
        now = time.monotonic() if now is None else now
        current = [c for c in self._chunks if c.stream_generation == self._stream_generation]
        for index in range(len(current) - 1, -1, -1):
            chunk = current[index]
            if not chunk.start_offset_ms <= offset_ms <= chunk.end_offset_ms:
                continue
            if chunk.synthetic:
                chunk = next((c for c in reversed(current[:index]) if not c.synthetic), None)
                if chunk is None:
                    return None
            return max(0.0, (now - chunk.received_at) * 1000 + chunk.capture_age_ms
                       + max(0, chunk.end_offset_ms - offset_ms))
        return None

    def has_offsets(self, start_offset_ms: int, end_offset_ms: int) -> bool:
        return any(
            not chunk.synthetic
            and chunk.stream_generation == self._stream_generation
            and chunk.end_offset_ms > start_offset_ms
            and chunk.start_offset_ms < end_offset_ms
            for chunk in self._chunks
        )

    def take_for_range(
        self,
        start_timestamp_ms: int,
        end_timestamp_ms: int,
        *,
        margin_ms: int = 200,
    ) -> AudioBufferRef | None:
        margin = max(200, int(margin_ms))
        start = int(start_timestamp_ms) - margin
        end = int(end_timestamp_ms) + margin
        selected = [
            chunk
            for chunk in self._chunks
            if not chunk.submitted
            and not chunk.synthetic
            and start <= chunk.timestamp_ms <= end
        ]
        return self._take(selected)

    def take_expired(self, *, timeout_sec: float) -> tuple[str, AudioBufferRef] | None:
        cutoff = time.monotonic() - max(0.0, float(timeout_sec))
        candidates = [
            chunk
            for chunk in self._chunks
            if not chunk.submitted
            and not chunk.synthetic
            and chunk.received_at <= cutoff
        ]
        if not candidates:
            return None
        session_id = candidates[0].session_id
        selected = [chunk for chunk in candidates if chunk.session_id == session_id]
        ref = self._take(selected)
        return (session_id, ref) if ref is not None else None

    def take_all(self) -> list[tuple[str, AudioBufferRef]]:
        pending = [
            chunk
            for chunk in self._chunks
            if not chunk.submitted and not chunk.synthetic
        ]
        results: list[tuple[str, AudioBufferRef]] = []
        while pending:
            session_id = pending[0].session_id
            selected = [chunk for chunk in pending if chunk.session_id == session_id]
            pending = [chunk for chunk in pending if chunk.session_id != session_id]
            ref = self._take(selected)
            if ref is not None:
                results.append((session_id, ref))
        return results

    def reset_stream_offsets(self) -> None:
        self._stream_generation += 1
        self._sent_audio_ms = 0
        self._sent_duration_ms = 0.0
        self._chunks.clear()

    def _take(self, selected: Iterable[_AudioChunk]) -> AudioBufferRef | None:
        chunks = list(selected)
        if not chunks:
            return None
        for chunk in chunks:
            chunk.submitted = True
        first = chunks[0]
        last = chunks[-1]
        ref = AudioBufferRef(
            (chunk.data for chunk in chunks),
            sample_rate=first.sample_rate,
            start_timestamp_ms=max(0, first.timestamp_ms - first.duration_ms),
            end_timestamp_ms=last.timestamp_ms,
        )
        self._prune()
        return ref

    def _prune(self) -> None:
        cutoff = self.latest_timestamp_ms - self._retention_ms
        while (
            self._chunks
            and self._chunks[0].submitted
            and self._chunks[0].timestamp_ms < cutoff
        ):
            self._chunks.popleft()


def _readonly_view(value: bytes | bytearray | memoryview) -> memoryview:
    view = value if isinstance(value, memoryview) else memoryview(value)
    if not view.readonly:
        view = memoryview(bytes(view))
    return view.cast("B") if view.format != "B" else view
