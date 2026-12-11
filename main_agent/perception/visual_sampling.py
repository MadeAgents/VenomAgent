# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded candidates for the single continuous visual output."""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Callable
from typing import Any

from .frame import ImageFrameRef


class LatestVisualFrames:
    def __init__(self, *, max_age_sec: float, on_discard: Callable[[ImageFrameRef], None] | None = None) -> None:
        self.max_age_sec = max_age_sec
        self._on_discard = on_discard
        self.raw: ImageFrameRef | None = None
        self.completed: tuple[ImageFrameRef, dict[str, Any]] | None = None
        self._sequence = 0
        self._sent_sequence = 0
        self._source_id = ""

    @property
    def pending(self) -> bool:
        return self.raw is not None or self.completed is not None

    def offer(self, frame: ImageFrameRef) -> None:
        previous = (self.raw, self.completed[0] if self.completed else None)
        if frame.source_id != self._source_id:
            self.completed = None
            self._source_id = frame.source_id
        self._sequence += 1
        frame.metadata["_visual_sequence"] = self._sequence
        self.raw = frame
        self._discard_unheld(previous)

    def complete(self, frame: ImageFrameRef, annotation: dict[str, Any]) -> bool:
        sequence = int(frame.metadata.get("_visual_sequence") or 0)
        if (sequence <= self._sent_sequence or frame.source_id != self._source_id
                or annotation.get("face_status") not in {"fresh", "empty"}
                or int(annotation.get("source_ts", frame.timestamp_ms)) != frame.timestamp_ms):
            return False
        if self.completed is not None and sequence < self.completed[0].metadata["_visual_sequence"]:
            return False
        previous = self.completed[0] if self.completed else None
        self.completed = frame, deepcopy(annotation)
        self._discard_unheld((previous,))
        return True

    def take(self, now: float) -> tuple[ImageFrameRef, dict[str, Any]] | None:
        previous = (self.raw, self.completed[0] if self.completed else None)
        selected = None
        if self.completed is not None:
            frame, annotation = self.completed
            if now - frame.received_monotonic <= self.max_age_sec:
                selected = frame, annotation
        if selected is None and self.raw is not None:
            selected = self.raw, {"face_status": "unavailable", "faces": []}
        self.completed = None
        if selected is None:
            self._discard_unheld(previous)
            return None
        self._sent_sequence = int(selected[0].metadata["_visual_sequence"])
        if self.raw is not None and self.raw.metadata["_visual_sequence"] <= self._sent_sequence:
            self.raw = None
        self._discard_unheld(previous, selected=selected[0])
        return selected

    def clear(self) -> None:
        previous = (self.raw, self.completed[0] if self.completed else None)
        self.raw = None
        self.completed = None
        self._discard_unheld(previous)

    def _discard_unheld(self, frames, *, selected=None) -> None:
        if self._on_discard is None:
            return
        held = (self.raw, self.completed[0] if self.completed else None, selected)
        seen = set()
        for frame in frames:
            if frame is not None and id(frame) not in seen and all(frame is not item for item in held):
                seen.add(id(frame))
                self._on_discard(frame)
