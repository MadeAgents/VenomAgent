# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Read-only search vision boundary; no dependency on Brain or device code."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol


@dataclass(frozen=True)
class FrameBoundary:
    epoch: int
    sequence: int
    received_after: float


@dataclass(frozen=True)
class SearchFrame:
    source_id: str
    epoch: int
    sequence: int
    source_ts: int
    received_monotonic: float
    raw_jpeg: bytes
    jpeg: bytes
    width: int
    height: int
    faces: tuple[Mapping[str, Any], ...] = ()
    face_status: str = "pending"
    annotation_age_ms: int = 0
    annotation_completed_monotonic: float = 0.0
    freshness_basis: str = "received_sequence"

    @property
    def boundary(self) -> FrameBoundary:
        return FrameBoundary(self.epoch, self.sequence, self.received_monotonic)

    def metadata(self) -> dict[str, Any]:
        return {
            "frame_id": f"{self.source_id}:{self.epoch}:{self.sequence}",
            "source_id": self.source_id, "stream_epoch": self.epoch,
            "source_ts": self.source_ts, "face_status": self.face_status,
            "annotation_age_ms": self.annotation_age_ms,
            "image_size": [self.width, self.height],
            "freshness_basis": self.freshness_basis,
        }


class SearchFrameError(RuntimeError):
    pass


class SearchVisionProvider(Protocol):
    def mark(self) -> FrameBoundary: ...

    async def next_frame(
        self, *, after: FrameBoundary | None, require_faces: bool,
        timeout_sec: float = 2.0, max_age_sec: float = 1.0,
        render_annotations: bool = True,
    ) -> SearchFrame: ...

    async def annotate(self, frame: SearchFrame) -> SearchFrame: ...
