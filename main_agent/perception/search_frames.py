# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded same-frame snapshots, independent of Brain's publishing policy."""
from __future__ import annotations

import asyncio
import base64
import copy
import time
from collections import deque
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

from main_agent.contracts.search import FrameBoundary, SearchFrame, SearchFrameError
from main_agent.perception.frame import ImageFrameRef
from main_agent.perception.packager import render_annotated_frame, _visual_faces


@dataclass
class _Snapshot:
    frame: ImageFrameRef
    epoch: int
    sequence: int
    annotation: dict[str, Any] | None = None
    completed: float = 0.0


class _Source:
    def __init__(self) -> None:
        self.epoch = 0
        self.sequence = 0
        self.last_ts = 0
        self.raw: deque[_Snapshot] = deque(maxlen=3)
        self.annotated: deque[_Snapshot] = deque(maxlen=3)
        self.changed = asyncio.Event()


class SearchFrameStore:
    def __init__(self) -> None:
        self._sources: dict[str, _Source] = {}
        self._latest_source_id = ""
        self._closed = False

    def for_source(self, source_id: str) -> "SearchFrameReader":
        return SearchFrameReader(self, source_id)

    def latest_source_id(self) -> str:
        return self._latest_source_id

    def _source(self, source_id: str) -> _Source:
        return self._sources.setdefault(source_id, _Source())

    def offer(self, frame: ImageFrameRef) -> None:
        if self._closed:
            return
        self._latest_source_id = frame.source_id
        state = self._source(frame.source_id)
        if state.last_ts and frame.timestamp_ms < state.last_ts:
            self.invalidate(frame.source_id)
        state.last_ts = frame.timestamp_ms
        state.sequence += 1
        frame.search_epoch = state.epoch
        frame.search_sequence = state.sequence
        state.raw.append(_Snapshot(frame, state.epoch, state.sequence))
        state.changed.set()

    def complete(self, frame: ImageFrameRef, annotation: dict[str, Any]) -> None:
        if self._closed or not frame.search_sequence:
            return
        state = self._source(frame.source_id)
        if frame.search_epoch != state.epoch:
            return
        if state.annotated and frame.search_sequence <= state.annotated[-1].sequence:
            return
        # A stale overlay must never be paired with a new frame.
        if int(annotation.get("source_ts", frame.timestamp_ms)) != frame.timestamp_ms:
            return
        state.annotated.append(_Snapshot(
            frame, state.epoch, frame.search_sequence,
            copy.deepcopy(annotation), time.perf_counter(),
        ))
        state.changed.set()

    def invalidate(self, source_id: str) -> None:
        state = self._source(source_id)
        state.epoch += 1
        state.last_ts = 0
        state.raw.clear()
        state.annotated.clear()
        state.changed.set()

    def close(self) -> None:
        self._closed = True
        for source in self._sources.values():
            source.raw.clear()
            source.annotated.clear()
            source.changed.set()


class SearchFrameReader:
    def __init__(self, store: SearchFrameStore, source_id: str) -> None:
        self.store = store
        self.source_id = source_id

    def mark(self) -> FrameBoundary:
        source = self.store._source(self.source_id)
        return FrameBoundary(source.epoch, source.sequence, time.perf_counter())

    async def next_frame(
        self, *, after: FrameBoundary | None, require_faces: bool,
        timeout_sec: float = 2.0, max_age_sec: float = 1.0,
        render_annotations: bool = True,
    ) -> SearchFrame:
        source = self.store._source(self.source_id)
        epoch = source.epoch if after is None else after.epoch
        deadline = time.perf_counter() + timeout_sec
        # Small bounded grace for optional overlays; object search remains usable
        # when FaceIdentity is offline. This is not an identity-stability wait.
        optional_until = time.perf_counter() + min(0.15, timeout_sec)
        while True:
            if self.store._closed:
                raise SearchFrameError("vision_closed")
            if source.epoch != epoch:
                raise SearchFrameError("vision_source_changed")
            now = time.perf_counter()

            def eligible(item: _Snapshot) -> bool:
                return (
                    item.epoch == epoch
                    and now - item.frame.received_monotonic <= max_age_sec
                    and (after is None or (
                        item.sequence > after.sequence
                        and item.frame.received_monotonic > after.received_after
                    ))
                )

            annotated = next((item for item in reversed(source.annotated) if eligible(item)), None)
            raw = next((item for item in reversed(source.raw) if eligible(item)), None)
            selected = annotated
            if selected is None and not require_faces and now >= optional_until:
                selected = raw
            if selected is not None:
                result = await asyncio.to_thread(_render, selected, render_annotations)
                if source.epoch != epoch or self.store._closed:
                    raise SearchFrameError("vision_source_changed")
                if time.perf_counter() - result.received_monotonic > max_age_sec:
                    raise SearchFrameError("frame_stale")
                return result
            remaining = deadline - now
            if remaining <= 0:
                raise SearchFrameError("face_annotation_unavailable" if require_faces and raw else "frame_timeout")
            source.changed.clear()
            wait = remaining
            if not require_faces and now < optional_until:
                wait = min(wait, optional_until - now)
            try:
                await asyncio.wait_for(source.changed.wait(), wait)
            except asyncio.TimeoutError:
                pass

    async def annotate(self, frame: SearchFrame) -> SearchFrame:
        def render() -> SearchFrame:
            if not frame.faces or frame.face_status not in {"fresh", "empty"} or frame.annotation_age_ms:
                return frame
            import cv2
            import numpy as np

            image = cv2.imdecode(np.frombuffer(frame.raw_jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise SearchFrameError("invalid_frame")
            url = render_annotated_frame(
                image, _visual_faces([dict(face) for face in frame.faces]),
                original_resolution=True, name_only=True,
            )
            return replace(frame, jpeg=base64.b64decode(url.split(",", 1)[1]))

        return await asyncio.to_thread(render)


class LatestSearchVision:
    """Read whichever camera most recently delivered a frame."""

    def __init__(self, store: SearchFrameStore) -> None:
        self._store = store

    def mark(self) -> FrameBoundary:
        return self._reader().mark()

    async def next_frame(self, **kwargs: Any) -> SearchFrame:
        return await self._reader().next_frame(**kwargs)

    async def annotate(self, frame: SearchFrame) -> SearchFrame:
        return await self._reader().annotate(frame)

    def _reader(self) -> SearchFrameReader:
        return self._store.for_source(self._store.latest_source_id())


def _render(snapshot: _Snapshot, render_annotations: bool = True) -> SearchFrame:
    frame = snapshot.frame
    raw = frame.jpeg_bytes()
    image = frame.ndarray()
    if not raw or image is None:
        raise SearchFrameError("invalid_frame")
    annotation = snapshot.annotation or {}
    status = str(annotation.get("face_status") or "pending")
    age = int(annotation.get("annotation_age_ms") or 0)
    faces = annotation.get("faces") or []
    # Held/stale annotations are not current-frame identity evidence.
    usable = status in {"fresh", "empty"} and age == 0
    jpeg = raw
    if render_annotations and usable and faces:
        url = render_annotated_frame(
            image, _visual_faces(faces), original_resolution=True, name_only=True,
        )
        jpeg = base64.b64decode(url.split(",", 1)[1])
    return SearchFrame(
        source_id=frame.source_id, epoch=snapshot.epoch, sequence=snapshot.sequence,
        source_ts=frame.timestamp_ms, received_monotonic=frame.received_monotonic,
        raw_jpeg=raw, jpeg=jpeg, width=image.shape[1], height=image.shape[0],
        faces=tuple(_freeze(face) for face in faces) if usable else (),
        face_status=status, annotation_age_ms=age,
        annotation_completed_monotonic=snapshot.completed,
    )


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value
