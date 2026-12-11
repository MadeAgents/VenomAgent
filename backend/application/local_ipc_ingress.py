# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded ingress queue for the local adapter IPC fast path."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from typing import Any


_VIDEO_FRAME = 0x01
_AUDIO_FRAME = 0x02


class LocalIpcIngressQueue:
    """Keep socket reads independent of slow perception ingestion.

    Media is bounded and latest-real-time biased: overflow first evicts an old
    video frame, then the oldest audio packet. JSON/control packages are never
    selected for eviction.
    """

    def __init__(
        self,
        *,
        max_media: int = 64,
        on_drop: Callable[[str, int], None] | None = None,
    ) -> None:
        self._max_media = max(1, int(max_media))
        self._items: deque[bytes | dict[str, Any] | None] = deque()
        self._media_count = 0
        self._ready = asyncio.Event()
        self._closed = False
        self._on_drop = on_drop
        self._dropped_video = 0
        self._dropped_audio = 0
        self._max_depth = 0

    def put_nowait(self, package: bytes | dict[str, Any]) -> None:
        if self._closed:
            return
        if isinstance(package, bytes):
            if self._media_count >= self._max_media:
                self._evict_media()
            self._media_count += 1
        self._items.append(package)
        self._max_depth = max(self._max_depth, len(self._items))
        self._ready.set()

    async def get(self) -> bytes | dict[str, Any] | None:
        while True:
            if self._items:
                package = self._items.popleft()
                if package is None:
                    self._closed = True
                    return None
                if isinstance(package, bytes):
                    self._media_count = max(0, self._media_count - 1)
                return package
            if self._closed:
                return None
            self._ready.clear()
            if self._items or self._closed:
                continue
            await self._ready.wait()

    def get_nowait(self) -> bytes | dict[str, Any] | None:
        if not self._items:
            return None
        package = self._items.popleft()
        if package is None:
            self._closed = True
            return None
        if isinstance(package, bytes):
            self._media_count = max(0, self._media_count - 1)
        return package

    def close(self) -> None:
        if self._closed:
            return
        self._items.append(None)
        self._ready.set()

    @property
    def qsize(self) -> int:
        return len(self._items)

    def snapshot(self) -> dict[str, int]:
        return {
            "queue_size": len(self._items),
            "media_size": self._media_count,
            "max_media": self._max_media,
            "max_depth": self._max_depth,
            "dropped_video_frames": self._dropped_video,
            "dropped_audio_packets": self._dropped_audio,
        }

    def _evict_media(self) -> None:
        frame_type = _VIDEO_FRAME
        frame_index = _find_media(self._items, frame_type)
        if frame_index is None:
            frame_type = _AUDIO_FRAME
            frame_index = _find_media(self._items, frame_type)
        if frame_index is None:
            return

        del self._items[frame_index]
        self._media_count -= 1
        if frame_type == _VIDEO_FRAME:
            self._dropped_video += 1
            if self._on_drop is not None:
                self._on_drop("video", self._dropped_video)
        else:
            self._dropped_audio += 1
            if self._on_drop is not None:
                self._on_drop("audio", self._dropped_audio)


def _find_media(
    items: deque[bytes | dict[str, Any] | None],
    frame_type: int,
) -> int | None:
    for index, package in enumerate(items):
        if isinstance(package, bytes) and package and package[0] == frame_type:
            return index
    return None
