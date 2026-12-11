# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Non-blocking ingress buffering for WebSocket media packages."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from typing import Any, Literal


MediaKind = Literal["video", "audio"]
WebSocketPackage = bytes | dict[str, Any]
WebSocketIngressItem = tuple[int, WebSocketPackage, int]

_VIDEO_FRAME = 0x01
_AUDIO_FRAME = 0x02


class WebSocketIngressQueue:
    """Keep socket reads independent of slow downstream media handling.

    Binary camera frames are latest-value state, just like MediaIngress.
    Only media contributes to the bounded capacity.  On overload the queue
    evicts the oldest video first, then the oldest audio.  Control packages and
    media packages carrying interactions remain lossless and ordered.
    """

    def __init__(
        self,
        *,
        max_media: int,
        on_drop: Callable[[MediaKind, int], None] | None = None,
    ) -> None:
        self._max_media = max(1, int(max_media))
        self._items: deque[WebSocketIngressItem] = deque()
        self._media_count = 0
        self._ready = asyncio.Event()
        self._on_drop = on_drop
        self._dropped_video = 0
        self._dropped_audio = 0
        self._max_depth = 0

    def offer(
        self,
        count: int,
        package: WebSocketPackage,
        arrival_ns: int,
    ) -> None:
        """Offer a package without waiting for queue capacity."""

        kind = _droppable_media_kind(package)
        if isinstance(package, bytes) and kind == "video":
            # Phone JPEGs must not spend seconds behind older JPEGs before
            # they even reach MediaIngress's latest-frame slot. Keep JSON
            # packages intact: they may also carry state or session data.
            for index in range(len(self._items) - 1, -1, -1):
                previous = self._items[index][1]
                if isinstance(previous, bytes) and _droppable_media_kind(previous) == "video":
                    del self._items[index]
                    self._media_count -= 1
                    self._record_drop("video")
        if kind is not None and self._media_count >= self._max_media:
            self._evict_oldest_media()
        self._items.append((int(count), package, int(arrival_ns)))
        if kind is not None:
            self._media_count += 1
        self._max_depth = max(self._max_depth, len(self._items))
        self._ready.set()

    async def get(self) -> WebSocketIngressItem:
        while True:
            if self._items:
                return self.get_nowait()
            self._ready.clear()
            if self._items:
                continue
            await self._ready.wait()

    def get_nowait(self) -> WebSocketIngressItem:
        if not self._items:
            raise asyncio.QueueEmpty
        item = self._items.popleft()
        if _droppable_media_kind(item[1]) is not None:
            self._media_count = max(0, self._media_count - 1)
        return item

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

    def _evict_oldest_media(self) -> None:
        for preferred in ("video", "audio"):
            for index, item in enumerate(self._items):
                if _droppable_media_kind(item[1]) != preferred:
                    continue
                del self._items[index]
                self._media_count -= 1
                self._record_drop(preferred)
                return

    def _record_drop(self, kind: MediaKind) -> None:
        if kind == "video":
            self._dropped_video += 1
            total = self._dropped_video
        else:
            self._dropped_audio += 1
            total = self._dropped_audio
        if self._on_drop is not None:
            self._on_drop(kind, total)


def _droppable_media_kind(package: WebSocketPackage) -> MediaKind | None:
    if isinstance(package, bytes):
        if not package:
            return None
        if package[0] == _VIDEO_FRAME:
            return "video"
        if package[0] == _AUDIO_FRAME:
            return "audio"
        return None

    interactions = package.get("interactions")
    if isinstance(interactions, list) and interactions:
        return None

    package_type = str(package.get("type") or "").strip()
    if package_type and package_type != "media_packet":
        return None

    has_audio = bool(package.get("audio") or package.get("has_audio"))
    has_video = bool(
        package.get("image")
        or package.get("video")
        or package.get("has_image")
        or package.get("has_video")
    )
    streams = package.get("streams")
    if isinstance(streams, list):
        for stream in streams:
            if not isinstance(stream, dict):
                continue
            kind = str(stream.get("kind") or "").strip().lower()
            has_audio = has_audio or kind == "audio"
            has_video = has_video or kind in {"video", "image"}

    # Mixed media is treated as audio so video-first eviction preserves it
    # until no older video-only package remains.
    if has_audio:
        return "audio"
    if has_video:
        return "video"
    return None
