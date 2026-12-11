# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Backend client-session and per-modality transport selection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MediaSelection:
    audio: str = "websocket"
    video: str = "websocket"


class SessionService:
    """Prevent duplicate media while WebSocket and WebRTC coexist."""

    def __init__(self) -> None:
        self._media: dict[str, MediaSelection] = {}

    def connect(self, client_id: str) -> None:
        self._media[client_id] = MediaSelection()

    def disconnect(self, client_id: str) -> None:
        self._media.pop(client_id, None)

    def activate(self, client_id: str, kind: str, transport: str) -> None:
        selection = self._media.setdefault(client_id, MediaSelection())
        if kind == "audio":
            selection.audio = transport
        elif kind == "video":
            selection.video = transport

    def use_websocket(self, client_id: str) -> None:
        selection = self._media.get(client_id)
        if selection is not None:
            selection.audio = "websocket"
            selection.video = "websocket"

    def accepts(self, client_id: str, kind: str, transport: str) -> bool:
        selection = self._media.get(client_id) or MediaSelection()
        selected = selection.audio if kind == "audio" else selection.video
        return selected == transport

    def snapshot(self, client_id: str) -> dict[str, str]:
        selection = self._media.get(client_id) or MediaSelection()
        return {"audio": selection.audio, "video": selection.video}
