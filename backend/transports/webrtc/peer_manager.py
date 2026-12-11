# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""WebRTC peer lifecycle and signaling application adapter."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any, Callable

from backend.transports.webrtc.inbound_tracks import (
    consume_audio_track,
    consume_video_track,
)
from backend.transports.webrtc.outbound_audio import AgentAudioTrack
from backend.transports.webrtc.session_clock import SessionClock


EventCallback = Callable[[str, dict[str, Any]], None]
TrackCallback = Callable[[str, str], None]


@dataclass
class PeerSession:
    client_id: str
    connection: Any
    clock: SessionClock
    audio_output: AgentAudioTrack
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)


class WebRTCPeerManager:
    def __init__(
        self,
        ingress: Any,
        *,
        emit: EventCallback | None = None,
        on_track: TrackCallback | None = None,
        on_close: Callable[[str], None] | None = None,
    ) -> None:
        self._ingress = ingress
        self._emit = emit
        self._on_track = on_track
        self._on_close = on_close
        self._peers: dict[str, PeerSession] = {}
        self._lock = asyncio.Lock()

    @property
    def available(self) -> bool:
        try:
            import aiortc  # noqa: F401
        except ImportError:
            return False
        return True

    def status(self, client_id: str) -> dict[str, Any]:
        peer = self._peers.get(client_id)
        if peer is None:
            return {"available": self.available, "connected": False}
        return {
            "available": True,
            "connected": peer.connection.connectionState == "connected",
            "connection_state": peer.connection.connectionState,
            "ice_connection_state": peer.connection.iceConnectionState,
        }

    async def accept_offer(
        self,
        client_id: str,
        *,
        sdp: str,
        sdp_type: str = "offer",
    ) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError("WebRTC requires the 'aiortc' dependency")
        from aiortc import (
            RTCConfiguration,
            RTCIceServer,
            RTCPeerConnection,
            RTCSessionDescription,
        )

        await self.close(client_id)
        ice_urls = tuple(
            item.strip()
            for item in os.environ.get("WEBRTC_ICE_SERVERS", "").split(",")
            if item.strip()
        )
        configuration = RTCConfiguration(
            iceServers=[RTCIceServer(urls=list(ice_urls))] if ice_urls else []
        )
        connection = RTCPeerConnection(configuration=configuration)
        audio_output = AgentAudioTrack()
        peer = PeerSession(
            client_id=client_id,
            connection=connection,
            clock=SessionClock(),
            audio_output=audio_output,
        )
        connection.addTrack(audio_output)

        @connection.on("track")
        def on_track(track: Any) -> None:
            if self._on_track is not None:
                self._on_track(client_id, track.kind)
            if track.kind == "video":
                coroutine = consume_video_track(
                    track,
                    client_id=client_id,
                    ingress=self._ingress,
                    clock=peer.clock,
                    emit=self._emit,
                )
            elif track.kind == "audio":
                coroutine = consume_audio_track(
                    track,
                    client_id=client_id,
                    ingress=self._ingress,
                    clock=peer.clock,
                    emit=self._emit,
                )
            else:
                return
            task = asyncio.create_task(
                coroutine,
                name=f"webrtc-{track.kind}-{client_id}",
            )
            peer.tasks.add(task)
            task.add_done_callback(peer.tasks.discard)

        @connection.on("connectionstatechange")
        async def on_connection_state_change() -> None:
            self._event("webrtc_connection_state", {
                "client_id": client_id,
                "state": connection.connectionState,
            })
            if connection.connectionState in {"failed", "closed"}:
                await self.close(client_id, expected=peer)

        async with self._lock:
            self._peers[client_id] = peer
        try:
            await connection.setRemoteDescription(
                RTCSessionDescription(sdp=str(sdp), type=str(sdp_type or "offer"))
            )
            answer = await connection.createAnswer()
            await connection.setLocalDescription(answer)
        except Exception:
            await self.close(client_id, expected=peer)
            raise
        self._event("webrtc_answer_created", {"client_id": client_id})
        return {
            "type": "webrtc_answer",
            "sdp": connection.localDescription.sdp,
            "sdp_type": connection.localDescription.type,
        }

    async def add_ice_candidate(self, client_id: str, value: Any) -> None:
        peer = self._peers.get(client_id)
        if peer is None:
            raise KeyError(f"WebRTC peer not found for {client_id}")
        if value in (None, ""):
            await peer.connection.addIceCandidate(None)
            return
        if not isinstance(value, dict):
            raise ValueError("candidate must be an object or null")
        candidate_sdp = str(value.get("candidate") or "")
        if not candidate_sdp:
            await peer.connection.addIceCandidate(None)
            return
        from aiortc.sdp import candidate_from_sdp

        candidate = candidate_from_sdp(
            candidate_sdp.removeprefix("candidate:")
        )
        candidate.sdpMid = value.get("sdpMid")
        candidate.sdpMLineIndex = value.get("sdpMLineIndex")
        await peer.connection.addIceCandidate(candidate)

    def has_outbound_audio(self, client_id: str) -> bool:
        peer = self._peers.get(client_id)
        return bool(
            peer is not None
            and peer.connection.connectionState in {"connecting", "connected"}
        )

    async def enqueue_audio(self, client_id: str, audio_base64: str) -> bool:
        peer = self._peers.get(client_id)
        if peer is None or not self.has_outbound_audio(client_id):
            return False
        await peer.audio_output.enqueue_wav_base64(audio_base64)
        return True

    def clear_audio(self, client_id: str) -> None:
        peer = self._peers.get(client_id)
        if peer is not None:
            peer.audio_output.clear()

    async def close(
        self,
        client_id: str,
        *,
        expected: PeerSession | None = None,
    ) -> None:
        async with self._lock:
            peer = self._peers.get(client_id)
            if peer is None or (expected is not None and peer is not expected):
                return
            self._peers.pop(client_id, None)
        for task in list(peer.tasks):
            task.cancel()
        if peer.tasks:
            await asyncio.gather(*peer.tasks, return_exceptions=True)
        peer.audio_output.stop()
        if peer.connection.connectionState != "closed":
            await peer.connection.close()
        self._event("webrtc_peer_closed", {"client_id": client_id})
        if self._on_close is not None:
            self._on_close(client_id)

    async def close_all(self) -> None:
        for client_id in list(self._peers):
            await self.close(client_id)

    def _event(self, name: str, payload: dict[str, Any]) -> None:
        if self._emit is not None:
            self._emit(name, payload)
