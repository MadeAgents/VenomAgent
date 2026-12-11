# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Unix-domain-socket transport for a co-located venom-adapter."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from backend.protocol.local_ipc import encode_audio_downlink


_FRAME_JSON = 0x01
_FRAME_BINARY = 0x02
_MAX_FRAME_BYTES = 32 * 1024 * 1024


class LocalIpcConnection:
    """Small WebSocket-compatible facade used by backend application code."""

    transport_name = "local_ipc"

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._write_lock = asyncio.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed or self._writer.is_closing()

    async def receive_package(self) -> dict[str, Any] | bytes | None:
        header = await self._reader.readexactly(4)
        frame_size = int.from_bytes(header, "big")
        if frame_size < 1 or frame_size > _MAX_FRAME_BYTES:
            raise ConnectionError(f"invalid local IPC frame size: {frame_size}")
        frame = await self._reader.readexactly(frame_size)
        frame_type, payload = frame[0], frame[1:]
        if frame_type == _FRAME_BINARY:
            return payload
        if frame_type != _FRAME_JSON:
            raise ConnectionError(f"unsupported local IPC frame type: {frame_type}")
        try:
            package = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            await self.send_text(json.dumps({"type": "error", "message": "invalid json"}))
            return None
        if not isinstance(package, dict):
            await self.send_text(json.dumps({"type": "error", "message": "invalid package"}))
            return None
        return package

    async def receive_text(self) -> str:
        """WebSocket-compatible text receive used by the SDK session router."""

        package = await self.receive_package()
        if not isinstance(package, dict):
            raise ConnectionError("SDK local IPC channel accepts JSON packages only")
        return json.dumps(package, ensure_ascii=False)

    async def send_text(self, encoded: str) -> None:
        await self._send_frame(_FRAME_JSON, encoded.encode("utf-8"))

    async def send_payload(self, payload: dict[str, Any]) -> None:
        """Use a raw WAV packet for Agent audio; keep controls as JSON."""

        audio_payload = payload
        if payload.get("type") == "media_packet":
            streams = payload.get("streams")
            streams = streams if isinstance(streams, list) else []
            stream = next(
                (
                    item
                    for item in streams
                    if isinstance(item, dict) and item.get("kind") == "audio"
                ),
                None,
            )
            if stream is not None:
                audio_payload = {
                    "type": "audio_chunk",
                    "audio_base64": stream.get("data"),
                    "task_id": stream.get("task_id"),
                    "index": stream.get("index", 0),
                    "text": stream.get("text", ""),
                }
        if audio_payload.get("type") == "audio_chunk":
            encoded_audio = str(
                audio_payload.get("audio_base64")
                or audio_payload.get("audio_b64")
                or audio_payload.get("audio")
                or ""
            )
            if encoded_audio:
                try:
                    wav_bytes = base64.b64decode(encoded_audio, validate=True)
                except (ValueError, TypeError):
                    wav_bytes = b""
                if wav_bytes:
                    metadata = {
                        key: value
                        for key, value in audio_payload.items()
                        if key not in {"audio_base64", "audio_b64", "audio"}
                    }
                    await self._send_frame(
                        _FRAME_BINARY,
                        encode_audio_downlink(metadata, wav_bytes),
                    )
                    return
        await self.send_text(json.dumps(payload, ensure_ascii=False))

    async def _send_frame(self, frame_type: int, payload: bytes) -> None:
        if self.closed:
            raise ConnectionError("local IPC connection is closed")
        body = bytes((frame_type,)) + payload
        if len(body) > _MAX_FRAME_BYTES:
            raise ValueError(f"local IPC frame too large: {len(body)}")
        async with self._write_lock:
            self._writer.write(len(body).to_bytes(4, "big") + body)
            await self._writer.drain()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        del code, reason
        if self._closed:
            return
        self._closed = True
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except (ConnectionError, OSError):
            pass


class LocalIpcServer:
    def __init__(
        self,
        path: str,
        handler: Callable[[LocalIpcConnection], Awaitable[None]],
    ) -> None:
        self.path = Path(path)
        self._handler = handler
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[LocalIpcConnection] = set()

    async def start(self) -> bool:
        if os.name == "nt":
            print("[local_ipc] unavailable on Windows; WSS fallback remains active", flush=True)
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._remove_stale_socket()
        self._server = await asyncio.start_unix_server(self._accept, path=str(self.path))
        os.chmod(self.path, 0o600)
        print(f"[local_ipc] listening unix://{self.path}", flush=True)
        return True

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for connection in list(self._connections):
            await connection.close(code=1001, reason="server shutdown")
        self._connections.clear()
        self._remove_stale_socket()

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connection = LocalIpcConnection(reader, writer)
        self._connections.add(connection)
        try:
            await self._handler(connection)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            self._connections.discard(connection)
            await connection.close()

    def _remove_stale_socket(self) -> None:
        try:
            mode = self.path.lstat().st_mode
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(mode):
            raise RuntimeError(f"refusing to replace non-socket local IPC path: {self.path}")
        self.path.unlink()
