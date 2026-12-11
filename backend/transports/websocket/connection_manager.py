# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""WebSocket connection bookkeeping and wire decoding."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import WebSocketDisconnect


logger = logging.getLogger(__name__)


class WebSocketConnectionManager:
    def __init__(
        self,
        runtime: Any,
        *,
        send_timeout_sec: float = 5.0,
        close_timeout_sec: float = 5.0,
    ) -> None:
        self._runtime = runtime
        self._send_locks: dict[Any, asyncio.Lock] = {}
        self._send_timeout_sec = max(0.01, float(send_timeout_sec))
        self._close_timeout_sec = max(0.01, float(close_timeout_sec))
        self._retired_client_ids: set[str] = set()
        self._close_tasks: set[asyncio.Task[None]] = set()

    def connect(self, websocket: Any) -> str:
        self._runtime.clients.add(websocket)
        client_id = f"ws-{self._runtime.next_client_id}"
        self._runtime.next_client_id += 1
        self._runtime.client_ids[websocket] = client_id
        self._send_locks[websocket] = asyncio.Lock()
        return client_id

    def remove(self, websocket: Any) -> str:
        self._runtime.clients.discard(websocket)
        self._send_locks.pop(websocket, None)
        client_id = str(self._runtime.client_ids.pop(websocket, "") or "")
        self._retired_client_ids.discard(client_id)
        return client_id

    def is_retired(self, client_id: str) -> bool:
        return client_id in self._retired_client_ids

    def retire(self, websocket: Any, *, code: int, reason: str) -> None:
        """Fence a replaced connection immediately; close it off the ingress path."""
        client_id = self._runtime.client_ids.get(websocket, "")
        if not client_id or client_id in self._retired_client_ids:
            return
        self._retired_client_ids.add(client_id)
        # Stop broadcasts immediately, retaining the ID until disconnect cleanup.
        self._runtime.clients.discard(websocket)
        task = asyncio.create_task(
            self._close_retired(websocket, client_id, code=code, reason=reason),
            name=f"ws-close-retired-{client_id}",
        )
        self._close_tasks.add(task)
        task.add_done_callback(self._close_tasks.discard)

    async def _close_retired(
        self,
        websocket: Any,
        client_id: str,
        *,
        code: int,
        reason: str,
    ) -> None:
        try:
            async with asyncio.timeout(self._close_timeout_sec):
                await websocket.close(code=code, reason=reason)
        except Exception as exc:
            logger.warning(
                "Closing replaced connection %s failed: %s", client_id, type(exc).__name__
            )

    async def stop(self) -> None:
        tasks = tuple(self._close_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._close_tasks.clear()

    async def send_json(self, websocket: Any, payload: dict[str, Any]) -> bool:
        return await self.send_payload(websocket, payload)

    async def send_payload(
        self,
        websocket: Any,
        payload: dict[str, Any],
        *,
        encoded: str | None = None,
    ) -> bool:
        """Serialize all writes to one client, including local IPC writes."""

        lock = self._send_locks.setdefault(websocket, asyncio.Lock())
        try:
            # One budget covers both waiting for the writer and the wire write.
            async with asyncio.timeout(self._send_timeout_sec):
                async with lock:
                    sender = getattr(websocket, "send_payload", None)
                    if callable(sender):
                        await sender(payload)
                    else:
                        await websocket.send_text(
                            encoded
                            if encoded is not None
                            else json.dumps(payload, ensure_ascii=False)
                        )
        except Exception:
            return False
        return True

    async def receive(self, websocket: Any) -> dict[str, Any] | bytes | None:
        message = await websocket.receive()
        if message.get("type") == "websocket.disconnect":
            raise WebSocketDisconnect(code=int(message.get("code") or 1000))
        data = message.get("bytes")
        if data is not None:
            return bytes(data)
        text = message.get("text")
        if text is None:
            return None
        try:
            package = json.loads(text)
        except json.JSONDecodeError:
            await self.send_json(
                websocket,
                {"type": "error", "message": "invalid json"},
            )
            return None
        if not isinstance(package, dict):
            await self.send_json(
                websocket,
                {"type": "error", "message": "invalid package"},
            )
            return None
        return package
