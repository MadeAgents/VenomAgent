# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import os
from typing import Any

import httpx

from .face_identity_config import face_identity_url


class FaceIdentityClient:
    """HTTP provider adapter for the external FaceIdentity service."""
    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout_sec: float | None = None,
        max_faces: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or face_identity_url()).rstrip("/")
        self.timeout_sec = float(timeout_sec or os.environ.get("FACE_IDENTITY_TIMEOUT_SEC") or "2.5")
        self.max_faces = int(max_faces or os.environ.get("FACE_IDENTITY_MAX_FACES") or "5")
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.timeout_sec,
                transport=self._transport,
                base_url=self.base_url,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def health(self) -> dict[str, Any]:
        client = self._get_client()
        response = await client.get("/api/v1/health")
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}

    async def resolve_frame(
        self,
        image: bytes | str,
        *,
        session_id: str,
        source_ts: int,
        max_faces: int | None = None,
        return_face_image: bool = True,
    ) -> list[dict[str, Any]]:
        data = await self.resolve_frame_result(
            image,
            session_id=session_id,
            source_ts=source_ts,
            max_faces=max_faces,
            return_face_image=return_face_image,
        )
        faces = data.get("faces")
        return [face for face in faces or [] if isinstance(face, dict)]

    async def resolve_frame_result(
        self,
        image: bytes | str,
        *,
        session_id: str,
        source_ts: int,
        max_faces: int | None = None,
        return_face_image: bool = True,
    ) -> dict[str, Any]:
        payload = {
            "session_id": session_id,
            "source_ts": source_ts,
            "image": image if isinstance(image, str) else _jpeg_data_url(image),
            "max_faces": int(max_faces or self.max_faces),
            "return_face_image": return_face_image,
        }
        client = self._get_client()
        response = await client.post("/api/v1/frames/resolve", json=payload)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}

    async def list_identities(self) -> list[dict[str, Any]]:
        client = self._get_client()
        response = await client.get("/api/v1/identities")
        response.raise_for_status()
        data = response.json()
        identities = data.get("identities") if isinstance(data, dict) else []
        return [identity for identity in identities if isinstance(identity, dict)]

    async def register_identity(
        self,
        *,
        session_id: str,
        track_id: int,
        display_name: str,
        person_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": session_id,
            "track_id": track_id,
            "display_name": display_name,
        }
        if person_id:
            payload["person_id"] = person_id
        client = self._get_client()
        response = await client.post("/api/v1/identities/register", json=payload)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}


def _jpeg_data_url(image: bytes) -> str:
    encoded = base64.b64encode(image).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
