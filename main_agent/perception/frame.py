# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import hashlib
from copy import deepcopy
from io import BytesIO
import time
from typing import Any

import numpy as np


class ImageFrameRef:
    """Lazy image reference that caches only required representation changes."""

    __slots__ = (
        "session_id",
        "source_id",
        "timestamp_ms",
        "metadata",
        "received_monotonic", "search_epoch", "search_sequence",
        "_encoding",
        "_data",
        "_jpeg",
        "_jpeg_data_url",
        "_array",
        "_image_size", "_image_uuid",
    )

    def __init__(
        self,
        *,
        session_id: str,
        source_id: str,
        timestamp_ms: int,
        encoding: str,
        data: Any,
        metadata: dict[str, Any] | None = None,
        received_monotonic: float | None = None,
    ) -> None:
        self.session_id = session_id or "default"
        self.source_id = source_id
        self.timestamp_ms = int(timestamp_ms or 0)
        self.metadata = deepcopy(metadata or {})
        self.received_monotonic = time.perf_counter() if received_monotonic is None else received_monotonic
        self.search_epoch = 0
        self.search_sequence = 0
        self._encoding = str(encoding or "").lower()
        if isinstance(data, np.ndarray):
            data = data.copy()
        elif isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        self._data = data
        self._jpeg: bytes | None = data if self._encoding in {"jpeg", "jpg"} and isinstance(data, bytes) else None
        self._jpeg_data_url: str | None = None
        self._array: np.ndarray | None = data if isinstance(data, np.ndarray) else None
        self._image_size: list[int] | None = None
        self._image_uuid: str | None = None

    def prepare_visual(self) -> bytes | None:
        """Prepare byte representations before Face can return an event."""
        jpeg = self.jpeg_bytes()
        if jpeg:
            self.jpeg_data_url()
            self.image_size()
            self.image_uuid()
        return jpeg

    def image_uuid(self) -> str:
        if self._image_uuid is None:
            url = self.jpeg_data_url()
            self._image_uuid = "sha256:" + hashlib.sha256(url.encode("ascii")).hexdigest() if url else ""
        return self._image_uuid

    def jpeg_bytes(self) -> bytes | None:
        if self._jpeg is not None:
            return self._jpeg
        if self._encoding in {"jpeg", "jpg"} and isinstance(self._data, (bytearray, memoryview)):
            self._jpeg = bytes(self._data)
            return self._jpeg
        image = self.ndarray()
        if image is None:
            return None
        try:
            import cv2

            ok, encoded = cv2.imencode(".jpg", image)
        except Exception:
            return None
        if not ok:
            return None
        self._jpeg = encoded.tobytes()
        return self._jpeg

    def jpeg_data_url(self) -> str:
        if self._jpeg_data_url is not None:
            return self._jpeg_data_url
        jpeg = self.jpeg_bytes()
        if not jpeg:
            return ""
        self._jpeg_data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        return self._jpeg_data_url

    def ndarray(self) -> np.ndarray | None:
        if self._array is not None:
            return self._array
        jpeg = self._jpeg
        if jpeg is None and self._encoding in {"jpeg", "jpg"} and isinstance(
            self._data, (bytes, bytearray, memoryview)
        ):
            jpeg = self._data if isinstance(self._data, bytes) else bytes(self._data)
        if not jpeg:
            return None
        try:
            import cv2

            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None
        self._array = decoded
        return decoded

    def image_size(self) -> list[int]:
        """Read JPEG dimensions without decoding pixels on the event loop."""
        if self._image_size is not None:
            return list(self._image_size)
        if self._array is not None and self._array.ndim >= 2:
            self._image_size = [int(self._array.shape[1]), int(self._array.shape[0])]
            return list(self._image_size)
        jpeg = self.jpeg_bytes()
        if not jpeg:
            return []
        try:
            from PIL import Image

            with Image.open(BytesIO(jpeg)) as image:
                self._image_size = list(image.size)
                return list(self._image_size)
        except Exception:
            return []


def frame_ref_from_capture(
    payload: Any,
    *,
    session_id: str,
    source_id: str,
    timestamp_ms: int,
    metadata: dict[str, Any] | None = None,
) -> ImageFrameRef | None:
    if isinstance(payload, dict):
        data = payload.get("data")
        encoding = str(payload.get("encoding") or "")
    else:
        data = payload
        encoding = "ndarray_bgr" if isinstance(payload, np.ndarray) else ""
    if data is None:
        return None
    return ImageFrameRef(
        session_id=session_id,
        source_id=source_id,
        timestamp_ms=timestamp_ms,
        encoding=encoding,
        data=data,
        metadata=metadata,
        received_monotonic=payload.get("received_monotonic") if isinstance(payload, dict) else None,
    )
