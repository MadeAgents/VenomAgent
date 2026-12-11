# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal, Protocol


CaptureKind = Literal["image", "audio", "text", "control"]


@dataclass(frozen=True)
class CaptureEvent:
    """Transport-neutral sample emitted by an input capture port."""

    sdk_id: str
    session_id: str
    sequence: int
    timestamp_ms: int
    type: CaptureKind
    payload: Any
    state: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    version: int = 1


class CapturePort(Protocol):
    """Local media stream consumed by the device protocol client."""

    def events(self) -> AsyncIterator[CaptureEvent]:
        ...

    def close(self) -> None:
        ...

    def snapshot(self) -> dict[str, Any]:
        ...
