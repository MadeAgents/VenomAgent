# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterable, Literal, Protocol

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
    """Input stream exposed to MainAgent by backend composition."""

    def events(self) -> AsyncIterator[CaptureEvent]:
        ...

    def close(self) -> None:
        ...

    def snapshot(self) -> dict[str, Any]:
        ...



BrainInputTrigger = Literal[
    "frame",
    "speech_start",
    "speech_partial",
    "speech_stopped",
    "speech_aborted",
    "speech_final",
    "text",
    "audio",
    "manual",
]


class AudioBufferRef:
    """Immutable, zero-copy view over one or more PCM capture chunks.

    Perception and Brain pass this object by reference. Consumers that require
    one contiguous byte string may call :meth:`to_bytes` explicitly at their
    own protocol boundary.
    """

    __slots__ = (
        "_chunks",
        "sample_rate",
        "channels",
        "sample_width",
        "start_timestamp_ms",
        "end_timestamp_ms",
    )

    def __init__(
        self,
        chunks: Iterable[bytes | bytearray | memoryview],
        *,
        sample_rate: int = 16_000,
        channels: int = 1,
        sample_width: int = 2,
        start_timestamp_ms: int = 0,
        end_timestamp_ms: int = 0,
    ) -> None:
        self._chunks = tuple(_readonly_view(chunk) for chunk in chunks if len(chunk))
        self.sample_rate = max(1, int(sample_rate))
        self.channels = max(1, int(channels))
        self.sample_width = max(1, int(sample_width))
        self.start_timestamp_ms = int(start_timestamp_ms or 0)
        self.end_timestamp_ms = int(end_timestamp_ms or self.start_timestamp_ms)

    @property
    def chunks(self) -> tuple[memoryview, ...]:
        return self._chunks

    @property
    def byte_length(self) -> int:
        return sum(view.nbytes for view in self._chunks)

    @property
    def duration_ms(self) -> int:
        bytes_per_second = self.sample_rate * self.channels * self.sample_width
        return int(self.byte_length * 1000 / bytes_per_second) if bytes_per_second else 0

    def to_bytes(self) -> bytes:
        if not self._chunks:
            return b""
        if len(self._chunks) == 1:
            view = self._chunks[0]
            if isinstance(view.obj, bytes) and view.nbytes == len(view.obj):
                return view.obj
            return view.tobytes()
        return b"".join(self._chunks)

    def __bool__(self) -> bool:
        return bool(self._chunks)

    def __len__(self) -> int:
        return self.byte_length

    def __repr__(self) -> str:
        return (
            "AudioBufferRef("
            f"chunks={len(self._chunks)}, bytes={self.byte_length}, "
            f"sample_rate={self.sample_rate}, "
            f"range={self.start_timestamp_ms}-{self.end_timestamp_ms})"
        )


@dataclass(frozen=True)
class MediaValue:
    """A typed text, image, or audio value carried by :class:`BrainInput`."""

    id: str
    timestamp_ms: int
    value: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BrainInput:
    """Stable perception-plane output consumed by the Brain runtime.

    The three modality fields are always present. A modality that did not
    contribute new data is represented by ``None`` rather than a repeated old
    value.
    """

    input_id: str
    session_id: str
    embodiment_id: str
    timestamp_ms: int
    trigger: BrainInputTrigger
    text: MediaValue | None
    image: MediaValue | None
    audio: MediaValue | None
    state: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    version: int = 1
    # Framework-owned, bounded original evidence. Never a tool-model argument.
    # Kept separately from metadata so telemetry does not duplicate image bytes.
    source_snapshots: tuple[Any, ...] = ()


def _readonly_view(value: bytes | bytearray | memoryview) -> memoryview:
    view = value if isinstance(value, memoryview) else memoryview(value)
    if not view.readonly:
        view = memoryview(bytes(view))
    return view.cast("B") if view.format != "B" else view
