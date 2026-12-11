# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from main_agent.contracts import AudioBufferRef


AsrSignalKind = Literal[
    "speech_start",
    "speech_partial",
    "speech_stopped",
    "speech_aborted",
    "speech_final",
    "audio",
]


@dataclass(frozen=True)
class AsrSignal:
    kind: AsrSignalKind
    session_id: str
    timestamp_ms: int
    start_timestamp_ms: int = 0
    end_timestamp_ms: int = 0
    text: str = ""
    audio: AudioBufferRef | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AsrDeliveryReceipt:
    accepted: bool = False
    terminal_delivered: bool = False
    reason: str = ""
    fault: bool = False
