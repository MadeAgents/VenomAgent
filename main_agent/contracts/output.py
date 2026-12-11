# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Protocol


class OutputPort(Protocol):
    """Output channel supplied to MainAgent by backend composition."""

    async def send_text(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        ...

    async def send_audio(self, audio_b64: str, metadata: dict[str, Any]) -> None:
        ...

    def snapshot(self) -> dict[str, Any]:
        ...


SPEECH_PREFIXES = ("<APN>", "<INT>")


def split_speech_text(value: object) -> tuple[str, bool]:
    text = str(value or "").strip()
    for prefix in SPEECH_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix):].strip(), prefix == "<APN>"
    return text, False
