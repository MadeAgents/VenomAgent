# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from utils.observer import NoOpTraceObserver


class DeviceOutputPort:
    """Session-scoped device output observed and routed by the backend."""

    def __init__(self, *, observer: Any | None = None) -> None:
        self._observer = observer or NoOpTraceObserver()
        self._text_count = 0
        self._audio_count = 0
        self._last_logged_audio_sentence: tuple[str, Any] | None = None

    def set_observer(self, observer: Any | None) -> None:
        self._observer = observer or NoOpTraceObserver()
        self._last_logged_audio_sentence = None

    async def send_text(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        self._text_count += 1
        self._observer.emit(
            "output",
            "dialogue_text",
            {"text": str(text), **dict(metadata or {})},
        )

    async def send_audio(self, audio_b64: str, metadata: dict[str, Any]) -> None:
        self._audio_count += 1
        audio_b64 = str(audio_b64)
        text = str((metadata or {}).get("text") or "")
        observer_name = type(self._observer).__name__
        sentence_key = (str(metadata.get("task_id") or ""), metadata.get("sentence_index", text))
        if not metadata.get("streaming") or sentence_key != self._last_logged_audio_sentence:
            self._last_logged_audio_sentence = sentence_key
            print(
                f"[output_port] audio_chunk b64_len={len(audio_b64)} "
                f"observer={observer_name} task_id={sentence_key[0]} "
                f"sentence={metadata.get('sentence_index', '-')} text={text[:40]!r}",
                flush=True,
            )
        self._observer.emit(
            "output",
            "audio_chunk",
            {"audio_b64": audio_b64, **dict(metadata)},
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "kind": "device",
            "text_count": self._text_count,
            "audio_count": self._audio_count,
        }
