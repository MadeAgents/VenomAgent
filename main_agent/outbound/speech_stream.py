# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""A bounded text stream owned by one playback generation."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any


class SpeechStreamClosed(asyncio.CancelledError):
    """The reply was interrupted; queued producer work must stop too."""


class SentenceBuffer:
    def __init__(self) -> None:
        self.text = ""
        self.first = True

    def feed(self, text: str) -> None:
        self.text += text

    def pop_ready(self, *, soft: bool = False, final: bool = False) -> str:
        boundary = 0
        minimum = 8 if self.first else 20
        for index, char in enumerate(self.text):
            if char in "。！？!?；;\n":
                boundary = index + 1
                break
            if char == "." and index and not self.text[index - 1].isdigit() and index + 1 < len(self.text) and self.text[index + 1].isspace():
                boundary = index + 1
                break
            if char in "，," and index + 1 >= minimum:
                boundary = index + 1
                break
        if not boundary and (soft or len(self.text) >= 48):
            candidates = [m.end() for m in re.finditer(r"[，,\s]", self.text[:48]) if m.end() >= minimum]
            if candidates:
                boundary = candidates[-1]
            elif len(self.text) >= 48 and all("\u3400" <= c <= "\u9fff" for c in self.text[44:48]):
                boundary = 48
        if not boundary and final:
            boundary = len(self.text)
        if not boundary:
            return ""
        sentence, self.text = self.text[:boundary].strip(), self.text[boundary:]
        if sentence:
            self.first = False
        return sentence


class SpeechStream:
    def __init__(self, owner: Any, speech_id: str, generation: int, started_at: float, on_text: Any = None) -> None:
        self.owner = owner
        self.speech_id = speech_id
        self.generation = generation
        self.started_at = started_at
        self.on_text = on_text
        self.text = ""
        self.submitted_text = ""
        self.queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=32)
        self.task: asyncio.Task[None] | None = None
        self.finished = False
        self.completed = False
        self._last_preview = 0.0

    @property
    def current(self) -> bool:
        return self.owner._stream_session is self and self.owner._playback_generation == self.generation

    async def _put(self, item: str | None) -> None:
        if not self.current or self.task is None or self.task.done():
            raise SpeechStreamClosed("speech stream no longer owns playback")
        pending = asyncio.create_task(self.queue.put(item))
        try:
            await asyncio.wait({pending, self.task}, return_when=asyncio.FIRST_COMPLETED)
            ended_normally = item is None and pending.done() and self.completed and self.owner._playback_generation == self.generation
            if not ended_normally and (not pending.done() or not self.current or self.task.done()):
                raise SpeechStreamClosed("speech playback stopped while text was queued")
            await pending
        finally:
            if not pending.done():
                pending.cancel()
                try:
                    await pending
                except asyncio.CancelledError:
                    pass

    async def append(self, text: str) -> None:
        if self.finished:
            raise SpeechStreamClosed("speech input is already finished")
        self.text += text
        if self.on_text is not None:
            self.on_text(self.text)
        await self._put(text)
        if self.current and time.perf_counter() - self._last_preview >= 0.05:
            self._last_preview = time.perf_counter()
            self.owner._observer.emit("output", "dialogue_delta", {
                "task_id": self.speech_id, "text": self.text,
            })

    async def finish(self) -> None:
        if not self.finished:
            await self._put(None)
            self.finished = True
            if self.current:
                self.owner._observer.emit("output", "dialogue_delta", {"task_id": self.speech_id, "text": self.text})

    async def abort(self, reason: str) -> None:
        if self.current:
            await self.owner.interrupt(reason)
