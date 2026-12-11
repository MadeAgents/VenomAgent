# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Preserve lexical boundaries when forwarding incremental speech text."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator


class SpeechTextBuffer:
    def __init__(self) -> None:
        self.text = ""

    def feed(self, text: str) -> None:
        self.text += text

    def pop_ready(self, *, final: bool = False) -> str:
        if final:
            result, self.text = self.text, ""
            return result
        # Keep the trailing Latin word/number, including internal decimal
        # points, apostrophes and hyphens. Chinese text can pass immediately.
        match = re.search(r"[A-Za-z0-9][A-Za-z0-9.'’_+%:/\-]*$", self.text)
        boundary = match.start() if match else len(self.text)
        result, self.text = self.text[:boundary], self.text[boundary:]
        return result


async def coalesce_speech_text(
    texts: AsyncIterator[str], *, interval: float = 0.0,
) -> AsyncIterator[str]:
    """Release complete lexical fragments without cutting Latin words.

    The default adds no timer delay. Optional batching waits at most interval
    once a complete word is available. An unfinished
    word waits for its boundary or input completion, never for a timer alone.
    """
    buffer = SpeechTextBuffer()
    ready = ""
    last_sent = float("-inf")
    pending = None
    try:
        pending = asyncio.create_task(anext(texts, None))
        while True:
            timeout = max(0.0, last_sent + interval - time.monotonic()) if ready else None
            done, _ = await asyncio.wait({pending}, timeout=timeout)
            if not done:
                result, ready = ready, ""
                last_sent = time.monotonic()
                yield result
                continue
            delta = pending.result()
            if delta is None:
                result = ready + buffer.pop_ready(final=True)
                if result:
                    yield result
                return
            buffer.feed(delta)
            ready += buffer.pop_ready()
            if ready and (
                time.monotonic() - last_sent >= interval
                or not re.search(r"[A-Za-z0-9]", ready)
                or len(ready) >= 64
            ):
                result, ready = ready, ""
                last_sent = time.monotonic()
                yield result
            pending = asyncio.create_task(anext(texts, None))
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        close = getattr(texts, "aclose", None)
        if close is not None:
            await close()
