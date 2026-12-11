# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Early speech dispatch for one native speak call anywhere in a round."""

from __future__ import annotations

from typing import Any

from main_agent.tools import ToolResult
from main_agent.contracts.output import SPEECH_PREFIXES, split_speech_text


class StreamingReply:
    def __init__(self, audio: Any, *, started_at: float, echo: Any, before_start: Any = None, on_started: Any = None) -> None:
        self.audio = audio
        self.started_at = started_at
        self.echo = echo
        self.before_start = before_start
        self.on_started = on_started
        self.session: Any | None = None
        self.suppressed = False
        self._prefix = ""
        self._prefix_resolved = False
        self._append_only = False

    async def append(self, text: str) -> None:
        if self.suppressed or self._append_only:
            return
        if not self._prefix_resolved:
            self._prefix += text
            candidate = self._prefix.lstrip()
            if not candidate or any(prefix.startswith(candidate) for prefix in SPEECH_PREFIXES):
                if candidate not in SPEECH_PREFIXES:
                    return
            self._prefix_resolved = True
            self._append_only = candidate.startswith("<APN>")
            if self._append_only:
                return  # The validated full call is submitted to the audio queue.
            text = candidate[len("<INT>"):].lstrip() if candidate.startswith("<INT>") else candidate
            if not text:
                return
        if not text or (self.session is None and not text.strip()):
            return
        if self.session is None:
            if self.audio.is_muted():
                self.suppressed = True
                return
            if self.before_start is not None:
                await self.before_start("user_barge_in")
            self.session = await self.audio.begin_speech_stream(
                origin="interaction", started_at=self.started_at, on_text=self.echo.note_output,
            )
            if self.session is None:
                self.suppressed = True
                return
            if self.on_started is not None:
                self.on_started()
        await self.session.append(text)

    async def finish(self, response: Any) -> dict[str, ToolResult]:
        if self.session is None:
            return {}
        speech_id = response.raw.get("stream_metrics", {}).get("streamed_speech_call_id")
        call = next((call for call in response.tool_calls
                     if call.name == "speak" and (not speech_id or call.id == speech_id)), None)
        if call is None or split_speech_text(call.arguments.get("text"))[0] != self.session.text.strip():
            raise ValueError("Streamed speech differs from the validated speak call")
        await self.session.finish()
        return {call.id: ToolResult(call.id, "completed", self.session.text.strip())}

    async def abort(self, reason: str) -> str:
        if self.session is None:
            return ""
        await self.session.abort(reason)
        return self.session.submitted_text
