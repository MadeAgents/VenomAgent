# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Whole-utterance state; audio-piece receipts do not own the speaking flag."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from main_agent.runtime.content.state import RuntimeState


class RuntimeOutputState:
    """Read the shared output state at the audio and input arbitration boundaries."""

    def __init__(self, state: RuntimeState, *, audio_enabled: Callable[[], bool] = lambda: True) -> None:
        self._state = state
        self.audio_enabled = audio_enabled
        self.queued_audio: Callable[[], bool] = lambda: False

    @property
    def speaking_busy(self) -> bool:
        snapshot = self._state.snapshot()
        return snapshot.agent_speaking or self.queued_audio() or (self.audio_enabled()
            and snapshot.agent_output_status in {"generating", "playing", "tail"})

    @property
    def muted(self) -> bool:
        return self._state.snapshot().output_muted

    def is_busy(self) -> bool:
        return self.speaking_busy or self._state.snapshot().user_speaking


class RuntimeSpeechState:
    def __init__(self, state: RuntimeState, *, owner: Callable[[], str], changed: Callable[[], None]) -> None:
        self.state, self._owner, self._changed = state, owner, changed
        self._speech_id = ""
        self._playback_id = ""
        self._turn_id = ""
        self.origin = ""
        self._generation = 0
        self._full_text = False
        self._sentences: dict[int, str] = {}
        self._pending_text: str | None = None
        self._pending_turn = ""
        self._call_id = ""
        self._pending_call_id = ""
        self._play_until = 0.0
        self._audio_chunks: set[int] = set()
        self._idle = asyncio.Event()
        self._idle.set()
        self._finish_handle: asyncio.TimerHandle | None = None
        self.finish_delay_sec = 0.5

    @property
    def managed(self) -> bool:
        return bool(self._speech_id or self._pending_text is not None)

    def note_playback(self, speaking: bool, *, text: str = "", speech_id: str = "") -> None:
        """Track unmanaged playback receipts and reject a superseded audio stop."""
        if speaking:
            self._playback_id = speech_id
        elif speech_id and self._playback_id and speech_id != self._playback_id:
            return
        else:
            self._playback_id = ""
        self.state.set_agent_speaking(speaking, text=text)

    @property
    def delivery_reference(self) -> tuple[str, str]:
        return (self._pending_turn or self._turn_id,
                "text:" + self._pending_turn if self._pending_turn else self._speech_id)

    def _cancel_finish(self) -> None:
        if self._finish_handle is not None:
            self._finish_handle.cancel()
            self._finish_handle = None

    def _finish(self, status: str) -> None:
        self._cancel_finish()
        self._generation += 1
        self._pending_text = None
        self.state.finish_agent_output(status, int(time.time() * 1000))
        self._changed()
        self._idle.set()

    async def wait_finished(self) -> None:
        await self._idle.wait()

    def note_speak(self, text: str, turn_id: str, call_id: str = "") -> None:
        text = str(text or "").strip()
        if not text:
            return
        if self.state.snapshot().output_muted:
            return
        self.origin = "interaction"
        if self._speech_id and self._turn_id == turn_id and (not call_id or self._call_id == call_id) and self.state.snapshot().agent_output_status in {"generating", "playing", "tail"}:
            self._idle.clear()
            self._full_text = True
            self.state.note_agent_output(text=text, status=self.state.snapshot().agent_output_status)
        else:
            if self.state.snapshot().current_agent_text:
                self._finish("interrupted")
            self._idle.clear()
            self._pending_text, self._pending_turn = text, turn_id
            self._pending_call_id = call_id
            self._play_until = 0.0
            self.state.note_agent_output(text=text, status="submitted")

    def note_delta(self, speech_id: str, text: str) -> None:
        if speech_id != self._speech_id:
            return
        snapshot = self.state.snapshot()
        if snapshot.agent_output_status not in {"generating", "playing"}:
            return
        self._full_text = True
        self.state.note_agent_output(text=snapshot.current_agent_text + text, status=snapshot.agent_output_status)

    def _tail(self) -> None:
        self._cancel_finish()
        generation = self._generation
        snapshot = self.state.snapshot()
        remaining = max(0.0, self._play_until - time.monotonic())
        self.state.note_agent_output(text=snapshot.current_agent_text,
                                     status="playing" if remaining else "tail")
        self._changed()
        def finish() -> None:
            if generation == self._generation:
                if remaining:
                    self._tail()
                else:
                    self._finish("finished")
        self._finish_handle = asyncio.get_running_loop().call_later(remaining or self.finish_delay_sec, finish)

    def note_event(self, kind: str, payload: dict[str, Any]) -> None:
        if kind in {"requested", "started"}:
            self.origin = str(payload.get("origin") or self.origin)
        if kind == "requested":
            call_id = str(payload.get("call_id") or "")
            if ((not self._pending_text and not self.state.snapshot().current_agent_text)
                    or (call_id and call_id not in {self._call_id, self._pending_call_id})):
                self.note_speak(str(payload.get("text") or ""),
                                str(payload.get("turn_id") or self._owner()),
                                call_id)
        elif kind == "started":
            if self.state.snapshot().current_agent_text and self._pending_text is None:
                self._finish("interrupted")
            self._cancel_finish()
            self._generation += 1
            self._idle.clear()
            self._speech_id = str(payload.get("speech_id") or "")
            self._turn_id = str(payload.get("turn_id") or self._pending_turn or self._owner())
            self._call_id = str(payload.get("call_id") or self._pending_call_id)
            text = str(payload.get("text") or self._pending_text or "")
            self._pending_text, self._pending_turn = None, ""
            self._pending_call_id = ""
            self._play_until = 0.0
            self._audio_chunks.clear()
            self._full_text = bool(text)
            self._sentences.clear()
            self.state.note_agent_output(text=text, status="generating", speaking=True)
            self._changed()
        elif kind == "chunk":
            if str(payload.get("task_id") or payload.get("speech_id") or "") != self._speech_id:
                return
            if self.state.snapshot().agent_output_status not in {"generating", "playing"}:
                return
            index = int(payload.get("index") or 0)
            if index not in self._audio_chunks:
                self._audio_chunks.add(index)
                if payload.get("playback") == "cloud":
                    duration = max(0.0, float(payload.get("audio_duration_ms") or 0)) / 1000
                    self._play_until = max(time.monotonic(), self._play_until) + duration
            text = self.state.snapshot().current_agent_text
            if not self._full_text:
                self._sentences[int(payload.get("sentence_index") or 0)] = str(payload.get("text") or "")
                text = "".join(self._sentences[index] for index in sorted(self._sentences))
            first = self.state.snapshot().agent_output_status == "generating"
            self.state.note_agent_output(text=text, status="playing", speaking=True)
            if first:
                self._changed()
        elif kind == "completed":
            if (str(payload.get("speech_id") or "") == self._speech_id
                    and self._pending_text is None
                    and self.state.snapshot().agent_output_status in {"generating", "playing", "tail"}):
                self._tail()
        elif kind == "text_completed":
            self.note_speak_result("completed", str(payload.get("call_id") or ""))
        elif kind in {"interrupted", "failed", "timeout", "suppressed_muted"}:
            speech_id = str(payload.get("speech_id") or "")
            call_id = str(payload.get("call_id") or "")
            if call_id and call_id not in {self._call_id, self._pending_call_id}:
                return
            if not speech_id or speech_id == self._speech_id:
                self._finish("failed" if kind in {"failed", "timeout"} else "interrupted")

    def note_speak_result(self, status: str, call_id: str = "") -> None:
        if call_id and call_id not in {self._call_id, self._pending_call_id}:
            return
        if status != "completed":
            self._finish("failed")
        elif self._pending_text is not None:
            # Text-only output has no TTS lifecycle. A later started event
            # cancels this fallback before synthesis begins.
            self._tail()

    def close(self) -> None:
        if self.state.snapshot().current_agent_text or self.state.snapshot().agent_speaking:
            self._finish("interrupted")
        else:
            self._cancel_finish()


class RuntimeSpeechOutput:
    """Expose streamed model text to Runtime before submitting it to TTS."""
    def __init__(self, output: Any, speech: RuntimeSpeechState) -> None:
        self._output, self._speech = output, speech

    def __getattr__(self, name: str) -> Any:
        return getattr(self._output, name)

    async def begin_speech_stream(self, **kwargs: Any) -> Any:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            return None
        turn_id = self._speech._owner()
        snapshot = self._speech.state.snapshot()
        if (not getattr(self._output, "is_muted", lambda: False)()
                and getattr(self._output, "use_tts", True)
                and (snapshot.agent_speaking or snapshot.agent_output_status in {"generating", "playing", "tail"})):
            await self._output.interrupt("superseded_by_speak")
        stream = await self._output.begin_speech_stream(**kwargs)
        if stream is not None and turn_id and turn_id != self._speech._owner():
            await stream.abort("stale_turn")
            return None
        return RuntimeSpeechStream(stream, self._speech, turn_id) if stream is not None else None


class RuntimeSpeechStream:
    def __init__(self, stream: Any, speech: RuntimeSpeechState, turn_id: str = "") -> None:
        self._stream, self._speech = stream, speech
        self._turn_id = turn_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    async def append(self, text: str) -> None:
        self._check_current()
        if self._stream.current and not self._stream.finished:
            self._speech.note_delta(self._stream.speech_id, text)
        await self._stream.append(text)

    def _check_current(self) -> None:
        current = asyncio.current_task()
        if (current is not None and current.cancelling()
                or self._turn_id and self._turn_id != self._speech._owner()):
            raise asyncio.CancelledError

    async def finish(self) -> None:
        self._check_current()
        await self._stream.finish()
