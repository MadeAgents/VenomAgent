# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import os
import re
import time
import traceback
from contextlib import aclosing, suppress
from collections import deque
from typing import Any


from main_agent.contracts.output import split_speech_text
from utils.observer import emit_event
from utils.observer import NoOpTraceObserver, TraceObserver
from utils.media_encoding import pcm_to_wav
from .speech_stream import SentenceBuffer, SpeechStream

# Split on Chinese/English sentence-end punctuation and clause boundaries.
# Keep the delimiter with the preceding chunk so prosody stays natural.
_SPLIT_RE = re.compile(r"(.*?[。！？!?；;\n])", re.DOTALL)
_SOFT_RE = re.compile(r"[，,]")


def _split_sentences(text: str) -> list[str]:
    """Split ``text`` into TTS sentences.

    Returns a list of non-empty stripped strings. Fragments shorter than 2
    characters are merged into the previous one to avoid throwaway requests.
    """
    if not text or not text.strip():
        return []
    parts = [p for p in _SPLIT_RE.findall(text) if p and p.strip()]
    leftover = _SPLIT_RE.sub("", text).strip()
    if leftover:
        parts.append(leftover)
    if len(parts) == 1 and len(parts[0]) > 40:
        comma_split = [s for s in _SOFT_RE.split(parts[0]) if s and s.strip()]
        if len(comma_split) > 1:
            parts = comma_split
    merged: list[str] = []
    for raw in parts:
        s = raw.strip()
        if not s:
            continue
        if merged and len(s) < 2:
            merged[-1] = merged[-1] + s
        else:
            merged.append(s)
    return merged


def _short_hash(text: str) -> str:
    return hashlib.sha1(str(text or "").encode("utf-8", errors="ignore")).hexdigest()[:12]






class AgentAudioOutput:
    """Thin output boundary for agent speech side effects.

    Voice arbitration lives in the runtime's OutputState (event-driven).
    This class:
      - publishes agent_speech_started/finished events back into the runtime
        so OutputState reflects the agent's own speech (only when TTS is
        wired, so speaking_busy has a real lifecycle)
      - synthesizes text via the injected TTS and emits audio_chunk events
      - bridges observer events and best-effort playback interruption.
    """

    def __init__(
        self,
        *,
        observer: TraceObserver | None = None,
        tts: Any | None = None,
        use_tts: bool = False,
        audio_interrupt_delay_sec: float = 0.25,
        output_port: Any | None = None,
    ) -> None:
        self._observer = observer or NoOpTraceObserver()
        self._tts = tts
        self._use_tts = bool(use_tts) and tts is not None
        self._audio_interrupt_delay_sec = max(0.0, float(audio_interrupt_delay_sec))
        self._output_port = output_port
        self._runtime: Any | None = None
        self._chunks_sent = 0
        self._playback_generation = 0
        self._playback_watchdog: asyncio.Task[None] | None = None
        # Serializes the cut-and-dispatch critical section: a newer speak
        # replaces the one in flight; explicit interrupt() (stop, barge-in,
        # gate submit) is the other cut. Non-speak actions never touch audio.
        self._speak_lock = asyncio.Lock()
        # The current playback task, detached from the turn that started it:
        # the decision slot ends at dispatch, the broadcast runs to its
        # natural end — only interrupt() or a newer speak cuts this task.
        self._playback_task: asyncio.Task[None] | None = None
        # Which brain produced the broadcast in flight ("interaction"/"task");
        # exposed to the gate so submit can weigh what it would cut.
        self._playing_origin = ""
        self._stream_session: SpeechStream | None = None
        self._append_queue: deque[dict[str, Any]] = deque()
        self._append_task: asyncio.Task[None] | None = None

    @property
    def use_tts(self) -> bool:
        return self._use_tts

    def set_use_tts(self, use_tts: bool) -> None:
        self._use_tts = bool(use_tts) and self._tts is not None

    @property
    def tts_voice(self) -> str:
        if self._tts is None:
            return ""
        return str(getattr(self._tts, "voice", "") or "")

    def set_tts_voice(self, voice: str) -> None:
        if self._tts is None or not voice:
            return
        try:
            self._tts.set_voice(voice)
        except Exception:
            pass

    def set_runtime(self, runtime: Any) -> None:
        """Late-bind the runtime (breaks the audio↔runtime construction cycle)."""
        self._runtime = runtime

    def is_busy(self) -> bool:
        if self._runtime is None:
            return False
        return self._runtime.output_state.is_busy()

    def is_muted(self) -> bool:
        return bool(self._runtime is not None and self._runtime.output_state.muted)

    @property
    def playing_origin(self) -> str:
        return self._playing_origin

    @property
    def has_queued_speech(self) -> bool:
        return bool(self._append_queue)

    async def speak(
        self, text: str, *, origin: str = "", turn_id: str = "", call_id: str = "", on_start: Any = None,
    ) -> dict[str, Any] | None:
        text, append = split_speech_text(text)
        if not text:
            return
        request = {"text": text, "origin": origin, "turn_id": turn_id, "call_id": call_id}
        async with self._speak_lock:
            if self.is_muted():
                self._record_runtime_output("suppressed_muted", request)
                return
            busy = (
                self._stream_session is not None
                or (self._playback_task is not None and not self._playback_task.done())
                or self.has_queued_speech
                or (
                    self._use_tts and self._tts is not None and self._runtime is not None
                    and self._runtime.output_state.speaking_busy
                )
            )
            if append and busy:
                if len(self._append_queue) >= 32:
                    raise ValueError("speech queue is full")
                self._append_queue.append({**request, "on_start": on_start})
                self._record_runtime_output("queued", request)
                if self._append_task is None or self._append_task.done():
                    self._append_task = asyncio.create_task(self._run_append_queue(), name="speech-append-queue")
                return {"text": text, "submission": "queued"}
            if busy:
                # Newest speak wins: the incoming broadcast replaces the one
                # still playing instead of queueing behind it. A new speak,
                # a gate submit (routing-time interrupt) and stop are the only
                # cuts; everything else leaves the audio alone.
                self._record_runtime_output("cut_by_new_speak", {"text": text})
                await self.interrupt("superseded_by_speak")
                if self.is_muted():
                    self._record_runtime_output("suppressed_muted", request)
                    return
            await self._dispatch_speech(request, on_start)

    async def _dispatch_speech(self, request: dict[str, Any], on_start: Any = None) -> None:
        text = request["text"]
        self._record_runtime_output("requested", request)
        if on_start is not None:
            on_start(text)
        port_observer = type(getattr(self._output_port, "_observer", None)).__name__
        print(
            f"[output] speak text_len={len(text)} use_tts={self._use_tts} "
            f"tts={'yes' if self._tts is not None else 'no'} "
            f"runtime={'yes' if self._runtime is not None else 'no'} "
            f"port={type(self._output_port).__name__ if self._output_port else 'none'} "
            f"port_observer={port_observer} origin={request['origin']!r} preview={text[:40]!r}",
            flush=True,
        )
        if self._output_port is not None:
            await self._output_port.send_text(text)
        else:
            self._observer.emit("output", "dialogue_text", {"text": text})
        if self._use_tts and self._tts is not None:
            self._playing_origin = request["origin"]
            self._start_playback(self._speak_with_tts(text, request=request))
        else:
            print("[output] speak skipped TTS (disabled or missing provider)", flush=True)
            self._record_runtime_output("text_completed", request)

    async def _run_append_queue(self) -> None:
        try:
            while self._append_queue:
                playback = self._playback_task
                if playback is not None and not playback.done():
                    await asyncio.shield(playback)
                if self._runtime is not None:
                    await self._runtime.speech.wait_finished()
                async with self._speak_lock:
                    if not self._append_queue:
                        return
                    if self.is_muted():
                        self._discard_appended("muted")
                        return
                    request = self._append_queue.popleft()
                    on_start = request.pop("on_start")
                    try:
                        await self._dispatch_speech(request, on_start)
                    except Exception as exc:
                        self._report_error(exc, "queued_dispatch")
                        self._record_runtime_output("failed", {**request, "error": str(exc)})
        finally:
            if self._append_task is asyncio.current_task():
                self._append_task = None

    def _discard_appended(self, reason: str) -> None:
        while self._append_queue:
            request = self._append_queue.popleft()
            self._record_runtime_output("discarded", {
                key: value for key, value in {**request, "reason": reason}.items() if key != "on_start"
            })

    async def begin_speech_stream(
        self, *, origin: str = "interaction", started_at: float | None = None, on_text: Any = None,
    ) -> SpeechStream | None:
        async with self._speak_lock:
            if self.is_muted():
                return None
            if self.has_queued_speech or (self._playback_task is not None and not self._playback_task.done()):
                await self.interrupt("superseded_by_speak")
            self._playback_generation += 1
            speech_id = f"spk_{time.time_ns()}"
            stream = SpeechStream(self, speech_id, self._playback_generation, started_at or time.perf_counter(), on_text)
            self._stream_session = stream
            self._playing_origin = origin
            self._record_runtime_output("started", {"speech_id": speech_id, "streaming": True, "origin": origin})
            self._start_playback(self._run_speech_stream(stream))
            stream.task = self._playback_task
            return stream

    async def _run_speech_stream(self, stream: SpeechStream) -> None:
        """Synthesize incremental LLM speech using the configured provider."""
        enabled = self._use_tts and self._tts is not None and self._runtime is not None
        sample_rate = int(getattr(self._tts, "sample_rate", 24000) or 24000)
        audio_sec = 0.0
        chunks_sent = 0
        failed = False
        hard_cap = float(os.environ.get("SPEECH_PLAYBACK_TIMEOUT_SEC")
                         or max(60, getattr(self._tts, "synthesis_budget_sec", 0) + 5))

        def arm_watchdog(timeout: float) -> None:
            if self._playback_watchdog is not None:
                self._playback_watchdog.cancel()
            self._playback_watchdog = asyncio.create_task(self._clear_busy_after_timeout(stream.generation, timeout))

        if enabled:
            arm_watchdog(hard_cap)
        try:
            async with aclosing(self._speech_pcm(stream, enabled=enabled)) as audio:
                async for sentence, sentence_index, started, pcm_bytes in audio:
                    if not stream.current:
                        return
                    if not pcm_bytes:
                        continue
                    audio_sec += len(pcm_bytes) / max(1, sample_rate * 2)
                    payload = {
                        "task_id": stream.speech_id, "index": chunks_sent,
                        "text": sentence, "sentence_index": sentence_index, "streaming": True,
                        "tts_latency_ms": round((time.perf_counter() - started) * 1000, 3),
                        "brain_start_to_audio_emit_ms": round((time.perf_counter() - stream.started_at) * 1000, 3),
                        "playback": "cloud",
                        "audio_duration_ms": len(pcm_bytes) / max(1, sample_rate * 2) * 1000,
                    }
                    audio_b64 = base64.b64encode(pcm_to_wav(pcm_bytes, sample_rate=sample_rate)).decode("ascii") if pcm_bytes else ""
                    if self._output_port is not None:
                        await self._output_port.send_audio(audio_b64, payload)
                    else:
                        self._observer.emit("output", "audio_chunk", {"audio_b64": audio_b64, **payload})
                    chunks_sent += 1
                    self._record_runtime_output("chunk", payload)
                    emit_event("output", "tts_audio_chunk_ready", {**payload, "audio_bytes": len(pcm_bytes)})
                    arm_watchdog(hard_cap)
            if stream.current:
                if self._output_port is not None:
                    await self._output_port.send_text(stream.text)
                else:
                    self._observer.emit("output", "dialogue_text", {"text": stream.text})
                self._record_runtime_output("completed", {
                    "speech_id": stream.speech_id, "chunks_sent": chunks_sent,
                    "audio_duration_ms": round(audio_sec * 1000), "streaming": True,
                })
                stream.completed = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failed = True
            self._report_error(exc, "streaming_synthesis", speech_id=stream.speech_id)
            self._record_runtime_output("failed", {"speech_id": stream.speech_id, "error": str(exc), "submitted_text": stream.submitted_text})
            raise
        finally:
            if stream.current:
                self._observer.emit("output", "audio_end", {"task_id": stream.speech_id})
                self._stream_session = None
                if enabled:
                    if not chunks_sent or failed:
                        if self._playback_watchdog is not None:
                            self._playback_watchdog.cancel()
                    else:
                        arm_watchdog(max(5.0, audio_sec + 3.0))

    async def _speech_pcm(self, stream: SpeechStream, *, enabled: bool):
        continuous = getattr(self._tts, "synthesize_text_stream", None)
        if enabled and getattr(self._tts, "supports_text_stream", False) and callable(continuous):
            async def deltas():
                while stream.current:
                    delta = await stream.queue.get()
                    if delta is None:
                        return
                    if delta:
                        stream.submitted_text += delta
                        yield delta

            started = time.perf_counter()
            emit_event("output", "tts_text_stream_started", {"task_id": stream.speech_id})
            async with aclosing(deltas()) as texts:
                async with aclosing(continuous(
                    texts, chunked=True,
                )) as audio:
                    async for pcm in audio:
                        yield stream.submitted_text, 0, started, pcm
            return

        async with aclosing(self._speech_sentences(stream)) as sentences:
            if enabled and getattr(self._tts, "supports_utterance_stream", False) and callable(continuous):
                async def texts():
                    async for sentence, _, _ in sentences:
                        yield sentence

                started = time.perf_counter()
                async with aclosing(texts()) as source:
                    async with aclosing(continuous(
                        source, chunked=True,
                    )) as audio:
                        async for pcm in audio:
                            yield stream.submitted_text, 0, started, pcm
            else:
                async for sentence, sentence_index, started in sentences:
                    if enabled:
                        async with aclosing(self._stream_sentence_pcm(sentence)) as audio:
                            async for pcm in audio:
                                yield sentence, sentence_index, started, pcm

    async def _speech_sentences(self, stream: SpeechStream):
        buffer = SentenceBuffer()
        last_flush = time.perf_counter()
        done = False
        sentence_index = 0
        while not done and stream.current:
            try:
                delta = await asyncio.wait_for(stream.queue.get(), 0.25)
                done = delta is None
                if delta:
                    buffer.feed(delta)
            except TimeoutError:
                pass
            while stream.current:
                sentence = buffer.pop_ready(soft=time.perf_counter() - last_flush >= 0.25, final=done)
                if not sentence:
                    break
                last_flush = time.perf_counter()
                stream.submitted_text += sentence
                started = time.perf_counter()
                emit_event("output", "tts_sentence_started", {
                    "task_id": stream.speech_id, "sentence_index": sentence_index, "text_len": len(sentence),
                    "llm_start_to_sentence_ms": round((started - stream.started_at) * 1000, 3),
                })
                yield sentence, sentence_index, started
                sentence_index += 1

    async def _stream_sentence_pcm(self, sentence: str):
        if callable(getattr(self._tts, "synthesize_stream", None)):
            options = {"chunked": True} if getattr(self._tts, "supports_chunked_audio", False) else {}
            async for pcm in self._tts.synthesize_stream(sentence, **options):
                yield pcm
        else:
            yield await asyncio.to_thread(self._tts.synthesize, sentence)

    def _start_playback(self, playback: Any) -> None:
        """Dispatch playback and return: the decision slot ends here, the
        broadcast outlives its turn and runs to its natural end. interrupt()
        cancels the tracked task; a newer speak cuts it first. Exceptions are
        logged inside the task, so fire-and-forget never swallows them."""

        task = asyncio.ensure_future(self._run_playback(playback))
        self._playback_task = task
        # Cancellation can precede the wrapper's first execution.
        task.add_done_callback(lambda done: playback.close()
                               if done.cancelled() and inspect.iscoroutine(playback) else None)
        task.add_done_callback(self._untrack_playback)

    async def _run_playback(self, playback: Any) -> None:
        try:
            await playback
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[output] playback failed: {exc}", flush=True)
            self._report_error(exc, 'playback')

    def _report_error(self, exc: Exception, stage: str, *, speech_id: str = '', playback: str = '') -> None:
        self._observer.emit('output', 'tts_playback_error', {
            'error': str(exc), 'error_type': type(exc).__name__, 'stage': stage,
            'task_id': speech_id, 'playback': playback,
            'traceback': ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))})

    def _untrack_playback(self, task: asyncio.Task[None]) -> None:
        if self._playback_task is task:
            self._playback_task = None
            self._playing_origin = ""

    async def _speak_with_tts(self, text: str, *, request: dict[str, Any] | None = None) -> None:
        if self._runtime is None:
            print("[output] TTS skipped: runtime not bound", flush=True)
            return
        await self._speak_with_cloud_tts(text, request=request)


    async def _speak_with_cloud_tts(self, text: str, *, request: dict[str, Any] | None = None) -> None:
        if self._runtime is None:
            return
        if callable(getattr(self._tts, "synthesize_stream", None)):
            await self._speak_with_streaming_tts(text, request=request)
            return
        self._playback_generation += 1
        playback_generation = self._playback_generation
        speech_id = f"spk_{int(time.time() * 1000)}_{_short_hash(text)}"
        if self._playback_watchdog is not None and not self._playback_watchdog.done():
            self._playback_watchdog.cancel()
        # Mark agent as speaking now so OutputState suppresses concurrent
        # decisions while audio is being synthesized and played.
        self._record_runtime_output(
            "started",
            {**(request or {}), "speech_id": speech_id, "text": text, "playback": "cloud"},
        )
        # Arm a hard watchdog immediately. TTS synthesis can hang (network
        # stalls, provider issues) or the episode can be cancelled mid-loop,
        # leaving speaking_busy=True forever — which would suppress every
        # subsequent decision as output_busy. This cap is the safety net; if
        # synthesis completes normally we re-arm below with a tighter timeout
        # based on actual audio length.
        hard_cap_sec = float(os.environ.get("SPEECH_PLAYBACK_TIMEOUT_SEC", "30") or 30)
        self._playback_watchdog = asyncio.create_task(
            self._clear_busy_after_timeout(playback_generation, hard_cap_sec)
        )
        self._chunks_sent = 0
        started_at = time.perf_counter()
        sentences = _split_sentences(text) or [text]
        try:
            emit_event("output", "tts_synthesis_started", {
                "task_id": speech_id,
                "text_hash": _short_hash(text),
                "text_len": len(text),
                "chunk_count": len(sentences),
            })
        except Exception:
            pass
        # Legacy providers have no cancellable stream: avoid unbounded sentence fan-out.
        total_audio_sec = 0.0
        for sentence in sentences:
            sent_start = time.perf_counter()
            try:
                pcm_bytes = await asyncio.to_thread(self._tts.synthesize, sentence)
            except Exception as exc:
                print(f"[output] tts synthesize failed: {exc}", flush=True)
                self._report_error(exc, 'synthesis', speech_id=speech_id, playback='cloud')
                self._record_runtime_output(
                    "failed",
                    {"speech_id": speech_id, "error": str(exc), "playback": "cloud"},
                )
                continue
            if not pcm_bytes:
                continue
            sent_latency_ms = (time.perf_counter() - sent_start) * 1000
            total_latency_ms = (time.perf_counter() - started_at) * 1000
            sample_rate = int(getattr(self._tts, "sample_rate", 24000) or 24000)
            total_audio_sec += len(pcm_bytes) / max(1, sample_rate * 2)
            try:
                wav_bytes = pcm_to_wav(pcm_bytes, sample_rate=sample_rate)
                audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")
            except Exception as exc:
                print(f"[output] tts wav encode failed: {exc}", flush=True)
                self._report_error(exc, 'wav_encoding', speech_id=speech_id, playback='cloud')
                continue
            try:
                payload = {
                    "index": self._chunks_sent,
                    "task_id": speech_id,
                    "text": sentence,
                    "text_hash": _short_hash(sentence),
                    "tts_latency_ms": round(sent_latency_ms),
                    "brain_start_to_audio_emit_ms": round(total_latency_ms),
                    "tts_start_to_audio_emit_ms": round(total_latency_ms),
                    "playback": "cloud",
                    "audio_duration_ms": len(pcm_bytes) / max(1, sample_rate * 2) * 1000,
                }
                if self._output_port is not None:
                    await self._output_port.send_audio(audio_b64, payload)
                else:
                    self._observer.emit(
                        "output",
                        "audio_chunk",
                        {"audio_b64": audio_b64, **payload},
                    )
            except Exception as exc:
                self._report_error(exc, 'audio_dispatch', speech_id=speech_id, playback='cloud')
            try:
                emit_event("output", "tts_audio_chunk_ready", {
                    "task_id": speech_id,
                    "index": self._chunks_sent,
                    "text_hash": _short_hash(sentence),
                    "text_len": len(sentence),
                    "tts_latency_ms": round(sent_latency_ms),
                    "tts_start_to_audio_emit_ms": round(total_latency_ms),
                    "audio_bytes": len(pcm_bytes),
                })
            except Exception:
                pass
            self._chunks_sent += 1
            self._record_runtime_output("chunk", payload)
        try:
            emit_event("output", "tts_synthesis_completed", {
                "task_id": speech_id,
                "duration_ms": round((time.perf_counter() - started_at) * 1000),
                "chunks_sent": self._chunks_sent,
                "audio_duration_ms": round(total_audio_sec * 1000),
            })
        except Exception:
            pass
        self._record_runtime_output(
            "completed",
            {
                "speech_id": speech_id,
                "chunks_sent": self._chunks_sent,
                "audio_duration_ms": round(total_audio_sec * 1000),
                "playback": "cloud",
            },
        )
        # If every synthesis failed, nothing will trigger mark_agent_audio_stopped
        # via the browser loop. Reset speaking_busy so we don't deadlock.
        if self._chunks_sent == 0:
            if self._playback_watchdog is not None and not self._playback_watchdog.done():
                self._playback_watchdog.cancel()
        timeout_sec = max(5.0, total_audio_sec + 3.0)
        if self._playback_watchdog is not None and not self._playback_watchdog.done():
            self._playback_watchdog.cancel()
        self._playback_watchdog = asyncio.create_task(
            self._clear_busy_after_timeout(playback_generation, timeout_sec)
        )

    async def _speak_with_streaming_tts(self, text: str, *, request: dict[str, Any] | None = None) -> None:
        if self._runtime is None or self._tts is None:
            return
        self._playback_generation += 1
        playback_generation = self._playback_generation
        speech_id = f"spk_{int(time.time() * 1000)}_{_short_hash(text)}"
        if self._playback_watchdog is not None and not self._playback_watchdog.done():
            self._playback_watchdog.cancel()
        self._record_runtime_output(
            "started", {**(request or {}), "speech_id": speech_id, "text": text, "playback": "cloud"},
        )
        hard_cap_sec = float(os.environ.get("SPEECH_PLAYBACK_TIMEOUT_SEC")
                             or max(30, getattr(self._tts, "synthesis_budget_sec", 0) + 5))
        self._playback_watchdog = asyncio.create_task(
            self._clear_busy_after_timeout(playback_generation, hard_cap_sec)
        )
        self._chunks_sent = 0
        started_at = time.perf_counter()
        text_stream = getattr(self._tts, "supports_text_stream", False)
        sentences = [text] if text_stream or getattr(self._tts, 'supports_utterance_stream', False) else (_split_sentences(text) or [text])
        sample_rate = int(getattr(self._tts, "sample_rate", 24000) or 24000)
        total_audio_sec = 0.0
        emit_event("output", "tts_synthesis_started", {
            "task_id": speech_id,
            "text_hash": _short_hash(text),
            "text_len": len(text),
            "chunk_count": len(sentences),
        })
        for sentence_index, sentence in enumerate(sentences):
            sentence_started = time.perf_counter()
            audio = None
            try:
                options = {'chunked': True} if getattr(self._tts, 'supports_chunked_audio', False) else {}
                if text_stream:
                    async def texts():
                        yield sentence

                    audio = self._tts.synthesize_text_stream(texts(), **options)
                else:
                    audio = self._tts.synthesize_stream(sentence, **options)
                async for pcm_bytes in audio:
                    if not pcm_bytes:
                        continue
                    total_audio_sec += len(pcm_bytes) / max(1, sample_rate * 2)
                    latency_ms = (time.perf_counter() - sentence_started) * 1000
                    total_latency_ms = (time.perf_counter() - started_at) * 1000
                    audio_b64 = base64.b64encode(
                        pcm_to_wav(pcm_bytes, sample_rate=sample_rate)
                    ).decode("ascii")
                    payload = {
                        "index": self._chunks_sent,
                        "task_id": speech_id,
                        "text": sentence,
                        "text_hash": _short_hash(sentence),
                        "sentence_index": sentence_index,
                        "streaming": True,
                        "tts_latency_ms": round(latency_ms),
                        "brain_start_to_audio_emit_ms": round(total_latency_ms),
                        "tts_start_to_audio_emit_ms": round(total_latency_ms),
                        "playback": "cloud",
                        "audio_duration_ms": len(pcm_bytes) / max(1, sample_rate * 2) * 1000,
                    }
                    if self._output_port is not None:
                        await self._output_port.send_audio(audio_b64, payload)
                    else:
                        self._observer.emit("output", "audio_chunk", {
                            "audio_b64": audio_b64, **payload,
                        })
                    emit_event("output", "tts_audio_chunk_ready", {
                        "task_id": speech_id,
                        "index": self._chunks_sent,
                        "text_hash": _short_hash(sentence),
                        "text_len": len(sentence),
                        "tts_latency_ms": round(latency_ms),
                        "tts_start_to_audio_emit_ms": round(total_latency_ms),
                        "audio_bytes": len(pcm_bytes),
                    })
                    self._chunks_sent += 1
                    self._record_runtime_output("chunk", payload)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[output] streaming tts failed: {exc}", flush=True)
                self._report_error(exc, 'streaming_synthesis', speech_id=speech_id, playback='cloud')
                self._record_runtime_output("failed", {
                    "speech_id": speech_id,
                    "error": str(exc),
                    "playback": "cloud",
                })
            finally:
                if audio is not None:
                    await audio.aclose()
        # The reliable end marker keeps browser playback busy across gaps in
        # synthesis, and releases it only after the final audio piece plays.
        self._observer.emit("output", "audio_end", {"task_id": speech_id})
        emit_event("output", "tts_synthesis_completed", {
            "task_id": speech_id,
            "duration_ms": round((time.perf_counter() - started_at) * 1000),
            "chunks_sent": self._chunks_sent,
            "audio_duration_ms": round(total_audio_sec * 1000),
        })
        self._record_runtime_output("completed", {
            "speech_id": speech_id,
            "chunks_sent": self._chunks_sent,
            "audio_duration_ms": round(total_audio_sec * 1000),
            "playback": "cloud",
        })
        if self._chunks_sent == 0:
            if self._playback_watchdog is not None and not self._playback_watchdog.done():
                self._playback_watchdog.cancel()
        else:
            timeout_sec = max(5.0, total_audio_sec + 3.0)
            if self._playback_watchdog is not None and not self._playback_watchdog.done():
                self._playback_watchdog.cancel()
            self._playback_watchdog = asyncio.create_task(
                self._clear_busy_after_timeout(playback_generation, timeout_sec)
            )

    async def interrupt(self, reason: str) -> None:
        reason = str(reason or "interrupt")
        self._discard_appended(reason)
        queued = self._append_task
        self._append_task = None
        if queued is not None and queued is not asyncio.current_task() and not queued.done():
            queued.cancel()
        # Record the cut before clearing speaking_busy: reminder settlement
        # observes that flag and must never mistake a cut for completion.
        self._record_runtime_output("interrupted", {"reason": reason})
        self._playback_generation += 1
        self._stream_session = None
        if self._playback_watchdog is not None and not self._playback_watchdog.done():
            self._playback_watchdog.cancel()
        playback = self._playback_task
        self._playback_task = None
        self._playing_origin = ""
        if playback is not None and not playback.done():
            playback.cancel()
        self._observer.emit("output", "output_interrupted", {"reason": reason})

    async def _clear_busy_after_timeout(self, generation: int, timeout_sec: float) -> None:
        with suppress(asyncio.CancelledError):
            await asyncio.sleep(timeout_sec)
            if generation != self._playback_generation or self._runtime is None:
                return
            if self._runtime.output_state.speaking_busy:
                self._playback_watchdog = None
                self._report_error(TimeoutError(f'speech exceeded {timeout_sec:g}s watchdog'), 'playback_timeout')
                await self.interrupt("speech_stream_timeout")
                self._record_runtime_output(
                    "timeout",
                    {"timeout_sec": timeout_sec, "generation": generation},
                )

    def _record_runtime_output(self, kind: str, payload: dict[str, Any]) -> None:
        if self._runtime is None:
            return
        recorder = getattr(self._runtime, "record_output_event", None)
        if not callable(recorder):
            return
        try:
            recorder(kind, payload)
        except Exception:
            pass


def output_controller_kwargs(audio_output: AgentAudioOutput) -> dict[str, Any]:
    return {
        "on_speak": audio_output.speak,
        "on_interrupt": audio_output.interrupt,
    }
