# Copyright 2026 OPPO

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen/DashScope realtime ASR session manager.

Wraps OmniRealtimeConversation for persistent WebSocket ASR with server VAD.
Handles connection lifecycle, audio sending, keepalive, and reconnection.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import time
from typing import Any, Callable, Optional

from utils.observer import NoOpTraceObserver

try:
    from dashscope.audio.qwen_omni import OmniRealtimeCallback, OmniRealtimeConversation, MultiModality
    from dashscope.audio.qwen_omni.omni_realtime import TranscriptionParams
except Exception:
    class OmniRealtimeCallback:  # type: ignore[no-redef]
        pass

    class OmniRealtimeConversation:  # type: ignore[no-redef]
        pass

    class MultiModality:  # type: ignore[no-redef]
        TEXT = "text"

    class TranscriptionParams:  # type: ignore[no-redef]
        pass


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from providers.audio._helpers import is_connection_closed_error as _is_connection_closed_error


# ---------------------------------------------------------------------------
# Callback bridge
# ---------------------------------------------------------------------------

class _RealtimeCallback(OmniRealtimeCallback):
    """Threadsafe callback that forwards DashScope events to an asyncio queue."""

    def __init__(self, loop: asyncio.AbstractEventLoop, events: asyncio.Queue) -> None:
        self._loop = loop
        self._events = events

    def on_open(self) -> None:
        self._put({"type": "client.open"})

    def on_close(self, close_status_code, close_msg) -> None:
        self._put({"type": "client.close", "code": close_status_code, "message": close_msg})

    def on_event(self, message: Any) -> None:
        if isinstance(message, str):
            try:
                payload = json.loads(message)
            except json.JSONDecodeError:
                payload = {"type": "client.raw", "message": message}
        elif isinstance(message, dict):
            payload = dict(message)
        else:
            payload = {"type": "client.raw", "message": repr(message)}
        self._put(payload)

    def _put(self, payload: dict[str, Any]) -> None:
        self._loop.call_soon_threadsafe(self._events.put_nowait, payload)


# ---------------------------------------------------------------------------
# QwenAsrSession
# ---------------------------------------------------------------------------

class QwenAsrSession:
    """Manages a Qwen/DashScope realtime ASR WebSocket session.

    Handles connection lifecycle, audio sending (base64-encoded PCM),
    keepalive pings, reconnection, and event forwarding via a shared queue.
    """

    def __init__(
        self,
        *,
        model: str = "qwen3-asr-flash-realtime",
        url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
        api_key: Optional[str] = None,
        language: str = "zh",
        sample_rate: int = 16000,
        vad_threshold: float = 0.6,
        silence_duration_ms: int = 400,
        io_timeout_sec: float = 5.0,
        keepalive_interval_sec: float = 20.0,
        max_reconnect_attempts: int = 5,
        event_queue: asyncio.Queue,
        observer: Any = None,
        conversation_factory: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self._model = model
        self._url = url
        self._api_key = api_key
        self._language = language
        self._sample_rate = sample_rate
        self._vad_threshold = vad_threshold
        self._silence_duration_ms = silence_duration_ms
        self._io_timeout_sec = io_timeout_sec
        self._keepalive_interval_sec = keepalive_interval_sec
        self._max_reconnect_attempts = max_reconnect_attempts
        self._event_queue = event_queue
        self._observer = observer or NoOpTraceObserver()
        self._conversation_factory = conversation_factory

        self._conversation: Any = None
        self._session_ended = False
        self._reconnect_attempts = 0
        self._last_activity_at = time.monotonic()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        print(
            f"[qwen_asr] connecting model={self._model} url={self._url}",
            flush=True,
        )
        if self._conversation_factory is not None:
            self._conversation = self._conversation_factory(self._make_callback())
        else:
            self._conversation = OmniRealtimeConversation(
                model=self._model,
                url=self._url,
                api_key=self._api_key,
                callback=self._make_callback(),
            )
        await asyncio.to_thread(self._conversation.connect)
        await asyncio.to_thread(self._update_session)
        self._last_activity_at = time.monotonic()
        self._observer.emit(
            "perception", "realtime_asr_connected",
            {"provider": "qwen", "model": self._model, "url": self._url},
        )

    async def send_audio(self, audio: bytes) -> None:
        """Send a raw PCM audio chunk. Auto-recovers from closed connections."""
        if self._conversation is None:
            return
        if not self._connected():
            if not await self._try_recover("append_audio"):
                return
        encoded = base64.b64encode(audio).decode("ascii")
        try:
            await self._call("append_audio", self._conversation.append_audio, encoded)
        except asyncio.TimeoutError:
            raise
        except Exception as exc:
            if _is_connection_closed_error(exc):
                await self._try_recover("append_audio")
                return
            raise

    async def commit(self) -> None:
        """Commit the audio buffer to force server-side processing."""
        if self._conversation is None:
            return
        await self._call("commit", self._conversation.commit)

    async def end_session(self) -> None:
        """Gracefully end the current session."""
        if self._conversation is None or self._session_ended:
            return
        end_session = getattr(self._conversation, "end_session", None)
        if not callable(end_session):
            return
        try:
            await asyncio.to_thread(end_session, 5)
            self._session_ended = True
        except Exception:
            logger.exception("Qwen ASR session end failed")

    async def close(self) -> None:
        """Close the WebSocket connection."""
        if self._conversation is not None:
            await _close_conversation(self._conversation)
            self._conversation = None

    async def reconnect(self) -> bool:
        """Reconnect after unexpected disconnect. Returns True on success."""
        if self._reconnect_attempts >= self._max_reconnect_attempts:
            return False

        self._reconnect_attempts += 1
        delay = min(2.0 ** self._reconnect_attempts, 30.0)
        print(
            f"[qwen_asr] reconnect attempt {self._reconnect_attempts}/{self._max_reconnect_attempts} "
            f"in {delay:.1f}s",
            flush=True,
        )
        await asyncio.sleep(delay)

        old_conv = self._conversation
        self._conversation = None
        if old_conv is not None:
            try:
                await _close_conversation(old_conv)
            except Exception:
                pass

        try:
            await self.connect()
            self._reconnect_attempts = 0
            self._session_ended = False
            print("[qwen_asr] reconnect successful", flush=True)
            return True
        except Exception as e:
            logger.exception("Qwen ASR reconnect failed")
            print(f"[qwen_asr] reconnect failed: {e}", flush=True)
            return False

    def update_vad_threshold(self, threshold: float) -> None:
        """Update server VAD threshold."""
        self._vad_threshold = max(0.0, min(1.0, float(threshold)))
        if self._conversation is None or not self._connected():
            return
        try:
            self._update_session()
        except Exception as exc:
            if _is_connection_closed_error(exc):
                return
            logger.exception("Failed to update Qwen ASR VAD threshold")

    async def keepalive_if_idle(self) -> None:
        """Send WebSocket ping if no recent activity."""
        if (
            self._keepalive_interval_sec <= 0
            or self._conversation is None
            or self._session_ended
        ):
            return
        if time.monotonic() - self._last_activity_at < self._keepalive_interval_sec:
            return
        if not self._connected():
            await self._try_recover("keepalive")
            return
        try:
            ws = getattr(self._conversation, "ws", None)
            sock = getattr(ws, "sock", None)
            ping = getattr(sock, "ping", None)
            if not callable(ping):
                return
            await asyncio.wait_for(asyncio.to_thread(ping), timeout=self._io_timeout_sec)
            self._last_activity_at = time.monotonic()
            self._observer.emit("perception", "realtime_asr_keepalive", {"operation": "ping"})
        except asyncio.TimeoutError:
            self._observer.emit(
                "perception", "realtime_asr_timeout",
                {"reason": "keepalive_timeout", "operation": "keepalive", "timeout_sec": self._io_timeout_sec},
            )
            await self._try_recover("keepalive")
        except Exception as exc:
            if _is_connection_closed_error(exc):
                await self._try_recover("keepalive")
                return
            raise

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._connected()

    @property
    def session_ended(self) -> bool:
        return self._session_ended

    @session_ended.setter
    def session_ended(self, value: bool) -> None:
        self._session_ended = value

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _make_callback(self) -> _RealtimeCallback:
        return _RealtimeCallback(asyncio.get_running_loop(), self._event_queue)

    def _connected(self) -> bool:
        if self._conversation is None:
            return False
        ws = getattr(self._conversation, "ws", None)
        sock = getattr(ws, "sock", None)
        return bool(sock is not None and getattr(sock, "connected", False))

    def _update_session(self) -> None:
        self._conversation.update_session(
            output_modalities=[MultiModality.TEXT],
            enable_turn_detection=True,
            turn_detection_type="server_vad",
            turn_detection_threshold=self._vad_threshold,
            turn_detection_silence_duration_ms=self._silence_duration_ms,
            enable_input_audio_transcription=True,
            transcription_params=TranscriptionParams(
                language=self._language,
                sample_rate=self._sample_rate,
                input_audio_format="pcm",
            ),
        )

    async def _call(self, operation: str, func: Callable[..., Any], *args: Any) -> Any:
        """Run a blocking DashScope conversation call with a hard timeout."""
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(func, *args),
                timeout=self._io_timeout_sec,
            )
            self._last_activity_at = time.monotonic()
            return result
        except asyncio.TimeoutError:
            self._observer.emit(
                "perception",
                "realtime_asr_timeout",
                {"reason": "io_timeout", "operation": operation, "timeout_sec": self._io_timeout_sec},
            )
            print(
                f"[qwen_asr] {operation} timeout after {self._io_timeout_sec:.1f}s",
                flush=True,
            )
            raise

    async def _try_recover(self, operation: str) -> bool:
        """Reconnect after detecting a closed connection, bounded by IO timeout."""
        self._observer.emit(
            "perception",
            "realtime_asr_closed",
            {"provider": "qwen", "reason": "send_detected_closed", "operation": operation},
        )
        try:
            return await asyncio.wait_for(self.reconnect(), timeout=self._io_timeout_sec)
        except asyncio.TimeoutError:
            self._observer.emit(
                "perception",
                "realtime_asr_timeout",
                {"reason": "reconnect_timeout", "operation": operation, "timeout_sec": self._io_timeout_sec},
            )
            print(
                f"[qwen_asr] {operation} reconnect timeout after {self._io_timeout_sec:.1f}s",
                flush=True,
            )
            return False
        except Exception as exc:
            logger.exception("Qwen ASR reconnect after closed connection failed")
            self._observer.emit(
                "perception",
                "realtime_asr_error",
                {"provider": "qwen", "reason": "reconnect_failed", "operation": operation, "error": str(exc)},
            )
            return False


async def _close_conversation(conversation: Any) -> None:
    """Close a DashScope conversation, handling both sync and async close methods."""
    close = getattr(conversation, "close", None)
    if not callable(close):
        return
    if inspect.iscoroutinefunction(close):
        await close()
    else:
        result = await asyncio.to_thread(close)
        if inspect.isawaitable(result):
            await result


__all__ = ["QwenAsrSession"]
