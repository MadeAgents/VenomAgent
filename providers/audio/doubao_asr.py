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

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import random
import struct
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Protocol

from utils.observer import NoOpTraceObserver, emit_event


_DEFAULT_URL = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
_DEFAULT_RESOURCE_ID = "volc.bigasr.sauc.duration"
_FULL_CLIENT_REQUEST = 0x1
_AUDIO_ONLY_REQUEST = 0x2
_FULL_SERVER_RESPONSE = 0x9
_ERROR_RESPONSE = 0xF
_HAS_SEQUENCE = 0x1
_LAST_PACKET = 0x2
_JSON = 0x1
_GZIP = 0x1


class DoubaoAsrError(RuntimeError):
    """Raised when the Doubao ASR websocket returns an invalid response."""


@dataclass(frozen=True)
class DoubaoServerResponse:
    payload: dict[str, Any]
    sequence: Optional[int]
    final: bool


class DoubaoConnection(Protocol):
    async def open(self, request: dict[str, Any]) -> Optional[str]:
        ...

    async def send_audio(self, audio: bytes, *, final: bool) -> None:
        ...

    async def receive(self) -> DoubaoServerResponse:
        ...

    async def close(self) -> None:
        ...


class DoubaoWebSocketConnection:
    """Minimal async client for Volcengine BigASR websocket binary protocol."""

    def __init__(
        self,
        *,
        url: str,
        app_id: Optional[str],
        access_token: Optional[str],
        api_key: Optional[str],
        resource_id: str,
        open_timeout_sec: float = 15.0,
    ) -> None:
        self._url = url
        self._app_id = app_id
        self._access_token = access_token
        self._api_key = api_key
        self._resource_id = resource_id
        self._open_timeout_sec = max(5.0, float(open_timeout_sec))
        self._socket: Any = None

    async def open(self, request: dict[str, Any]) -> Optional[str]:
        from websockets.asyncio.client import connect  # type: ignore[import-not-found]

        self._socket = await connect(
            self._url,
            additional_headers=self._headers(),
            compression=None,
            max_size=None,
            ping_interval=3,
            ping_timeout=20,
            open_timeout=self._open_timeout_sec,
        )
        await self._socket.send(encode_full_client_request(request))
        response = getattr(self._socket, "response", None)
        headers = getattr(response, "headers", None)
        return headers.get("X-Tt-Logid") if headers is not None else None

    async def send_audio(self, audio: bytes, *, final: bool) -> None:
        if self._socket is None:
            raise DoubaoAsrError("Doubao ASR websocket is not connected")
        await self._socket.send(encode_audio_request(audio, final=final))

    async def receive(self) -> DoubaoServerResponse:
        if self._socket is None:
            raise DoubaoAsrError("Doubao ASR websocket is not connected")
        packet = await self._socket.recv()
        if not isinstance(packet, bytes):
            raise DoubaoAsrError("Doubao ASR returned a non-binary websocket message")
        return decode_server_response(packet)

    async def close(self) -> None:
        if self._socket is not None:
            await self._socket.close()
            self._socket = None

    def _headers(self) -> dict[str, str]:
        headers = {
            "X-Api-Resource-Id": self._resource_id,
            "X-Api-Connect-Id": str(uuid.uuid4()),
        }
        if self._api_key:
            headers["X-Api-Key"] = self._api_key
            return headers
        if not self._app_id or not self._access_token:
            raise DoubaoAsrError(
                "Set DOUBAO_ASR_APP_ID and DOUBAO_ASR_ACCESS_TOKEN, "
                "or set DOUBAO_ASR_API_KEY for the new Volcengine console."
            )
        headers["X-Api-App-Key"] = self._app_id
        headers["X-Api-Access-Key"] = self._access_token
        return headers


def build_request_payload(
    *,
    sample_rate: int,
    language: str | None,
    silence_duration_ms: int,
    enable_speaker_info: bool = False,
    hotwords: Sequence[str] = (),
) -> dict[str, Any]:
    audio: dict[str, Any] = {
        "format": "pcm",
        "codec": "raw",
        "rate": sample_rate,
        "bits": 16,
        "channel": 1,
    }
    if language:
        audio["language"] = language
    request: dict[str, Any] = {
        "model_name": "bigmodel",
        "enable_nonstream": True,
        "enable_itn": True,
        "enable_punc": True,
        "show_utterances": True,
        "result_type": "full",
        "end_window_size": max(200, silence_duration_ms),
    }
    if hotwords:
        request["corpus"] = {
            "context": json.dumps(
                {"hotwords": [{"word": word} for word in hotwords]},
                ensure_ascii=False,
            ),
        }
    if enable_speaker_info:
        normalized_language = str(language or "").strip()
        if normalized_language and normalized_language != "zh-CN":
            raise ValueError(
                "Doubao speaker diarization requires language unset or 'zh-CN'"
            )
        # Official BigASR speaker clustering is available on the optimized
        # non-streaming pass and requires the SSD v2 model.
        request["enable_speaker_info"] = True
        request["ssd_version"] = "200"
    return {
        "user": {"uid": str(uuid.uuid4())},
        "audio": audio,
        "request": request,
    }


def encode_full_client_request(payload: dict[str, Any]) -> bytes:
    compressed = gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    return bytes((0x11, _FULL_CLIENT_REQUEST << 4, (_JSON << 4) | _GZIP, 0x00)) + _sized(
        compressed
    )


def encode_audio_request(audio: bytes, *, final: bool) -> bytes:
    flags = _LAST_PACKET if final else 0
    compressed = gzip.compress(audio)
    return bytes((0x11, (_AUDIO_ONLY_REQUEST << 4) | flags, _GZIP, 0x00)) + _sized(
        compressed
    )


def decode_server_response(packet: bytes) -> DoubaoServerResponse:
    if len(packet) < 8:
        raise DoubaoAsrError("Doubao ASR returned a truncated binary message")
    header_size = (packet[0] & 0x0F) * 4
    if header_size < 4 or len(packet) < header_size + 4:
        raise DoubaoAsrError("Doubao ASR returned an invalid binary header")
    message_type = packet[1] >> 4
    flags = packet[1] & 0x0F
    serialization = packet[2] >> 4
    compression = packet[2] & 0x0F
    position = header_size
    sequence: Optional[int] = None
    if message_type == _FULL_SERVER_RESPONSE:
        if flags & _HAS_SEQUENCE:
            if len(packet) < position + 4:
                raise DoubaoAsrError("Doubao ASR response is missing its sequence")
            sequence = struct.unpack_from(">i", packet, position)[0]
            position += 4
        payload = _read_payload(packet, position, serialization, compression)
        return DoubaoServerResponse(
            payload=payload,
            sequence=sequence,
            final=bool(flags & _LAST_PACKET) or bool(sequence is not None and sequence < 0),
        )
    if message_type == _ERROR_RESPONSE:
        if len(packet) < position + 8:
            raise DoubaoAsrError("Doubao ASR returned a truncated error response")
        code = struct.unpack_from(">I", packet, position)[0]
        payload = _read_payload(packet, position + 4, serialization, compression)
        message = payload.get("message") or payload.get("error") or payload
        raise DoubaoAsrError(f"Doubao ASR error {code}: {message}")
    raise DoubaoAsrError(f"Doubao ASR returned unexpected message type {message_type:#x}")


def utterances(payload: dict[str, Any]) -> list[dict[str, Any]]:
    result = payload.get("result")
    results = result if isinstance(result, list) else [result]
    output: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        value = item.get("utterances")
        if isinstance(value, list):
            output.extend(utterance for utterance in value if isinstance(utterance, dict))
    return output


def full_text(payload: dict[str, Any]) -> str:
    result = payload.get("result")
    results = result if isinstance(result, list) else [result]
    return "".join(
        str(item.get("text") or "")
        for item in results
        if isinstance(item, dict)
    )


def as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _read_payload(
    packet: bytes,
    position: int,
    serialization: int,
    compression: int,
) -> dict[str, Any]:
    if len(packet) < position + 4:
        raise DoubaoAsrError("Doubao ASR response is missing its payload size")
    payload_size = struct.unpack_from(">I", packet, position)[0]
    payload = packet[position + 4:position + 4 + payload_size]
    if len(payload) != payload_size:
        raise DoubaoAsrError("Doubao ASR response contains a truncated payload")
    if compression == _GZIP:
        payload = gzip.decompress(payload)
    if serialization != _JSON:
        raise DoubaoAsrError("Doubao ASR returned a non-JSON response")
    decoded = json.loads(payload.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise DoubaoAsrError("Doubao ASR returned a non-object JSON payload")
    return decoded


def _sized(payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + payload


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers (shared with qwen_asr)
# ---------------------------------------------------------------------------

def _pcm_duration_ms(audio: bytes, sample_rate: int) -> int:
    if sample_rate <= 0:
        return 0
    sample_count = len(audio) // 2
    return max(1, int(round(sample_count * 1000 / sample_rate)))


from providers.audio._helpers import is_connection_closed_error as _is_connection_closed_error


# ---------------------------------------------------------------------------
# DoubaoAsrSession
# ---------------------------------------------------------------------------

class DoubaoAsrSession:
    """Full Doubao ASR session: connection + audio sending + response handling + reconnect.

    Manages a DoubaoWebSocketConnection, a background receiver task, and
    utterance deduplication. Publishes changing hypotheses via ``on_partial``
    and definite utterances via ``on_utterance``
    so the orchestrator can map byte-offsets to wall-clock timestamps.
    """

    def __init__(
        self,
        *,
        url: str = _DEFAULT_URL,
        app_id: Optional[str] = None,
        access_token: Optional[str] = None,
        api_key: Optional[str] = None,
        resource_id: str = _DEFAULT_RESOURCE_ID,
        connect_timeout_sec: float = 15.0,
        io_timeout_sec: float = 5.0,
        sample_rate: int = 16000,
        language: Optional[str] = None,
        hotwords: Sequence[str] = (),
        silence_duration_ms: int = 400,
        max_reconnect_attempts: int = 5,
        on_utterance: Callable[[int, int, str], Awaitable[None]],
        on_partial: Optional[Callable[[int, int, str], Awaitable[None]]] = None,
        on_utterance_start: Optional[Callable[[int], Awaitable[None]]] = None,
        on_stream_finalized: Optional[Callable[[int, bool], Awaitable[None]]] = None,
        on_reconnected: Optional[Callable[[], Awaitable[None]]] = None,
        on_health_changed: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
        observer: Any = None,
        connection_factory: Optional[Callable[[], DoubaoConnection]] = None,
    ) -> None:
        self._url = url
        self._app_id = app_id
        self._access_token = access_token
        self._api_key = api_key
        self._resource_id = resource_id
        self._connect_timeout_sec = max(5.0, float(connect_timeout_sec))
        self._io_timeout_sec = max(0.1, float(io_timeout_sec))
        self._sample_rate = sample_rate
        self._language = language
        self._hotwords = tuple(hotwords)
        self._silence_duration_ms = silence_duration_ms
        # Keep the legacy option compatible; live capture now retries until closed.
        self._max_reconnect_attempts = max_reconnect_attempts
        self._on_utterance = on_utterance
        self._on_partial = on_partial
        self._on_utterance_start = on_utterance_start
        self._on_stream_finalized = on_stream_finalized
        self._on_reconnected = on_reconnected
        self._on_health_changed = on_health_changed
        self._observer = observer or NoOpTraceObserver()
        self._connection_factory = connection_factory

        self._connection: Optional[DoubaoConnection] = None
        self._session_ended = True
        self._has_unfinalized_audio = False
        self._sent_audio_ms = 0
        self._sent_audio_samples = 0
        self._reconnect_attempts = 0
        self._started_utterances: set[int] = set()
        self._published_utterances: set[tuple[int, int, str]] = set()
        self._partial_utterances: dict[int, tuple[int, str]] = {}
        self._finalized_starts: set[int] = set()
        self._response_received_timestamp_ms = 0
        self._response_received_at = 0.0
        self._receiver_task: Optional[asyncio.Task] = None
        self._last_keepalive_at = 0.0
        self._reconnect_lock = asyncio.Lock()
        self._reconnect_task: Optional[asyncio.Task] = None
        self._closed = False
        self._generation = 0
        self._outage_id = ""
        self._outage_reported = False
        self._diagnostic_connection_id = ""
        self._response_count = 0
        self._last_response_log_at = 0.0
        self._last_recognition_progress_at = 0.0
        self._recognition_progress_key: tuple[int, int, str, bool] | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def connect(self) -> Optional[str]:
        """Connect to Doubao ASR and start the background receiver. Returns log_id."""
        self._session_ended = True
        credential_type = "api_key" if self._api_key else "app_id/access_token"
        print(
            f"[doubao_asr] connecting url={self._url} resource_id={self._resource_id} "
            f"credential={credential_type}",
            flush=True,
        )
        if self._connection_factory is not None:
            self._connection = self._connection_factory()
        else:
            self._connection = DoubaoWebSocketConnection(
                url=self._url,
                app_id=self._app_id,
                access_token=self._access_token,
                api_key=self._api_key,
                resource_id=self._resource_id,
                open_timeout_sec=self._connect_timeout_sec,
            )
        request = build_request_payload(
            sample_rate=self._sample_rate,
            language=self._language,
            hotwords=self._hotwords,
            silence_duration_ms=self._silence_duration_ms,
        )
        log_id = await asyncio.wait_for(
            self._connection.open(request),
            timeout=self._connect_timeout_sec,
        )
        self._has_unfinalized_audio = False
        self._sent_audio_ms = 0
        self._sent_audio_samples = 0
        self._last_keepalive_at = time.monotonic()
        self._started_utterances.clear()
        self._published_utterances.clear()
        self._partial_utterances.clear()
        self._finalized_starts.clear()
        self._response_received_timestamp_ms = 0
        self._response_received_at = 0.0
        self._diagnostic_connection_id = str(log_id or uuid.uuid4())
        self._response_count = 0
        self._last_response_log_at = 0.0
        self._last_recognition_progress_at = 0.0
        self._recognition_progress_key = None
        if self._on_reconnected is not None:
            await self._on_reconnected()
        self._session_ended = False
        self._receiver_task = asyncio.create_task(self._receive_loop(), name="doubao-asr-receive")
        self._observer.emit(
            "perception", "realtime_asr_connected",
            {
                "provider": "doubao",
                "url": self._url,
                "resource_id": self._resource_id,
                "log_id": log_id,
            },
        )
        return log_id

    async def send_audio(self, audio: bytes) -> bool:
        """Send live PCM; recovery runs separately and never buffers old audio."""
        if self._closed:
            return False
        if not self.ready:
            await self.reconnect(reason="session_unavailable")
            return False
        connection, generation = self._connection, self._generation

        try:
            await asyncio.wait_for(
                connection.send_audio(audio, final=False),
                timeout=self._io_timeout_sec,
            )
        except asyncio.TimeoutError as exc:
            self._emit_io_timeout("send_audio")
            await self.reconnect(reason="send_timeout")
            raise exc
        except Exception as exc:
            if _is_connection_closed_error(exc):
                self._observer.emit(
                    "perception",
                    "realtime_asr_closed",
                    {"provider": "doubao", "reason": "send_detected_closed"},
                )
                await self.reconnect(reason="send_detected_closed")
                return False
            await self.reconnect(reason="send_error")
            return False

        if generation != self._generation or not self.ready:
            return False
        self._has_unfinalized_audio = True
        self._sent_audio_samples += len(audio) // 2
        self._sent_audio_ms = round(self._sent_audio_samples * 1000 / self._sample_rate)
        self._last_keepalive_at = time.monotonic()
        return True

    async def end_session(self) -> None:
        """Gracefully end the session by sending a final empty packet."""
        if self._connection is None or self._session_ended:
            return
        try:
            await asyncio.wait_for(
                self._connection.send_audio(b"", final=True),
                timeout=self._io_timeout_sec,
            )
            self._observer.emit(
                "perception",
                "realtime_asr_audio_sent",
                {"provider": "doubao", "audio_duration_ms": self._sent_audio_ms},
            )
        except asyncio.TimeoutError:
            self._emit_io_timeout("end_session")
            raise
        finally:
            self._session_ended = True

    async def close(self) -> None:
        """Cancel the receiver and close the WebSocket."""
        self._closed = True
        self._session_ended = True
        if self._reconnect_task is not None:
            self._reconnect_task.cancel()
            await asyncio.gather(self._reconnect_task, return_exceptions=True)
            self._reconnect_task = None
        if self._receiver_task is not None and not self._receiver_task.done():
            self._receiver_task.cancel()
            await asyncio.gather(self._receiver_task, return_exceptions=True)
            self._receiver_task = None
        if self._connection is not None:
            try:
                await asyncio.wait_for(
                    self._connection.close(),
                    timeout=self._io_timeout_sec,
                )
            except asyncio.TimeoutError:
                self._emit_io_timeout("close")
            except Exception as exc:
                logger.warning("Doubao ASR close failed: %s", exc)
            finally:
                self._connection = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def ended(self) -> bool:
        return self._session_ended

    @property
    def ready(self) -> bool:
        return not self._closed and not self._session_ended and self._connection is not None

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def has_unfinalized(self) -> bool:
        return self._has_unfinalized_audio

    @property
    def last_recognition_progress_at(self) -> float:
        return self._last_recognition_progress_at

    @property
    def sent_audio_ms(self) -> int:
        return self._sent_audio_ms

    async def keepalive(self) -> bool:
        """Send silence audio to prevent server-side timeout (error 45000081).

        The Volcengine BigASR server waits at most 8 s for the next audio
        packet before terminating the session.  Call this periodically
        (every ~5 s) during silence to keep the session alive.

        Returns True if keepalive was sent, False if skipped (not connected
        or session already ended).
        """
        if not self.ready:
            return False
        now = time.monotonic()
        if now - self._last_keepalive_at < 5.0:
            return False
        self._last_keepalive_at = now
        connection, generation = self._connection, self._generation

        silence_duration_ms = 100
        silence = b"\x00\x00" * (self._sample_rate * silence_duration_ms // 1000)
        try:
            await asyncio.wait_for(
                connection.send_audio(silence, final=False),
                timeout=self._io_timeout_sec,
            )
        except asyncio.TimeoutError:
            self._emit_io_timeout("keepalive")
            await self.reconnect(reason="keepalive_timeout")
            return False
        except Exception as exc:
            if _is_connection_closed_error(exc):
                await self.reconnect(reason="keepalive_detected_closed")
            else:
                await self.reconnect(reason="keepalive_error")
            return False

        if generation != self._generation or not self.ready:
            return False
        self._sent_audio_samples += len(silence) // 2
        self._sent_audio_ms = round(self._sent_audio_samples * 1000 / self._sample_rate)
        return True

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @property
    def response_timing(self) -> tuple[int, float]:
        """Current response receipt clocks, snapshotted by nonblocking callbacks."""
        return self._response_received_timestamp_ms, self._response_received_at

    async def _receive_loop(self) -> None:
        """Background task: receive server responses and publish utterances."""
        connection, generation = self._connection, self._generation
        try:
            while connection is not None and generation == self._generation:
                receive_started_at = time.monotonic()
                response = await connection.receive()
                if generation != self._generation:
                    return
                received_at = time.monotonic()
                self._response_received_at = received_at
                self._response_received_timestamp_ms = int(time.time() * 1000)
                self._response_count += 1
                items = list(utterances(response.payload))
                new_definite = sum(
                    1 for item in items
                    if item.get("definite") and str(item.get("text") or "").strip()
                    and (
                        as_int(item.get("start_time"), 0),
                        as_int(item.get("end_time"), self._sent_audio_ms),
                        str(item.get("text") or "").strip(),
                    ) not in self._published_utterances
                )
                payload = {
                    "provider": "doubao",
                    "connection_id": self._diagnostic_connection_id,
                    "response_index": self._response_count,
                    "sequence": response.sequence,
                    "final": response.final,
                    "received_timestamp_ms": self._response_received_timestamp_ms,
                    # recv wait includes silence/no server output; it is NOT inference latency.
                    "receive_wait_ms": round((received_at - receive_started_at) * 1000, 2),
                    "sent_audio_ms": self._sent_audio_ms,
                    "response_end_offset_ms": max(
                        (as_int(item.get("end_time"), 0) for item in items), default=0,
                    ),
                    "utterance_count": len(items),
                    "new_definite_count": new_definite,
                }
                log_response = bool(
                    new_definite or response.final or received_at - self._last_response_log_at >= 2.0
                )
                if log_response:
                    emit_event("perception", "asr_provider_response_received", payload, observer=self._observer)
                    self._last_response_log_at = received_at
                status = "ok"
                try:
                    await self._handle_response(response)
                except BaseException:
                    status = "interrupted"
                    raise
                finally:
                    handle_ms = (time.monotonic() - received_at) * 1000
                    if log_response or handle_ms >= 100:
                        emit_event("perception", "asr_provider_response_handled", {
                            **payload,
                            "handle_ms": round(handle_ms, 2),
                            "status": status,
                        }, observer=self._observer)
                # response.final only means current utterance ended, not session closed
        except Exception as exc:
            self._observer.emit(
                "perception",
                "realtime_asr_error",
                {"provider": "doubao", "error": str(exc)},
            )
            print(f"[doubao_asr] receive_error={exc}", flush=True)
            if generation == self._generation:
                await self.reconnect(reason="receive_error")

    async def _handle_response(self, response: DoubaoServerResponse) -> None:
        generation = self._generation
        emitted = False
        final_end_offset = self._sent_audio_ms
        for utterance in utterances(response.payload):
            if generation != self._generation:
                return
            text = str(utterance.get("text") or "").strip()
            if not text:
                continue
            start_offset = as_int(utterance.get("start_time"), 0)
            end_offset = as_int(utterance.get("end_time"), self._sent_audio_ms)
            # Full responses can replay an old preview after its final.
            # Leave definite-result deduplication on the existing exact key.
            if start_offset in self._finalized_starts and not bool(utterance.get("definite")):
                continue
            progress_key = (start_offset, end_offset, text, bool(utterance.get("definite")))
            previous = self._recognition_progress_key
            if previous is None or end_offset > previous[1] or (end_offset == previous[1] and progress_key != previous):
                self._recognition_progress_key = progress_key
                self._last_recognition_progress_at = time.monotonic()
            final_end_offset = max(final_end_offset, end_offset)
            await self._emit_utterance_start(start_offset)
            if generation != self._generation:
                return
            if not bool(utterance.get("definite")):
                partial = (end_offset, text)
                if self._on_partial is not None and self._partial_utterances.get(start_offset) != partial:
                    self._partial_utterances[start_offset] = partial
                    # Send the complete hypothesis: revisions can replace or
                    # shorten text, so appending only a suffix is incorrect.
                    await self._on_partial(start_offset, end_offset, text)
                continue
            key = (start_offset, end_offset, text)
            if key in self._published_utterances:
                continue
            self._published_utterances.add(key)
            self._finalized_starts.add(start_offset)
            self._partial_utterances.pop(start_offset, None)
            emitted = True
            await self._on_utterance(start_offset, end_offset, text)

        if generation != self._generation:
            return
        if response.final and not emitted and not self._published_utterances:
            text = full_text(response.payload).strip()
            if text:
                self._last_recognition_progress_at = time.monotonic()
                await self._emit_utterance_start(0)
                if generation != self._generation:
                    return
                self._published_utterances.add((0, self._sent_audio_ms, text))
                self._finalized_starts.add(0)
                self._partial_utterances.pop(0, None)
                await self._on_utterance(0, self._sent_audio_ms, text)
                emitted = True
        if generation != self._generation:
            return
        if response.final:
            self._has_unfinalized_audio = False
            if self._on_stream_finalized is not None:
                await self._on_stream_finalized(final_end_offset, emitted)

    async def _emit_utterance_start(self, start_offset: int) -> None:
        if self._on_utterance_start is None:
            return
        start_offset = max(0, int(start_offset or 0))
        if start_offset in self._started_utterances:
            return
        self._started_utterances.add(start_offset)
        await self._on_utterance_start(start_offset)

    async def reconnect(self, *, reason: str) -> bool:
        """Request one persistent recovery task; callers never wait for dialing."""
        if self._closed:
            return False
        recovering = self._reconnect_task is not None and not self._reconnect_task.done()
        if recovering and not self.ready:
            return False
        self._session_ended = True
        self._has_unfinalized_audio = False
        self._generation += 1
        self._outage_id = str(uuid.uuid4())
        self._outage_reported = False
        if not recovering:
            self._reconnect_task = asyncio.create_task(
                self._retry_loop(reason=reason), name="doubao-asr-reconnect",
            )
        return True

    async def _retry_loop(self, *, reason: str) -> None:
        """Retry until ready or explicitly closed, reporting once per outage."""
        async with self._reconnect_lock:
            notified_generation = -1
            while not self._closed:
                if notified_generation != self._generation:
                    notified_generation = self._generation
                    # Do this in the recovery task before cancelling the old receiver.
                    await self._notify_health("retrying", reason)
                attempt = self._reconnect_attempts + 1
                delay = self._retry_delay(self._reconnect_attempts)
                self._observer.emit("perception", "realtime_asr_reconnecting", {
                    "provider": "doubao", "reason": reason, "attempt": attempt,
                    "delay_sec": delay, "outage_id": self._outage_id,
                })
                if delay:
                    await asyncio.sleep(delay)
                await self._discard_connection()
                try:
                    await self.connect()
                except Exception as exc:
                    self._session_ended = True
                    self._reconnect_attempts += 1
                    self._observer.emit("perception", "realtime_asr_reconnect_failed", {
                        "provider": "doubao", "reason": reason, "attempt": attempt,
                        "error_type": type(exc).__name__, "error": str(exc)[:300],
                        "outage_id": self._outage_id,
                    })
                    if self._reconnect_attempts > 2 and not self._outage_reported:
                        self._outage_reported = True
                        await self._notify_health("failed", reason)
                    continue
                if not self.ready:
                    continue
                self._reconnect_attempts = 0
                self._outage_reported = False
                self._observer.emit("perception", "realtime_asr_reconnected", {
                    "provider": "doubao", "reason": reason, "outage_id": self._outage_id,
                })
                await self._notify_health("ready", reason)
                # The new receiver may fail while the ready callback is in flight.
                if self.ready:
                    return

    def _retry_delay(self, failures: int) -> float:
        if not failures:
            return 0.0
        return min(2.0 ** min(failures - 1, 4), 10.0) * random.uniform(0.9, 1.1)

    async def _discard_connection(self) -> None:
        connection = self._connection
        receiver, self._receiver_task = self._receiver_task, None
        if receiver is not None and not receiver.done():
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
        if connection is not None:
            try:
                await asyncio.wait_for(connection.close(), timeout=self._io_timeout_sec)
            except Exception:
                pass
        if self._connection is connection:
            self._connection = None

    async def _notify_health(self, status: str, reason: str) -> None:
        payload = {
            "provider": "doubao", "status": status, "reason": reason,
            "outage_id": self._outage_id, "failures": self._reconnect_attempts,
            "generation": self._generation, "planned": reason == "session_rotate",
        }
        self._observer.emit("perception", "realtime_asr_health", payload)
        if self._on_health_changed is not None:
            try:
                await asyncio.wait_for(self._on_health_changed(payload), timeout=self._io_timeout_sec)
            except Exception:
                logger.exception("ASR health callback failed status=%s", status)

    def _emit_io_timeout(self, operation: str) -> None:
        self._observer.emit(
            "perception",
            "realtime_asr_io_timeout",
            {
                "provider": "doubao",
                "operation": operation,
                "timeout_sec": self._io_timeout_sec,
            },
        )


__all__ = [
    "DoubaoAsrError",
    "DoubaoAsrSession",
    "DoubaoConnection",
    "DoubaoServerResponse",
    "DoubaoWebSocketConnection",
    "as_int",
    "build_request_payload",
    "decode_server_response",
    "encode_audio_request",
    "encode_full_client_request",
    "full_text",
    "utterances",
]
