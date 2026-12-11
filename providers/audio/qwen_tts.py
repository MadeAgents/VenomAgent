# Copyright 2026 OPPO
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen realtime TTS with one cancellable WebSocket per utterance."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import threading
import time
import uuid
from collections.abc import AsyncIterator
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import dashscope
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from utils.media_encoding import pcm_to_wav
from utils.observer import emit_event
from .text_chunks import coalesce_speech_text

_LIMITERS = {}
_LIMITER_LOCK = threading.Lock()


def _number(name, value, default, cast=float):
    result = cast(os.environ.get(name, default) if value is None else value)
    if result <= 0:
        raise ValueError(f'{name} must be positive')
    return result


class QwenTTS:
    supports_chunked_audio = True
    supports_utterance_stream = True

    def __init__(self, api_key: str | None = None, model='qwen3-tts-flash-realtime',
                 voice='Cherry', sample_rate=24000, synthesis_timeout_s=None,
                 connect_timeout_s=None, total_timeout_s=None, max_concurrent=None,
                 connect_retries=None, url=None,
                 mode: Literal["nonstream", "audio_stream", "text_stream"] = "text_stream"):
        if mode not in {"nonstream", "audio_stream", "text_stream"}:
            raise ValueError(f"Unsupported Qwen TTS mode: {mode!r}")
        self._mode = mode
        self.supports_text_stream = mode == "text_stream"
        self.supports_utterance_stream = mode == "text_stream"
        self._api_key = api_key or os.environ.get('DASHSCOPE_API_KEY') or dashscope.api_key
        if not self._api_key:
            raise RuntimeError('DASHSCOPE_API_KEY not set')
        if sample_rate != 24000:
            raise ValueError('Qwen realtime PCM output requires sample_rate=24000')
        self._model, self._voice, self._sample_rate = model, voice, sample_rate
        self._synthesis_timeout_s = _number('QWEN_TTS_SYNTHESIS_TIMEOUT_SEC', synthesis_timeout_s, 30)
        self._connect_timeout_s = _number('QWEN_TTS_CONNECT_TIMEOUT_SEC', connect_timeout_s, 15)
        self.synthesis_budget_sec = _number('QWEN_TTS_TOTAL_TIMEOUT_SEC', total_timeout_s, 60)
        limit = _number('QWEN_TTS_MAX_CONCURRENT', max_concurrent, 2, int)
        self._connect_retries = int(os.environ.get('QWEN_TTS_CONNECT_RETRIES', '1')
                                    if connect_retries is None else connect_retries)
        if self._connect_retries < 0:
            raise ValueError('QWEN_TTS_CONNECT_RETRIES must be nonnegative')
        endpoint = url or os.environ.get('QWEN_TTS_URL') or 'wss://dashscope.aliyuncs.com/api-ws/v1/realtime'
        parts = urlsplit(endpoint)
        if parts.scheme not in {'ws', 'wss'} or not parts.netloc:
            raise ValueError('QWEN_TTS_URL must be a WebSocket URL')
        query = dict(parse_qsl(parts.query))
        query['model'] = model
        self._url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ''))
        # A thread semaphore works across local runner thread loops and backend sessions.
        with _LIMITER_LOCK:
            self._limiter = _LIMITERS.setdefault((self._api_key, limit), threading.BoundedSemaphore(limit))
        self.last_latency_ms = 0.0
        self.last_first_audio_delay_ms = None

    @property
    def voice(self):
        return self._voice

    def set_voice(self, voice):
        self._voice = voice

    @property
    def sample_rate(self):
        return self._sample_rate

    @staticmethod
    def _error(event):
        error = event.get('error') or event
        if not isinstance(error, dict):
            return RuntimeError(f'TTS service error: {error}')
        return RuntimeError(f"TTS service error: {error.get('code', '')}: {error.get('message', 'unknown error')}")

    async def _send(self, ws, kind, **fields):
        await ws.send(json.dumps({'event_id': 'event_' + uuid.uuid4().hex, 'type': kind, **fields}))

    async def _connect(self):
        for attempt in range(self._connect_retries + 1):
            ws = None
            try:
                async with asyncio.timeout(self._connect_timeout_s):
                    ws = await connect(self._url, additional_headers={'Authorization': 'Bearer ' + self._api_key},
                                       open_timeout=self._connect_timeout_s, close_timeout=2, max_size=16 * 1024 * 1024)
                    await self._send(ws, 'session.update', session={
                        'voice': self._voice, 'mode': 'server_commit', 'response_format': 'pcm', 'sample_rate': 24000})
                    while True:
                        event = json.loads(await ws.recv())
                        if event.get('type') == 'error':
                            raise self._error(event)
                        if event.get('type') == 'session.updated':
                            return ws
            except BaseException as exc:
                if ws is not None:
                    await ws.close()
                transient = isinstance(exc, (TimeoutError, OSError, ConnectionError, ConnectionClosed))
                if isinstance(exc, InvalidStatus):
                    transient = exc.response.status_code in {429, 500, 502, 503, 504}
                if not transient or attempt == self._connect_retries:
                    if isinstance(exc, TimeoutError):
                        raise TimeoutError(f'TTS connect/session setup exceeded {self._connect_timeout_s:g}s') from exc
                    raise
                emit_event('output', 'tts_connection_retry', {
                    'attempt': attempt + 1, 'error_type': type(exc).__name__, 'stage': 'connect'})
                await asyncio.sleep(0.2 * (2 ** attempt) + random.uniform(0, 0.1))
        raise RuntimeError('TTS connection attempts exhausted')

    async def synthesize_text_stream(self, texts: AsyncIterator[str], *, chunked=True) -> AsyncIterator[bytes]:
        """Send successive text fragments while receiving audio on one connection."""
        chunked = chunked and self._mode != "nonstream"
        started = time.perf_counter()
        self.last_first_audio_delay_ms = None
        acquired = False
        ws = producer = receiver = None
        pcm = bytearray()
        total_bytes = 0
        stage = 'input'
        source = coalesce_speech_text(texts.__aiter__())
        try:
            async with asyncio.timeout(self.synthesis_budget_sec):
                async for first_text in source:
                    if first_text.strip():
                        break
                else:
                    return
                stage = 'queue'
                while not self._limiter.acquire(blocking=False):
                    await asyncio.sleep(0.02)
                acquired = True
                stage = 'connect'
                ws = await self._connect()
                stage = 'synthesis'

                async def send_texts():
                    await self._send(ws, 'input_text_buffer.append', text=first_text)
                    async for text in source:
                        if text.strip():
                            await self._send(ws, 'input_text_buffer.append', text=text)
                    await self._send(ws, 'session.finish')

                producer = asyncio.create_task(send_texts(), name='qwen-tts-input')
                receiver = asyncio.create_task(ws.recv(), name='qwen-tts-receive')
                while True:
                    watched = {receiver}
                    if not producer.done():
                        watched.add(producer)
                    elif producer.exception() is not None:
                        raise producer.exception()
                    done, _ = await asyncio.wait(watched, timeout=self._synthesis_timeout_s,
                                                  return_when=asyncio.FIRST_COMPLETED)
                    if not done:
                        raise TimeoutError(f'TTS response idle for {self._synthesis_timeout_s:g}s')
                    if producer in done and producer.exception() is not None:
                        raise producer.exception()
                    if receiver not in done:
                        continue
                    event = json.loads(receiver.result())
                    receiver = None
                    kind = event.get('type')
                    if kind == 'error':
                        raise self._error(event)
                    if kind == 'session.finished':
                        await producer
                        break
                    if kind == 'response.audio.delta':
                        audio = base64.b64decode(event['delta'], validate=True)
                        if audio and self.last_first_audio_delay_ms is None:
                            self.last_first_audio_delay_ms = (time.perf_counter() - started) * 1000
                        total_bytes += len(audio)
                        pcm.extend(audio)
                        if chunked:
                            while len(pcm) >= 4800:
                                yield bytes(pcm[:4800])
                                del pcm[:4800]
                    receiver = asyncio.create_task(ws.recv(), name='qwen-tts-receive')
                if not total_bytes or total_bytes % 2:
                    raise ValueError('TTS returned empty or incomplete PCM16 audio')
                if pcm:
                    yield bytes(pcm)
        except TimeoutError as exc:
            if str(exc):
                raise
            raise TimeoutError(f'TTS total deadline {self.synthesis_budget_sec:g}s exceeded during {stage}') from exc
        finally:
            tasks = [task for task in (producer, receiver) if task is not None]
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                if ws is not None:
                    await ws.close()
            finally:
                close_source = getattr(source, 'aclose', None)
                try:
                    if close_source is not None:
                        await close_source()
                finally:
                    if acquired:
                        self._limiter.release()
                    self.last_latency_ms = (time.perf_counter() - started) * 1000

    async def synthesize_stream(self, text, *, chunked=False):
        if not text.strip():
            return
        async def source():
            yield text
        stream = self.synthesize_text_stream(source(), chunked=chunked)
        try:
            async for pcm in stream:
                yield pcm
        finally:
            await stream.aclose()

    def synthesize(self, text):
        if not text.strip():
            self.last_latency_ms = 0.0
            self.last_first_audio_delay_ms = None
            return b''
        async def collect():
            return b''.join([pcm async for pcm in self.synthesize_stream(text)])
        return asyncio.run(collect())

    def synthesize_wav(self, text):
        pcm = self.synthesize(text)
        return pcm_to_wav(pcm, sample_rate=self._sample_rate) if pcm else b''

    def synthesize_base64(self, text):
        return base64.b64encode(self.synthesize_wav(text)).decode('ascii')
