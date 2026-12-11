# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Local CosyVoice adapter with complete and incremental PCM interfaces."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
from typing import Literal

import httpx
from websockets.asyncio.client import connect

from .text_chunks import coalesce_speech_text


class LocalCosyVoiceTTS:
    sample_rate = 24000
    supports_chunked_audio = True

    def __init__(
        self, base_url: str, *, voice: str = "Ethan",
        mode: Literal["nonstream", "audio_stream", "text_stream"] = "nonstream",
    ) -> None:
        if mode not in {"nonstream", "audio_stream", "text_stream"}:
            raise ValueError(f"Unsupported CosyVoice mode: {mode!r}")
        url = str(base_url or "").strip().rstrip("/")
        parsed = httpx.URL(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.host
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "Local TTS requires an HTTP(S) base_url with a host and no query or fragment"
            )
        self._mode = mode
        self._url = f"{url}/{'inference_tts' if mode == 'nonstream' else 'inference_tts_stream'}"
        ws_base = parsed.copy_with(scheme="wss" if parsed.scheme == "https" else "ws")
        self._text_stream_url = f"{str(ws_base).rstrip('/')}/inference_tts_text_stream"
        self.supports_text_stream = mode == "text_stream"
        self._voice = voice
        self.last_latency_ms = 0.0
        self.last_first_audio_delay_ms: float | None = None

    @property
    def voice(self) -> str:
        return self._voice

    def set_voice(self, voice: str) -> None:
        # This endpoint uses its server-side reference voice, not Qwen voice IDs.
        self._voice = voice

    async def synthesize_text_stream(
        self, texts: AsyncIterator[str], *, chunked: bool = True,
    ) -> AsyncIterator[bytes]:
        """Send text and receive PCM concurrently on one utterance connection.

        G1 callers can request complete PCM to retain their existing PlayStream
        behavior. Browser callers receive aligned 100ms blocks as they arrive.
        """
        self.last_first_audio_delay_ms = None
        self.last_latency_ms = 0.0
        first = await anext(texts, None)
        if first is None:
            return
        started = time.perf_counter()
        pcm = bytearray()
        total = 0
        sender = receiver = None
        completed = False
        try:
            async with connect(
                self._text_stream_url, open_timeout=10, close_timeout=2,
                max_size=2**20, max_queue=8,
            ) as ws:
                try:
                    await ws.send(json.dumps({"type": "start"}))
                    ready = json.loads(await asyncio.wait_for(ws.recv(), 15))
                    if ready != {"type": "ready", "sample_rate": self.sample_rate, "channels": 1, "format": "pcm_s16le"}:
                        raise ValueError(f"Unexpected CosyVoice stream metadata: {ready}")

                    async def send_text() -> None:
                        async def send(fragment: str) -> None:
                            for offset in range(0, len(fragment), 4096):
                                await ws.send(json.dumps({"type": "text", "text": fragment[offset:offset + 4096]}, ensure_ascii=False))

                        async def all_texts():
                            count = len(first)
                            if count > 20000:
                                raise ValueError("CosyVoice utterance exceeds 20000 characters")
                            yield first
                            async for fragment in texts:
                                count += len(fragment)
                                if count > 20000:
                                    raise ValueError("CosyVoice utterance exceeds 20000 characters")
                                yield fragment

                        async with aclosing(all_texts()) as source:
                            async with aclosing(coalesce_speech_text(source)) as fragments:
                                async for fragment in fragments:
                                    await send(fragment)
                        await ws.send(json.dumps({"type": "end"}))

                    sender = asyncio.create_task(send_text())
                    while True:
                        receiver = asyncio.create_task(asyncio.wait_for(ws.recv(), 180))
                        # A producer failure must stop reception immediately,
                        # including when no audio has been received yet.
                        if not sender.done():
                            await asyncio.wait({receiver, sender}, return_when=asyncio.FIRST_COMPLETED)
                        if sender.done():
                            sender.result()
                        message = await receiver
                        if isinstance(message, bytes):
                            if not message or len(message) % 2 or message.startswith((b"RIFF", b"OggS")):
                                raise ValueError("CosyVoice returned invalid raw PCM16")
                            if self.last_first_audio_delay_ms is None:
                                self.last_first_audio_delay_ms = (time.perf_counter() - started) * 1000
                            total += len(message)
                            pcm.extend(message)
                            if chunked:
                                while len(pcm) >= 4800:
                                    yield bytes(pcm[:4800])
                                    del pcm[:4800]
                        else:
                            status = json.loads(message)
                            if status.get("type") != "done":
                                raise ValueError(f"CosyVoice text stream failed: {status}")
                            if not sender.done() or not total:
                                raise ValueError("CosyVoice stream ended before text completion or without audio")
                            sender.result()
                            completed = True
                            if pcm:
                                yield bytes(pcm)
                            break
                finally:
                    for task in (sender, receiver):
                        if task is not None and not task.done():
                            task.cancel()
                    await asyncio.gather(*(task for task in (sender, receiver) if task is not None), return_exceptions=True)
                    if not completed:
                        with suppress(Exception):
                            await asyncio.wait_for(ws.send(json.dumps({"type": "cancel"})), 1)
        finally:
            self.last_latency_ms = (time.perf_counter() - started) * 1000

    def synthesize(self, text: str) -> bytes:
        self.last_first_audio_delay_ms = None
        self.last_latency_ms = 0.0
        if not text.strip():
            return b""
        started = time.perf_counter()
        first_audio_delay_ms = None
        chunks: list[bytes] = []
        try:
            # Each sentence owns its client; the existing caller synthesizes
            # sentences concurrently and emits them in their original order.
            with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
                with client.stream(
                    "POST", self._url, data={"tts_text": text}
                ) as response:
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()
                    if "json" in content_type or "text/" in content_type:
                        raise ValueError("Local TTS returned text instead of PCM audio")
                    for chunk in response.iter_bytes():
                        if chunk:
                            if first_audio_delay_ms is None:
                                first_audio_delay_ms = (
                                    time.perf_counter() - started
                                ) * 1000
                            chunks.append(chunk)
            pcm = b"".join(chunks)
            if not pcm or len(pcm) % 2:
                raise ValueError("Local TTS returned empty or incomplete PCM16 audio")
            if pcm.startswith(b"RIFF") or pcm.startswith(b"OggS"):
                raise ValueError(
                    "Local TTS must return raw PCM16, not an audio container"
                )
            return pcm
        finally:
            self.last_latency_ms = (time.perf_counter() - started) * 1000
            self.last_first_audio_delay_ms = first_audio_delay_ms

    async def synthesize_stream(self, text: str, *, chunked: bool = False) -> AsyncIterator[bytes]:
        """Yield a complete sentence for G1, or aligned 100ms PCM for browsers.

        HTTP response chunks are transport fragments, not semantic audio
        segments.  Forwarding each fragment to the G1 adapter turns every
        piece into a separate PlayStream call and inserts hardware startup
        overhead throughout the sentence.
        """
        chunked = chunked and self._mode != "nonstream"
        self.last_first_audio_delay_ms = None
        self.last_latency_ms = 0.0
        if not text.strip():
            return
        started = time.perf_counter()
        pcm = bytearray()
        total_bytes = 0
        header_checked = False
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
                async with client.stream("POST", self._url, data={"tts_text": text}) as response:
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()
                    if "json" in content_type or "text/" in content_type:
                        raise ValueError("Local TTS returned text instead of PCM audio")
                    async for chunk in response.aiter_bytes():
                        if not chunk:
                            continue
                        if self.last_first_audio_delay_ms is None:
                            self.last_first_audio_delay_ms = (time.perf_counter() - started) * 1000
                        pcm.extend(chunk)
                        total_bytes += len(chunk)
                        if not header_checked and len(pcm) >= 4:
                            if pcm.startswith((b"RIFF", b"OggS")):
                                raise ValueError("Local TTS must return raw PCM16, not an audio container")
                            header_checked = True
                        if chunked and header_checked:
                            while len(pcm) >= 4800:
                                yield bytes(pcm[:4800])
                                del pcm[:4800]
            if not total_bytes or total_bytes % 2:
                raise ValueError("Local TTS returned empty or incomplete PCM16 audio")
            if pcm:
                yield bytes(pcm)
        finally:
            self.last_latency_ms = (time.perf_counter() - started) * 1000
