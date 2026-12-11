# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded caches and shared embedding work without holding locks over I/O."""
from __future__ import annotations

import asyncio
import json
import math
from collections import OrderedDict
from utils.timing import latency_span
from main_agent.memory.async_operations import AsyncOperations


class JsonLRU:
    def __init__(self, count, byte_limit):
        self.count, self.byte_limit = count, byte_limit
        self.values, self.bytes = OrderedDict(), 0

    def get(self, key):
        raw = self.values.get(key)
        if raw is None:
            return None
        self.values.move_to_end(key)
        return json.loads(raw)

    def put(self, key, value):
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
        old = self.values.pop(key, None)
        if old is not None:
            self.bytes -= len(old)
        if len(raw) > self.byte_limit:
            return
        self.values[key] = raw
        self.bytes += len(raw)
        while self.values and (len(self.values) > self.count or self.bytes > self.byte_limit):
            self.bytes -= len(self.values.popitem(last=False)[1])


class ObjectEmbeddings:
    def __init__(self, client, dimension, byte_limit, timeout, batch_size=64):
        self.client, self.dimension, self.timeout = client, dimension, timeout
        self.batch_size = batch_size
        self.cache = JsonLRU(2048, byte_limit)
        self.pending, self.tasks = {}, set()
        self._operations = AsyncOperations()
        self._next_slot = 0

    async def vectors(self, texts):
        futures, missing = {}, []
        loop = asyncio.get_running_loop()
        for text in dict.fromkeys(texts):
            cached = self.cache.get(text)
            if cached is not None:
                future = loop.create_future()
                future.set_result(cached)
            elif text in self.pending:
                future = self.pending[text]
            else:
                future = self.pending[text] = loop.create_future()
                # A timed-out caller may no longer be waiting when the batch fails.
                future.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
                missing.append(text)
            futures[text] = future
        for offset in range(0, len(missing), self.batch_size):
            task = asyncio.create_task(self._fill(missing[offset:offset+self.batch_size]))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
        return await asyncio.gather(*(asyncio.shield(futures[text]) for text in texts))

    async def _fill(self, texts):
        try:
            preferred = [str(self._next_slot % 2), str((self._next_slot + 1) % 2)]
            self._next_slot += 1
            slot = next((key for key in preferred if key not in self._operations.tasks
                         or self._operations.tasks[key].done()), preferred[0])
            async def embed():
                with latency_span("memory.objects.embedding", text_count=len(texts)):
                    return await self.client.embed(texts)
            response = await self._operations.run(slot, embed, self.timeout)
            vectors = [[float(v) for v in vector] for vector in response.embeddings]
            if len(vectors) != len(texts) or any(len(v) != self.dimension or not all(map(math.isfinite, v)) for v in vectors):
                raise ValueError("invalid object embeddings")
            for text, vector in zip(texts, vectors):
                self.cache.put(text, vector)
                self.pending.pop(text).set_result(vector)
        except BaseException as exc:
            for text in texts:
                future = self.pending.pop(text, None)
                if future is not None and not future.done():
                    if isinstance(exc, asyncio.CancelledError):
                        future.cancel()
                    else:
                        future.set_exception(exc)

    async def close(self):
        for task in tuple(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.wait(tuple(self.tasks), timeout=1.0)
        await self._operations.close(timeout=1.0)
