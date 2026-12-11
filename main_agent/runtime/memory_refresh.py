# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Event-invalidated automatic memory snapshots, owned by Runtime."""
from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, is_dataclass, replace
from typing import Any, Awaitable, Callable

from utils.telemetry import record_span
from .content.memory.snapshots import LongTermSnapshots, memory_scope


def _compact_query(query: dict[str, Any]) -> dict[str, Any]:
    # Automatic retrieval consumes faces, not image pixels. Do not pin old JPEGs.
    return {**query, "prefer_cached": False, "visual_frames": [
        {key: deepcopy(frame[key]) for key in (
            "faces", "image_uuid", "annotated_image_uuid", "source_ts", "capture_id") if key in frame}
        for frame in query.get("visual_frames") or () if isinstance(frame, dict)
    ], "identity_observations": deepcopy(query.get("identity_observations") or [])}


def _stale(value: Any) -> Any:
    value = deepcopy(value)
    if is_dataclass(value) and hasattr(value, "status"):
        value = replace(value, status="stale", error="Memory refresh unavailable; using the previous complete snapshot.")
    return value


@dataclass
class _Entry:
    query: dict[str, Any]
    query_key: tuple = ()
    task: asyncio.Task | None = None
    retry_at: float = 0.0
    failures: int = 0


class MemoryPrefill:
    """Cache complete views; never splice new summary coverage into old facts."""

    def __init__(self, loader: Callable[[dict[str, Any]], Awaitable[Any]], *, snapshots=None, limit: int = 16):
        self._loader = loader
        self.snapshots = snapshots if snapshots is not None else LongTermSnapshots()
        self._limit = limit
        self._entries: OrderedDict[tuple, _Entry] = OrderedDict()
        self._lock = asyncio.Lock()
        self._generation = 0
        self._closed = False

    def _entry(self, query: dict[str, Any]) -> _Entry:
        key = memory_scope(query)
        entry = self._entries.get(key)
        if entry is None:
            entry = _Entry(_compact_query(query), key)
            self._entries[key] = entry
        else:
            entry.query = _compact_query(query)
            self._entries.move_to_end(key)
        # In-flight reads remain owned until completion, even after a consumer leaves.
        for old_key, old in tuple(self._entries.items()):
            if len(self._entries) <= self._limit:
                break
            if old_key != key and old.task is None:
                del self._entries[old_key]
                self.snapshots.drop(old_key)
        return entry

    def _start(self, entry: _Entry) -> asyncio.Task | None:
        if self._closed or self.snapshots.entry(entry.query).generation == self._generation or time.monotonic() < entry.retry_at:
            return None
        if entry.task is None:
            entry.task = asyncio.create_task(self._read(entry), name="runtime-memory-prefill")
            entry.task.add_done_callback(self._consume)
        return entry.task

    @staticmethod
    def _consume(task: asyncio.Task) -> None:
        if not task.cancelled():
            task.exception()

    def prefetch(self, query: dict[str, Any]) -> None:
        if not self._closed:
            self._start(self._entry(query))

    def invalidate(self, reason: str, *, session_id: str = "") -> dict[str, Any] | None:
        if self._closed:
            return
        # Facts can be shared across sessions. Invalidate every scope, eagerly
        # warming only the latest matching scope; the others refresh on demand.
        self._generation += 1
        for entry in self._entries.values():
            entry.retry_at = 0.0
        record_span("brain.context.memory_invalidated", 0, attributes={
            "reason": reason, "memory_generation": self._generation, "session_id": session_id})
        for key, entry in reversed(self._entries.items()):
            if not session_id or key[0] == session_id:
                now_ms = int(time.time() * 1000)
                entry.query = {**entry.query, "now_ms": now_ms,
                               "trigger": {"kind": "memory_changed", "ts_ms": now_ms}}
                return dict(entry.query)
        return None

    async def get(self, query: dict[str, Any]) -> Any:
        entry = self._entry(query)
        started = time.perf_counter()
        hit = self.snapshots.entry(entry.query).value is not None and self.snapshots.entry(entry.query).generation == self._generation
        task = self._start(entry)
        if task is not None:
            # A cancelled turn must not cancel a refresh used by other triggers.
            value = await asyncio.shield(task)
        elif hit:
            value = self.snapshots.entry(entry.query).value
        else:
            value = _stale(self.snapshots.entry(entry.query).value) if self.snapshots.entry(entry.query).value is not None else self.snapshots.entry(entry.query).failure
        record_span("brain.context.memory_cache", (time.perf_counter() - started) * 1000,
                    attributes={"cache_hit": hit, "memory_generation": self._generation,
                                "input_id": str(query.get("input_id") or ""),
                                "session_id": str(query.get("session_id") or "default"),
                                "memory_read_id": str(getattr(value, "diagnostic_read_id", "") or ""),
                                "memory_status": str(getattr(value, "status", "") or "")})
        return deepcopy(value)

    async def _read(self, entry: _Entry) -> Any:
        try:
            while not self._closed:
                # MemoryContextProvider owns one backend in-flight slot. Serialize
                # distinct scopes as well as merging identical requests.
                async with self._lock:
                    generation = self._generation
                    result = await self._loader(dict(entry.query))
                if generation != self._generation:
                    continue  # Never publish a read predating a confirmed change.
                if getattr(result, "status", "completed") not in {"failed", "stale"}:
                    self.snapshots.publish(entry.query, result, generation=generation)
                    entry.failures = 0
                    entry.retry_at = 0.0
                    return result
                self.snapshots.publish(entry.query, result, failed=True)
                entry.failures += 1
                entry.retry_at = time.monotonic() + min(5.0, 0.25 * 2 ** min(entry.failures, 5))
                return _stale(self.snapshots.entry(entry.query).value) if self.snapshots.entry(entry.query).value is not None else result
        except Exception as exc:
            self.snapshots.publish(entry.query, {"status": "failed", "error": str(exc)}, failed=True)
            entry.failures += 1
            entry.retry_at = time.monotonic() + min(5.0, 0.25 * 2 ** min(entry.failures, 5))
            if self.snapshots.entry(entry.query).value is not None:
                return _stale(self.snapshots.entry(entry.query).value)
            raise
        finally:
            entry.task = None

    async def close(self) -> None:
        self._closed = True
        tasks = [e.task for e in self._entries.values() if e.task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._entries.clear()
