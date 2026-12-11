# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Owner supplied content readers, writers and change feeds.

This registry stores capabilities, not a second copy of their content. A writer
must return only after its update is visible to its reader. Persistence is a
separate, explicitly reported property.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from copy import deepcopy

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ContentWriteResult:
    value: Any = None
    # Owners report actual commits. Merely queuing work is not a change.
    changed: bool = False
    ref: str = ""
    session_id: str = "default"
    revision: int | str | None = None
    persisted: bool | None = None


@dataclass
class _Source:
    reader: Callable
    writer: Callable | None = None
    watch: Callable | None = None
    unsubscribe: Callable | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    description: str = ""
    schema: dict = field(default_factory=dict)
    options_schema: dict = field(default_factory=dict)
    notifications: int = 0
    notified_refs: OrderedDict[tuple[str, str], int] = field(default_factory=OrderedDict)


class ContentRegistry:
    def __init__(self) -> None:
        self._sources: dict[str, _Source] = {}
        self._closed = False


    def register(self, name: str, reader: Callable, writer: Callable | None = None,
                 *, watch: Callable | None = None, description: str = "", schema: dict | None = None,
                 options_schema: dict | None = None) -> Callable[[], None]:
        self._ensure_open()
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("Content source requires a non-empty, trimmed name")
        if name in self._sources:
            raise ValueError(f"Content source already registered: {name}")
        if not callable(reader) or writer is not None and not callable(writer):
            raise TypeError("Content reader and optional writer must be callable")
        if watch is not None and not callable(watch):
            raise TypeError("Content watch must be callable")
        source = _Source(reader, writer, watch, description=description,
                         schema=deepcopy(schema or {}), options_schema=deepcopy(options_schema or {}))
        self._sources[name] = source

        def unregister() -> None:
            if self._sources.get(name) is not source:
                return
            del self._sources[name]
            if source.unsubscribe is not None:
                source.unsubscribe()

        def changed(**metadata) -> None:
            # A detached owner may still finish a background operation.
            if not self._closed and self._sources.get(name) is source:
                self.notify(name, **metadata)

        try:
            if watch is not None:
                cleanup = watch(changed)
                if cleanup is not None and (not callable(cleanup) or inspect.iscoroutinefunction(cleanup)):
                    if inspect.iscoroutine(cleanup):
                        cleanup.close()
                    raise TypeError("Content watch must return a synchronous cleanup or None")
                source.unsubscribe = cleanup
        except BaseException:
            unregister()
            raise
        return unregister

    def bind_writer(self, name: str, writer: Callable) -> None:
        """Attach an owner writer during assembly of an existing read provider."""
        source = self._get(name)
        if source.writer is not None:
            raise ValueError(f"Content writer already registered: {name}")
        if not callable(writer):
            raise TypeError("Content writer must be callable")
        if source.lock.locked():
            raise RuntimeError("Cannot change a busy content provider")
        source.writer = writer

    def _get(self, name: str) -> _Source:
        self._ensure_open()
        try:
            return self._sources[name]
        except KeyError:
            raise ValueError(f"Unknown runtime content source: {name}") from None

    async def read(self, name: str, query: Mapping[str, Any] | None = None) -> Any:
        source = self._get(name)
        # Writable providers serialize protocol reads with protocol writes.
        # Direct owner updates still rely on the owner's snapshot contract.
        if source.writer is None:
            value = source.reader(dict(query or {}))
            return await value if inspect.isawaitable(value) else value
        async with source.lock:
            self._check_attached(name, source)
            value = source.reader(dict(query or {}))
            return await value if inspect.isawaitable(value) else value

    async def write(self, name: str, operation: Mapping[str, Any]) -> ContentWriteResult:
        source = self._get(name)
        if source.writer is None:
            raise PermissionError(f"Runtime content is read-only: {name}")
        async with source.lock:
            self._check_attached(name, source)
            notifications = source.notifications
            value = source.writer(dict(operation))
            value = await value if inspect.isawaitable(value) else value
        result = value if isinstance(value, ContentWriteResult) else ContentWriteResult(value=value)
        # A registered watch is the commit authority; never count its commit twice.
        if (result.changed and source.watch is None
                and source.notified_refs.get((result.session_id, result.ref), 0) <= notifications
                and not self._closed and self._sources.get(name) is source):
            self.notify(name, ref=result.ref, session_id=result.session_id,
                        revision=result.revision, persisted=result.persisted)
        return result

    def notify(self, name: str, *, ref: str = "", session_id: str = "default",
               revision: int | str | None = None, persisted: bool | None = None,
               data: Mapping[str, Any] | None = None, timestamp_ms: int | None = None) -> dict:
        source = self._get(name)
        source.notifications += 1
        key = session_id, ref
        source.notified_refs.pop(key, None)
        source.notified_refs[key] = source.notifications
        while len(source.notified_refs) > 256:
            source.notified_refs.popitem(last=False)
        # Internal commit metadata only. Content updates never emit an event.
        return {**dict(data or {}), "source": name, "revision": revision, "persisted": persisted,
                "session_id": session_id, "ref": ref}

    def describe(self, name, *, description=None, schema=None, options_schema=None):
        source = self._get(name)
        for key, value in (("description", description), ("schema", schema), ("options_schema", options_schema)):
            if value is not None:
                setattr(source, key, deepcopy(value))

    def catalog(self):
        return tuple({"kind": "content", "name": name, "description": source.description,
            "schema": deepcopy(source.schema), "options_schema": deepcopy(source.options_schema)}
            for name, source in self._sources.items())

    def snapshot(self) -> dict[str, dict[str, bool]]:
        return {name: {"readable": True, "writable": source.writer is not None,
                       "watched": source.watch is not None} for name, source in self._sources.items()}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        sources, self._sources = tuple(self._sources.values()), {}
        for source in sources:
            if source.unsubscribe is not None:
                try:
                    source.unsubscribe()
                except Exception:
                    logger.exception("Content owner cleanup failed")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Runtime content registry is closed")

    def _check_attached(self, name: str, source: _Source) -> None:
        self._ensure_open()
        if self._sources.get(name) is not source:
            raise RuntimeError(f"Content provider was detached: {name}")
