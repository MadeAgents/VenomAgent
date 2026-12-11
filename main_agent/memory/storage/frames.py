# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from main_agent.memory.storage.namespace import namespaced_collection


@dataclass(frozen=True)
class FrameObject:
    frame_id: str
    chunk_id: str
    ts_ms: int
    content_type: str
    data: bytes


@dataclass(frozen=True)
class FrameWrite:
    frame_id: str
    chunk_id: str
    session_id: str
    ts_ms: int
    content_type: str
    data: bytes


class FrameStore(Protocol):
    async def put_many(self, frames: list[FrameWrite]) -> list[str]: ...

    async def get(self, image_ref: str) -> FrameObject | None: ...

    async def get_many(self, image_refs: list[str]) -> list[FrameObject]: ...

    async def close(self) -> None: ...


class MongoFrameStore:
    def __init__(
        self,
        *,
        uri: str,
        db_name: str = "venom",
        collection_name: str = "memory_frames",
        client: Any | None = None,
        collection: Any | None = None,
    ) -> None:
        if collection is not None:
            self._client = client
            self._collection = collection
        else:
            if client is None:
                from pymongo import AsyncMongoClient

                client = AsyncMongoClient(uri)
            self._client = client
            self._collection = client[db_name][collection_name]
        self._indexes_ready = False
        self._index_lock = asyncio.Lock()
        self._closed = False

    async def put_many(self, frames: list[FrameWrite]) -> list[str]:
        if not frames:
            return []
        await self._ensure_indexes()
        from pymongo import ReplaceOne

        operations = []
        image_refs: list[str] = []
        created_at = datetime.now(timezone.utc)
        for frame in frames:
            frame_id = str(frame.frame_id or "").strip()
            if not frame_id:
                raise ValueError("frame_id is required")
            image_bytes = bytes(frame.data)
            if not image_bytes:
                raise ValueError("frame data is required")
            operations.append(ReplaceOne(
                {"_id": frame_id},
                {
                    "_id": frame_id,
                    "chunk_id": str(frame.chunk_id or "").strip(),
                    "session_id": str(frame.session_id or "").strip(),
                    "ts_ms": int(frame.ts_ms or 0),
                    "content_type": str(frame.content_type or "image/jpeg").strip() or "image/jpeg",
                    "data": image_bytes,
                    "sha256": hashlib.sha256(image_bytes).hexdigest(),
                    "size_bytes": len(image_bytes),
                    "created_at": created_at,
                },
                upsert=True,
            ))
            image_refs.append(frame_id)
        await self._collection.bulk_write(operations, ordered=False)
        return image_refs

    async def get(self, image_ref: str) -> FrameObject | None:
        clean_ref = str(image_ref or "").strip()
        if not clean_ref:
            return None
        row = await self._collection.find_one({"_id": clean_ref})
        return _frame_object(row)

    async def get_many(self, image_refs: list[str]) -> list[FrameObject]:
        refs = _dedupe_refs(image_refs)
        if not refs:
            return []
        rows: dict[str, FrameObject] = {}
        async for row in self._collection.find({"_id": {"$in": refs}}):
            frame = _frame_object(row)
            if frame is not None:
                rows[frame.frame_id] = frame
        return [rows[ref] for ref in refs if ref in rows]

    async def _ensure_indexes(self) -> None:
        if self._indexes_ready:
            return
        async with self._index_lock:
            if self._indexes_ready:
                return
            await self._collection.create_index([("chunk_id", 1), ("ts_ms", 1)])
            await self._collection.create_index("created_at")
            self._indexes_ready = True

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._client is not None:
            await self._client.close()


class InMemoryFrameStore:
    def __init__(self) -> None:
        self.frames: dict[str, FrameObject] = {}
        self.put_many_calls: list[list[str]] = []
        self.get_many_calls: list[list[str]] = []
        self._closed = False

    async def put_many(self, frames: list[FrameWrite]) -> list[str]:
        refs: list[str] = []
        for item in frames:
            _ = item.session_id
            frame = FrameObject(
                frame_id=str(item.frame_id),
                chunk_id=str(item.chunk_id),
                ts_ms=int(item.ts_ms or 0),
                content_type=str(item.content_type or "image/jpeg"),
                data=bytes(item.data),
            )
            self.frames[frame.frame_id] = frame
            refs.append(frame.frame_id)
        self.put_many_calls.append(refs)
        return refs

    async def get(self, image_ref: str) -> FrameObject | None:
        return self.frames.get(str(image_ref or ""))

    async def get_many(self, image_refs: list[str]) -> list[FrameObject]:
        refs = _dedupe_refs(image_refs)
        self.get_many_calls.append(refs)
        return [self.frames[ref] for ref in refs if ref in self.frames]

    async def close(self) -> None:
        self._closed = True


class LocalFrameStore:
    """Embedded on-disk frame store (one SQLite file); needs no database service."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(self._path, check_same_thread=False)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS memory_frames ("
            "frame_id TEXT PRIMARY KEY, chunk_id TEXT NOT NULL, session_id TEXT NOT NULL, "
            "ts_ms INTEGER NOT NULL, content_type TEXT NOT NULL, data BLOB NOT NULL, "
            "sha256 TEXT NOT NULL, size_bytes INTEGER NOT NULL, created_at TEXT NOT NULL)"
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS memory_frames_chunk ON memory_frames (chunk_id, ts_ms)"
        )
        self._connection.commit()
        self._closed = False

    async def put_many(self, frames: list[FrameWrite]) -> list[str]:
        if not frames:
            return []
        rows = []
        created_at = datetime.now(timezone.utc).isoformat()
        for frame in frames:
            frame_id = str(frame.frame_id or "").strip()
            if not frame_id:
                raise ValueError("frame_id is required")
            image_bytes = bytes(frame.data)
            if not image_bytes:
                raise ValueError("frame data is required")
            rows.append((
                frame_id, str(frame.chunk_id or "").strip(), str(frame.session_id or "").strip(),
                int(frame.ts_ms or 0), str(frame.content_type or "image/jpeg").strip() or "image/jpeg",
                image_bytes, hashlib.sha256(image_bytes).hexdigest(), len(image_bytes), created_at,
            ))
        await asyncio.to_thread(self._write, rows)
        return [row[0] for row in rows]

    async def get(self, image_ref: str) -> FrameObject | None:
        found = await self.get_many([image_ref])
        return found[0] if found else None

    async def get_many(self, image_refs: list[str]) -> list[FrameObject]:
        refs = _dedupe_refs(image_refs)
        if not refs:
            return []
        rows = await asyncio.to_thread(self._read, refs)
        return [rows[ref] for ref in refs if ref in rows]

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            self._connection.close()

    def _write(self, rows: list[tuple]) -> None:
        with self._lock:
            self._connection.executemany(
                "INSERT OR REPLACE INTO memory_frames VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
            )
            self._connection.commit()

    def _read(self, refs: list[str]) -> dict[str, FrameObject]:
        found: dict[str, FrameObject] = {}
        with self._lock:
            for start in range(0, len(refs), 500):
                batch = refs[start:start + 500]
                marks = ",".join("?" * len(batch))
                cursor = self._connection.execute(
                    "SELECT frame_id, chunk_id, ts_ms, content_type, data FROM memory_frames "
                    f"WHERE frame_id IN ({marks})", batch,
                )
                for frame_id, chunk_id, ts_ms, content_type, data in cursor:
                    found[frame_id] = FrameObject(
                        frame_id=frame_id, chunk_id=chunk_id, ts_ms=int(ts_ms or 0),
                        content_type=content_type or "image/jpeg", data=bytes(data),
                    )
        return found


def create_frame_store_from_env() -> FrameStore:
    """MongoDB when configured (``MONGODB_URI``), otherwise the embedded on-disk store."""
    from config import frame_store_provider

    backend = frame_store_provider()
    if backend == "local":
        from main_agent.memory.storage.namespace import namespaced_memory_root

        return LocalFrameStore(namespaced_memory_root() / "frames.sqlite3")
    if backend != "mongodb":
        raise ValueError(f"Unsupported memory.frame_store.provider: {backend}")
    uri = str(os.environ.get("MONGODB_URI") or "").strip()
    if not uri:
        raise ValueError(
            "MONGODB_URI is required when memory.frame_store.provider=mongodb"
        )
    return MongoFrameStore(
        uri=uri,
        db_name=str(os.environ.get("MONGODB_DB") or "venom").strip(),
        collection_name=namespaced_collection("MONGODB_FRAME_COLLECTION", "memory_frames"),
    )


def _frame_object(row: Any) -> FrameObject | None:
    if not isinstance(row, dict):
        return None
    frame_id = str(row.get("_id") or "").strip()
    data = bytes(row.get("data") or b"")
    if not frame_id or not data:
        return None
    return FrameObject(
        frame_id=frame_id,
        chunk_id=str(row.get("chunk_id") or "").strip(),
        ts_ms=int(row.get("ts_ms") or 0),
        content_type=str(row.get("content_type") or "image/jpeg").strip() or "image/jpeg",
        data=data,
    )


def _dedupe_refs(values: list[str]) -> list[str]:
    refs: list[str] = []
    seen: set[str] = set()
    for value in values:
        ref = str(value or "").strip()
        if ref and ref not in seen:
            seen.add(ref)
            refs.append(ref)
    return refs
