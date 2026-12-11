# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Single-table SQLite adapter. Business callers use put/get/search only."""
from __future__ import annotations

import json
import asyncio
import inspect
import math
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Protocol

from main_agent.memory.objects.model import ObjectMemoryRecord


@dataclass(frozen=True)
class ObjectQuery:
    start_ms: int = 0
    end_ms: int = 2**63 - 1
    limit: int = 2048
    location_text: str | None = None
    coordinates: dict | None = None
    session_id: str | None = None
    text_query: str | None = None
    dense_threshold: float = 0.35
    visual_only: bool = False


@dataclass(frozen=True)
class ObjectUpdate:
    record_id: str
    expected_revision: int
    mutation_id: str
    record: ObjectMemoryRecord

    def validate(self, old):
        record = ObjectMemoryRecord.parse(self.record.to_dict())
        if (record.id != self.record_id or not self.mutation_id
                or record.last_mutation_id != self.mutation_id
                or record.revision != self.expected_revision + 1):
            raise ValueError("invalid object update")
        if old is None:
            return "conflict"
        if old.last_mutation_id == self.mutation_id:
            if old != record:
                raise RecordConflictError("mutation ID reused with different content")
            return "unchanged"
        if (old.revision != self.expected_revision or record.timestamp_ms < old.timestamp_ms
                or (record.last_seen_at_ms or 0) < (old.last_seen_at_ms or 0)
                or (old.first_seen_at_ms is not None and record.first_seen_at_ms != old.first_seen_at_ms)):
            return "conflict"
        return "updated"


class ObjectMemoryStore(Protocol):
    async def put(self, record: ObjectMemoryRecord) -> str: ...
    async def put_many(self, records: list[ObjectMemoryRecord]) -> dict: ...
    async def update_many(self, updates: list[ObjectUpdate]) -> dict: ...
    async def get(self, record_id: str) -> ObjectMemoryRecord | None: ...
    async def get_many(self, record_ids: list[str]) -> dict: ...
    async def search(self, request: ObjectQuery) -> dict: ...
    async def close(self) -> None: ...


class RecordConflictError(ValueError):
    pass


class ObjectStoreUnavailable(RuntimeError):
    """A remote operation or the derived index could not be confirmed."""


def object_text(record) -> str:
    row = record.to_dict() if isinstance(record, ObjectMemoryRecord) else record
    return " ".join(filter(None, (row["category"], row["description"], row.get("owner_name"))))


class AsyncSQLiteObjectMemoryStore:
    """Keep blocking SQLite work inside the adapter, including local test stores."""

    semantic_search = False

    def __init__(self, store):
        self._store = store

    def __getattr__(self, name):
        return getattr(self._store, name)

    async def put(self, record):
        return await asyncio.to_thread(self._store.put, record)

    async def put_many(self, records):
        # SQLite has no network round trips. Keep its per-record conflict contract.
        return {record.id: {"status": await self.put(record), "persisted": True} for record in records}

    async def get(self, record_id):
        return await asyncio.to_thread(self._store.get, record_id)

    async def update_many(self, updates):
        return await asyncio.to_thread(self._store.update_many, updates)

    async def get_many(self, record_ids):
        def read():
            return {key: row for key in record_ids if (row := self._store.get(key)) is not None}
        return await asyncio.to_thread(read)

    async def search(self, request):
        return await asyncio.to_thread(self._store.search, request)

    async def close(self):
        await asyncio.to_thread(self._store.close)


def async_object_store(store):
    if store is None or inspect.iscoroutinefunction(store.put):
        return store
    return AsyncSQLiteObjectMemoryStore(store)


def create_object_store(root, config, *, namespace: str | None = None):
    if not config.enabled:
        return None
    from main_agent.memory.storage.namespace import memory_namespace
    namespace = memory_namespace() if namespace is None else namespace
    if config.backend == "sqlite":
        return async_object_store(SQLiteObjectMemoryStore(
            config.database_path or Path(root) / "object_memories.sqlite3",
            namespace=namespace or config.environment_id or "default", config=config))
    if config.backend != "milvus":
        raise ValueError("memory.objects.backend must be sqlite or milvus")
    from main_agent.memory.storage.object_milvus import MilvusObjectMemoryStore
    return MilvusObjectMemoryStore(root_path=root, namespace=namespace, config=config)


class SQLiteObjectMemoryStore:
    def __init__(self, path: str | Path, *, namespace: str, config=None):
        if not namespace.strip():
            raise ValueError("object memory namespace is required")
        self.path, self.namespace, self.config = Path(path), namespace, config
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._closed = False
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS object_memories (
                namespace TEXT NOT NULL, id TEXT NOT NULL, category TEXT NOT NULL,
                description TEXT NOT NULL, location_text TEXT, image_refs TEXT NOT NULL,
                owner_subject_id TEXT, timestamp_ms INTEGER NOT NULL, source TEXT NOT NULL, owner_name TEXT,
                first_seen_at_ms INTEGER, last_seen_at_ms INTEGER, last_observation TEXT,
                revision INTEGER NOT NULL DEFAULT 1, last_mutation_id TEXT NOT NULL DEFAULT '',
                PRIMARY KEY(namespace,id))""")
            if "revision" not in {row["name"] for row in db.execute("PRAGMA table_info(object_memories)")}:
                raise ValueError("object database requires explicit upgrade: scripts/migrate_object_memory_v2.py")
            if "owner_name" not in {row["name"] for row in db.execute("PRAGMA table_info(object_memories)")}:
                db.execute("ALTER TABLE object_memories ADD COLUMN owner_name TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS object_memories_time ON object_memories(namespace,timestamp_ms)")

    @contextmanager
    def _connect(self):
        if self._closed:
            raise RuntimeError("object store is closed")
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _decode(row):
        if row is None:
            return None
        value = {key: row[key] for key in ObjectMemoryRecord.__dataclass_fields__}
        for key in ("image_refs", "source", "last_observation"):
            value[key] = json.loads(value[key]) if value[key] is not None else None
        return ObjectMemoryRecord.parse(value)

    def put(self, record: ObjectMemoryRecord) -> str:
        value = ObjectMemoryRecord.parse(record.to_dict()).to_dict()
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = self._decode(db.execute("SELECT * FROM object_memories WHERE namespace=? AND id=?",
                                         (self.namespace, value["id"])).fetchone())
            if old is not None:
                if old.to_dict() != value:
                    raise RecordConflictError("record ID already has different content")
                return "unchanged"
            for key in ("image_refs", "source", "last_observation"):
                value[key] = json.dumps(value[key], ensure_ascii=False, sort_keys=True)
            columns = ("namespace", *ObjectMemoryRecord.__dataclass_fields__)
            db.execute(f"INSERT INTO object_memories ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                       (self.namespace, *(value[key] for key in columns[1:])))
            return "saved"

    def update_many(self, updates):
        outcomes = {}
        if len({item.record_id for item in updates}) != len(updates):
            raise ValueError("duplicate update target")
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for update in updates:
                old = self._decode(db.execute("SELECT * FROM object_memories WHERE namespace=? AND id=?",
                                             (self.namespace, update.record_id)).fetchone())
                status = update.validate(old)
                if status == "updated":
                    value = update.record.to_dict()
                    for key in ("image_refs", "source", "last_observation"):
                        value[key] = json.dumps(value[key], ensure_ascii=False, sort_keys=True)
                    fields = [key for key in value if key != "id"]
                    db.execute("UPDATE object_memories SET " + ",".join(key+"=?" for key in fields)
                               + " WHERE namespace=? AND id=?",
                               [*(value[key] for key in fields), self.namespace, update.record_id])
                outcomes[update.record_id] = {"status": status, "persisted": status != "conflict"}
        return outcomes

    def get(self, record_id: str) -> ObjectMemoryRecord | None:
        with self._lock, self._connect() as db:
            return self._decode(db.execute("SELECT * FROM object_memories WHERE namespace=? AND id=?",
                                           (self.namespace, record_id)).fetchone())

    def search(self, request: ObjectQuery) -> dict:
        if not isinstance(request, ObjectQuery) or request.limit <= 0 or request.start_ms >= request.end_ms:
            raise ValueError("invalid object query")
        clock = "last_seen_at_ms" if request.visual_only else "max(timestamp_ms,coalesce(last_seen_at_ms,0))"
        clauses = ["namespace=?", f"{clock}>=?", "max(timestamp_ms,coalesce(last_seen_at_ms,0))<?"]
        values = [self.namespace, request.start_ms, request.end_ms]
        if request.session_id is not None:
            source = "last_observation" if request.visual_only else "source"
            clauses.append(f"json_extract({source},'$.session_id')=?")
            values.append(request.session_id)
        if request.location_text:
            clauses.append("instr(lower(coalesce(location_text,'')),lower(?))>0")
            values.append(request.location_text)
        with self._lock, self._connect() as db:
            if request.coordinates is not None:
                point = request.coordinates
                def distance(source):
                    location = (json.loads(source or "null") or {}).get("capture_location") or {}
                    pose = location.get("observer_pose") or location.get("pose") or {}
                    if (location.get("valid") is not True or location.get("map_id") != point["map_id"]
                            or location.get("coordinate_frame") != point["coordinate_frame"]):
                        return None
                    try:
                        result = math.hypot(float(pose["x_m"]) - point["x"], float(pose["y_m"]) - point["y"])
                        return result if math.isfinite(result) else None
                    except (KeyError, TypeError, ValueError):
                        return None
                db.create_function("capture_distance", 1, distance)
                clauses.append("capture_distance(last_observation)<=?")
                values.append(point["radius_m"])
            rows = db.execute("SELECT * FROM object_memories WHERE " + " AND ".join(clauses)
                              + f" ORDER BY {clock} DESC,id LIMIT ?", (*values, request.limit + 1)).fetchall()
            return {"records": [self._decode(row).to_dict() for row in rows[:request.limit]],
                    "truncated": len(rows) > request.limit}

    def close(self):
        with self._lock:
            self._closed = True
