# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Single-writer object records with remote hybrid recall and local scalar indexes."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

from main_agent.memory.storage.object_cache import JsonLRU, ObjectEmbeddings
from main_agent.memory.async_operations import AsyncOperations, consume_result
from main_agent.memory.objects.config import ObjectMemoryConfig
from main_agent.memory.objects.model import ObjectMemoryRecord
from main_agent.memory.storage.objects import ObjectQuery, ObjectStoreUnavailable, RecordConflictError, object_text
from main_agent.memory.storage.object_index import RecentObjectIndex, FIELDS, canonical_json, content_hash, scalar_row
from utils.timing import latency_span


SCHEMA_VERSION = 2
TEXT_MAX = 16384
PAYLOAD_MAX = 65535
OUTPUT = ["namespace", "id", "payload_json", "content_hash", "embedding_revision", "schema_version"]


class MilvusObjectMemoryStore:
    semantic_search = True

    def __init__(self, *, root_path, namespace, config=None, client=None, embedding_client=None,
                 collection_name=None, dimension=None, embedding_revision=None, scan_batches=None):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,63}", namespace):
            raise ValueError("object MEMORY_NAMESPACE must use lowercase letters, digits and underscores")
        self.namespace, self.config = namespace, config or ObjectMemoryConfig()
        if min(self.config.batch_size, self.config.batch_bytes, self.config.recall_limit,
               self.config.storage_timeout_sec, self.config.query_timeout_sec, self.config.max_pending_writes) <= 0:
            raise ValueError("object storage budgets must be positive")
        from config import load_memory_runtime_config
        embedding = load_memory_runtime_config().embedding
        self.dimension = dimension or embedding.dimension
        self.revision = embedding_revision or hashlib.sha256(
            json.dumps([embedding.provider, embedding.model, self.dimension,
                        os.environ.get("EMBEDDING_BASE_URL", ""),
                        os.environ.get("MEMORY_OBJECT_EMBEDDING_REVISION", ""), "object-text-v2-owner"]).encode()).hexdigest()
        # Runtime configuration has one namespace. Version the default collection
        # so a schema upgrade cannot accidentally reopen an incompatible table.
        # Explicit names are reserved for migration tools and isolated tests.
        self.collection_name = collection_name or f"object_memories_v{SCHEMA_VERSION}_{namespace}"
        if collection_name is None:
            # Explicit overrides otherwise bypass namespace suffixes in the common helper.
            for name in ("MILVUS_COLLECTION", "MONGODB_FRAME_COLLECTION"):
                value = os.environ.get(name, "").strip()
                if value and not value.endswith("_" + namespace):
                    raise ValueError(f"{name} must retain the current device namespace suffix")
        from config import load_milvus_connection_config
        connection = load_milvus_connection_config()
        endpoint_key = hashlib.sha256(json.dumps([connection.uri, connection.db_name]).encode()).hexdigest()
        self._scope_base = [endpoint_key, self.collection_name, namespace, self.revision, SCHEMA_VERSION]
        self.index = RecentObjectIndex(Path(root_path) / "object_index.sqlite3", json.dumps(self._scope_base),
                                      timeout=self.config.storage_timeout_sec,
                                      max_pending=max(8, self.config.max_pending_writes))
        self.cache = JsonLRU(self.config.record_cache_size, self.config.record_cache_bytes)
        self._client, self._embedding_client = client, embedding_client
        self._own_client, self._own_embedding = client is None, embedding_client is None
        self._embedding = None
        self._scan_batches = scan_batches
        self._ready_task = None
        self._ready = False
        self._closed = False
        self._writes = set()
        self._stalled_writes = set()
        self._prepare_slots = asyncio.Semaphore(2)
        self._commit_queue = []
        self._committing = False
        self._sequence = 0
        self._read_consistency = "Strong"
        self._close_task = None
        self._closing = False
        self._recovery_task = None
        self._recovery_after = 0.0

    def _sid(self, record_id):
        return hashlib.sha256(json.dumps([self.namespace, record_id], separators=(",", ":")).encode()).hexdigest()

    async def ready(self):
        if self._closed or self._closing:
            raise RuntimeError("object store is closed")
        if self._ready:
            return
        if self._ready_task is None or self._ready_task.done() and (
                self._ready_task.cancelled() or self._ready_task.exception() is not None):
            self._ready_task = asyncio.create_task(self._initialize())
            self._ready_task.add_done_callback(consume_result)
        await self._wait(self._ready_task, self.config.storage_timeout_sec)

    async def _wait(self, task, timeout):
        done, _ = await asyncio.wait({task}, timeout=timeout)
        if not done:
            raise ObjectStoreUnavailable("object operation exceeded its deadline")
        return task.result()

    def _write_available(self):
        return (not self._closing and len(self._writes) < self.config.max_pending_writes
                and not any(not task.done() for task in self._stalled_writes))

    async def _wait_write(self, task):
        try:
            return await self._wait(task, self.config.storage_timeout_sec)
        except (ObjectStoreUnavailable, asyncio.CancelledError):
            if not task.done():
                self._stalled_writes.add(task)
                task.add_done_callback(self._stalled_writes.discard)
            raise

    async def _initialize(self):
        if self._client is None:
            from config import load_milvus_connection_config
            from pymilvus import AsyncMilvusClient
            self._client = AsyncMilvusClient(**load_milvus_connection_config().client_kwargs(),
                                              timeout=self.config.storage_timeout_sec)
        await self._ensure_collection()
        if self._embedding_client is None:
            from providers.llm import create_embedding_client_from_env
            self._embedding_client = create_embedding_client_from_env(allow_missing=False)
        if self._embedding is None:
            self._embedding = ObjectEmbeddings(self._embedding_client, self.dimension,
                self.config.embedding_cache_bytes, self.config.storage_timeout_sec, self.config.batch_size)
        # Strong startup read also validates the existing collection's model version.
        incompatible = await self._client.query(collection_name=self.collection_name,
            filter=f'namespace == {json.dumps(self.namespace)} and (schema_version != {SCHEMA_VERSION} or embedding_revision != {json.dumps(self.revision)})',
            output_fields=["id"], limit=1, consistency_level="Strong", timeout=self.config.storage_timeout_sec)
        if incompatible:
            raise ValueError("object collection contains an incompatible schema or embedding revision")
        if not await self.index.run(self.index.complete):
            await self.index.run(self._rebuild, timeout=120.0)
        self._ready = True

    async def _ensure_collection(self):
        from pymilvus import DataType, Function, FunctionType
        client = self._client
        timeout = self.config.storage_timeout_sec
        if not await client.has_collection(self.collection_name, timeout=timeout):
            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("storage_id", DataType.VARCHAR, is_primary=True, max_length=64)
            for name, length in (("namespace", 64), ("id", 36), ("session_id", 512),
                                 ("content_hash", 64), ("location_text_folded", TEXT_MAX),
                                 ("map_id", 512), ("coordinate_frame", 512), ("seen_session_id", 512), ("embedding_revision", 128),
                                 ("payload_json", PAYLOAD_MAX)):
                schema.add_field(name, DataType.VARCHAR, max_length=length)
            schema.add_field("timestamp_ms", DataType.INT64)
            schema.add_field("last_seen_at_ms", DataType.INT64)
            schema.add_field("revision", DataType.INT64)
            schema.add_field("schema_version", DataType.INT64)
            schema.add_field("has_capture_location", DataType.BOOL)
            schema.add_field("observer_x_m", DataType.DOUBLE)
            schema.add_field("observer_y_m", DataType.DOUBLE)
            schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX,
                             enable_analyzer=True, analyzer_params={"tokenizer": "jieba"})
            schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.dimension)
            schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
            schema.add_function(Function(name="object_bm25", function_type=FunctionType.BM25,
                                         input_field_names=["text"], output_field_names=["sparse_vector"]))
            indexes = client.prepare_index_params()
            indexes.add_index("dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
            indexes.add_index("sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25",
                              params={"inverted_index_algo": "DAAT_MAXSCORE"})
            for name in ("namespace", "timestamp_ms", "session_id"):
                indexes.add_index(name, index_type="INVERTED")
            await client.create_collection(collection_name=self.collection_name, schema=schema,
                                           index_params=indexes, timeout=timeout)
        info = await client.describe_collection(self.collection_name, timeout=timeout)
        fields = {f["name"]: f for f in info.get("fields", [])}
        required = set(FIELDS) | set(OUTPUT) | {"storage_id", "text", "dense_vector", "sparse_vector"}
        if not required <= fields.keys() or int(fields.get("dense_vector", {}).get("params", {}).get("dim", 0)) != self.dimension:
            raise ValueError("object Milvus collection schema mismatch; use scripts/migrate_object_memory_v2.py to upgrade explicitly")
        if not fields["storage_id"].get("is_primary") or info.get("auto_id"):
            raise ValueError("object collection requires application-assigned storage_id")
        # Recreated collections and changed endpoints must not reuse old local IDs.
        self.index.scope = json.dumps([*self._scope_base, info.get("collection_id")])
        await client.load_collection(self.collection_name, timeout=timeout)

    def _rebuild(self):
        def checked(batches):
            started = time.monotonic()
            for batch in batches:
                if time.monotonic() - started > 120:
                    raise ObjectStoreUnavailable("object index rebuild exceeded startup budget")
                for row in batch:
                    if row["namespace"] != self.namespace or row["embedding_revision"] != self.revision:
                        raise ValueError("object index scope mismatch")
                yield batch
        if self._scan_batches is not None:
            self.index.rebuild(checked(self._scan_batches()))
            return
        from config import load_milvus_connection_config
        from pymilvus import MilvusClient
        client = MilvusClient(**load_milvus_connection_config().client_kwargs(), timeout=self.config.storage_timeout_sec)
        iterator = None
        try:
            iterator = client.query_iterator(collection_name=self.collection_name, batch_size=1000,
                filter=f"namespace == {json.dumps(self.namespace)}",
                output_fields=[*FIELDS, "namespace", "embedding_revision"], consistency_level="Strong",
                timeout=self.config.storage_timeout_sec)
            def batches():
                while rows := iterator.next():
                    yield rows
            self.index.rebuild(checked(batches()))
        finally:
            if iterator is not None:
                iterator.close()
            client.close()

    async def _recover_pending(self):
        pending = await self.index.run(self.index.pending)
        if not pending:
            return
        records = await self._remote_get(list(pending), consistency="Strong")
        # Remote confirmation must not hold up writers. Only publish a result
        # if the same pending generation still exists after acquiring the gate.
        await self._acquire_commit(1)
        try:
            current = await self.index.run(self.index.pending)
            previous = await self.index.run(self.index.previous_hashes)
            rows = []
            for record in records.values():
                if current.get(record.id) != pending[record.id]:
                    continue
                if content_hash(record) != pending[record.id]:
                    if content_hash(record) == previous.get(record.id):
                        continue  # An old version does not confirm the update.
                    raise RecordConflictError("unconfirmed object write has different remote content")
                rows.append(scalar_row(record))
            if rows:
                await self.index.run(self.index.commit, rows)
            # Missing IDs remain pending. Only an identical write may retry.
        finally:
            self._release_commit()

    def _schedule_recovery(self):
        if (self._closing or time.monotonic() < self._recovery_after
                or self._recovery_task is not None and not self._recovery_task.done()):
            return
        async def recover():
            try:
                await self._recover_pending()
            except Exception:
                # Keep pending rows invisible; retry on a subsequent read.
                import logging
                logging.getLogger(__name__).warning("Object index recovery deferred", exc_info=True)
            finally:
                self._recovery_after = time.monotonic() + 1.0
        self._recovery_task = asyncio.create_task(recover())

    def _decode(self, row, *, cache=True):
        if row["namespace"] != self.namespace or row["embedding_revision"] != self.revision or row["schema_version"] != SCHEMA_VERSION:
            raise ValueError("object record scope or revision mismatch")
        record = ObjectMemoryRecord.parse(json.loads(row["payload_json"]))
        if record.id != row["id"] or content_hash(record) != row["content_hash"]:
            raise ValueError("object payload integrity mismatch")
        if cache:
            self._cache_record(record)
        return record

    def _cache_record(self, record):
        cached = self.cache.get(record.id)
        # An in-flight read may finish after a newer local commit.
        if cached is None or cached["revision"] <= record.revision:
            self.cache.put(record.id, record.to_dict())

    async def _remote_get(self, ids, *, consistency="Strong"):
        result = {}
        for offset in range(0, len(ids), 256):
            batch = ids[offset:offset+256]
            with latency_span("memory.objects.get", id_count=len(batch)):
                rows = await self._client.get(collection_name=self.collection_name,
                    ids=[self._sid(key) for key in batch], output_fields=OUTPUT,
                    consistency_level=consistency, timeout=self.config.storage_timeout_sec)
            for row in rows:
                record = self._decode(row)
                if record.id not in batch:
                    raise ValueError("unexpected object ID")
                result[record.id] = record
        return result

    async def get_many(self, record_ids):
        await self.ready()
        pending = await self.index.run(self.index.pending)
        result, missing = {}, []
        for key in dict.fromkeys(record_ids):
            cached = None if key in pending else self.cache.get(key)
            if cached is None:
                missing.append(key)
            else:
                result[key] = ObjectMemoryRecord.parse(cached)
        if missing:
            result.update(await self._remote_get(missing, consistency=self._read_consistency))
        return result

    async def get(self, record_id):
        return (await self.get_many([record_id])).get(record_id)

    def _row(self, record, vector):
        if vector and (len(vector) != self.dimension or not all(math.isfinite(float(v)) for v in vector)):
            raise ValueError("invalid prepared object vector")
        payload, text = canonical_json(record), object_text(record)
        scalar = scalar_row(record)
        row = dict(scalar, storage_id=self._sid(record.id), namespace=self.namespace, text=text,
                   payload_json=payload, dense_vector=vector, embedding_revision=self.revision,
                   schema_version=SCHEMA_VERSION)
        limits = {"text": TEXT_MAX, "payload_json": PAYLOAD_MAX, "location_text_folded": TEXT_MAX,
                  "session_id": 512, "seen_session_id": 512, "map_id": 512, "coordinate_frame": 512}
        if any(len(row[key].encode()) > maximum for key, maximum in limits.items()):
            raise ValueError("object record exceeds Milvus field capacity")
        return row

    async def prepare(self, records):
        await self.ready()
        # Validate capacity before paying for remote embedding.
        hashes = await self.index.run(self.index.hashes, [r.id for r in records])
        pending = await self.index.run(self.index.pending)
        missing = []
        for record in records:
            self._row(record, [])
            expected = hashes.get(record.id) or pending.get(record.id)
            if expected is not None and expected != content_hash(record):
                raise RecordConflictError("record ID already has different content")
            if record.id not in hashes or record.id in pending:
                missing.append(record)
        vectors = await self._embedding.vectors([object_text(row) for row in missing])
        by_id = {row.id: vector for row, vector in zip(missing, vectors)}
        # Already committed immutable rows are never sent again. The commit gate
        # rechecks their hashes; placeholders are discarded before upsert.
        return [by_id.get(row.id, [0.0] * self.dimension) for row in records]

    async def put(self, record):
        outcome = (await self.put_many([record], priority=0))[record.id]
        if not outcome["persisted"]:
            raise ObjectStoreUnavailable("object write is unconfirmed")
        return outcome["status"]

    async def put_many(self, records, *, prepared_vectors=None, priority=1):
        if self._closing:
            raise RuntimeError("object store is closing")
        await self.ready()
        if not self._write_available():
            raise ObjectStoreUnavailable("object write queue is full")
        records = [ObjectMemoryRecord.parse(r.to_dict()) for r in records]
        unique = {}
        for row in records:
            if row.id in unique and unique[row.id] != row:
                raise RecordConflictError("batch contains different content for one ID")
            unique[row.id] = row
        if len(unique) != len(records):
            prepared_vectors = None
        task = asyncio.create_task(self._write(list(unique.values()), prepared_vectors, priority))
        self._writes.add(task)
        task.add_done_callback(self._writes.discard)
        task.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        # Cancelling the caller cannot roll back a remote request. Let this task
        # finish updating the durable projection while the caller confirms by ID.
        return await self._wait_write(task)

    async def _acquire_commit(self, priority):
        import heapq
        if not self._committing:
            self._committing = True
            return
        future = asyncio.get_running_loop().create_future()
        self._sequence += 1
        heapq.heappush(self._commit_queue, (priority, self._sequence, future))
        try:
            await asyncio.wait_for(future, self.config.storage_timeout_sec)
        except BaseException:
            # A grant racing with cancellation still owns the gate.
            if future.done() and not future.cancelled():
                self._release_commit()
            else:
                future.cancel()
            raise

    async def update_many(self, updates):
        await self.ready()
        if not self._write_available():
            raise ObjectStoreUnavailable("object write queue is unavailable")
        if len({item.record_id for item in updates}) != len(updates):
            raise ValueError("duplicate update target")
        task = asyncio.create_task(self._update(list(updates)))
        self._writes.add(task)
        task.add_done_callback(self._writes.discard)
        task.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        return await self._wait_write(task)

    async def _update(self, updates):
        if not updates:
            return {}
        # Fetch and embed before the commit gate. Recheck changed versions inside
        # it, so slow model/network preparation cannot hold up unrelated writers.
        old_rows = await self._read_update_rows(updates)
        computed = {}
        changed_text = []
        for item in updates:
            old, _ = old_rows.get(item.record_id, (None, None))
            if item.validate(old) == "updated":
                self._row(item.record, [])
                if object_text(old) != object_text(item.record):
                    changed_text.append(item)
        if changed_text:
            values = await self._embedding.vectors([object_text(item.record) for item in changed_text])
            computed = {item.record_id: vector for item, vector in zip(changed_text, values)}
        await self._acquire_commit(1)
        try:
            hashes = await self.index.run(self.index.hashes, [item.record_id for item in updates])
            raced = [item for item in updates if hashes.get(item.record_id) != (
                content_hash(old_rows[item.record_id][0]) if item.record_id in old_rows else None)]
            if raced:
                refreshed = await self._read_update_rows(raced)
                for item in raced:
                    old_rows.pop(item.record_id, None)
                old_rows.update(refreshed)
            outcomes, changes, vectors, unchanged = {}, [], {}, []
            pending = await self.index.run(self.index.pending)
            for item in updates:
                old, vector = old_rows.get(item.record_id, (None, None))
                if item.record_id in pending and pending[item.record_id] != content_hash(item.record):
                    outcomes[item.record_id] = {"status": "conflict", "persisted": False}
                    continue
                status = item.validate(old)
                if (status == "updated" and object_text(old) != object_text(item.record)
                        and item.record_id not in computed):
                    status = "conflict"  # Target appeared/changed during preparation; retry with fresh evidence.
                if status == "unchanged":
                    unchanged.append(scalar_row(old))
                    self.cache.put(old.id, old.to_dict())
                outcomes[item.record_id] = {"status": status, "persisted": status == "unchanged"}
                if status == "updated":
                    self._row(item.record, [])
                    changes.append(item)
                    if object_text(old) == object_text(item.record):
                        vectors[item.record_id] = vector
                    else:
                        vectors[item.record_id] = computed[item.record_id]
            if unchanged:
                await self.index.run(self.index.commit, unchanged)
            batches, batch, size = [], [], 0
            for item in changes:
                row = self._row(item.record, vectors[item.record_id])
                length = len(json.dumps(row, ensure_ascii=False).encode())
                if batch and (len(batch) >= self.config.batch_size or size+length > self.config.batch_bytes):
                    batches.append(batch)
                    batch, size = [], 0
                batch.append(row)
                size += length
            if batch:
                batches.append(batch)
            for batch in batches:
                await self.index.run(self.index.prepare, [
                    {**row, "previous_hash": content_hash(old_rows[row["id"]][0])} for row in batch])
                try:
                    response = await self._client.upsert(collection_name=self.collection_name, data=batch,
                                                        timeout=self.config.storage_timeout_sec)
                    if isinstance(response, dict) and response.get("upsert_count", len(batch)) != len(batch):
                        raise ObjectStoreUnavailable("incomplete update acknowledgement")
                except Exception:
                    try:
                        confirmed = await self._remote_get([row["id"] for row in batch])
                    except Exception:
                        confirmed = {}
                    successful = [row for row in batch if row["id"] in confirmed
                                  and content_hash(confirmed[row["id"]]) == row["content_hash"]]
                else:
                    successful = batch
                for row in batch:
                    persisted = row in successful
                    outcomes[row["id"]] = {"status": "updated" if persisted else "unconfirmed", "persisted": persisted}
                    if persisted:
                        self.cache.put(row["id"], json.loads(row["payload_json"]))
                if successful:
                    await self.index.run(self.index.commit, successful)
            return outcomes
        finally:
            self._release_commit()

    async def _read_update_rows(self, updates):
        result = {}
        for offset in range(0, len(updates), self.config.batch_size):
            batch = updates[offset:offset+self.config.batch_size]
            rows = await self._client.get(collection_name=self.collection_name,
                ids=[self._sid(item.record_id) for item in batch], output_fields=[*OUTPUT, "dense_vector"],
                consistency_level="Strong", timeout=self.config.storage_timeout_sec)
            for row in rows:
                old = self._decode(row, cache=False)
                result[old.id] = (old, row["dense_vector"])
        return result

    def _release_commit(self):
        import heapq
        while self._commit_queue:
            _, _, future = heapq.heappop(self._commit_queue)
            if not future.done():
                future.set_result(None)
                return
        self._committing = False

    async def _write(self, records, vectors, priority):
        if not records:
            return {}
        hashes = await self.index.run(self.index.hashes, [r.id for r in records])
        pending = await self.index.run(self.index.pending)
        for record in records:
            expected = hashes.get(record.id) or pending.get(record.id)
            if expected is not None and expected != content_hash(record):
                raise RecordConflictError("record ID already has different content")
        if all(r.id in hashes and r.id not in pending for r in records):
            return {r.id: {"status": "unchanged", "persisted": True} for r in records}
        async with self._prepare_slots:
            if vectors is None:
                vectors = await self.prepare(records)
            if len(vectors) != len(records):
                raise ValueError("object vector count mismatch")
            rows = [self._row(record, vector) for record, vector in zip(records, vectors)]
        outcomes = {}
        # Recheck hashes inside the serialized commit, not just before embedding.
        await self._acquire_commit(priority)
        try:
            hashes = await self.index.run(self.index.hashes, [r.id for r in records])
            pending = await self.index.run(self.index.pending)
            new = []
            for row in rows:
                old = hashes.get(row["id"]) or pending.get(row["id"])
                if old is not None and old != row["content_hash"]:
                    raise RecordConflictError("record ID already has different content")
                if row["id"] in hashes and row["id"] not in pending:
                    outcomes[row["id"]] = {"status": "unchanged", "persisted": True}
                else:
                    new.append(row)
            batches, batch, size = [], [], 0
            for row in new:
                length = len(json.dumps(row, ensure_ascii=False).encode())
                if batch and (len(batch) >= self.config.batch_size or size+length > self.config.batch_bytes):
                    batches.append(batch)
                    batch, size = [], 0
                batch.append(row)
                size += length
            if batch:
                batches.append(batch)
            for batch in batches:
                await self.index.run(self.index.prepare, batch)
                try:
                    with latency_span("memory.objects.upsert", row_count=len(batch)):
                        response = await self._client.upsert(collection_name=self.collection_name, data=batch,
                                                             timeout=self.config.storage_timeout_sec)
                    if isinstance(response, dict) and response.get("upsert_count", len(batch)) != len(batch):
                        raise ObjectStoreUnavailable("object batch acknowledgement is incomplete")
                except Exception:
                    try:
                        confirmed = await self._remote_get([r["id"] for r in batch])
                    except Exception:
                        confirmed = {}
                    successful = []
                    for row in batch:
                        record = confirmed.get(row["id"])
                        if record is not None and content_hash(record) != row["content_hash"]:
                            raise RecordConflictError("remote object content conflicts with pending write")
                        if record is not None:
                            successful.append(row)
                        outcomes[row["id"]] = {"status": "saved" if record else "unconfirmed", "persisted": record is not None}
                    if successful:
                        await self.index.run(self.index.commit, successful)
                    continue
                for row in batch:
                    self.cache.put(row["id"], json.loads(row["payload_json"]))
                    outcomes[row["id"]] = {"status": "saved", "persisted": True}
                # AsyncMilvusClient records the mutation timestamp for Session.
                # A new client remains Strong until its first acknowledged write.
                self._read_consistency = "Session"
                try:
                    await self.index.run(self.index.commit, batch)
                except Exception:
                    for row in batch:
                        outcomes[row["id"]]["index_ready"] = False
            return outcomes
        finally:
            self._release_commit()

    async def search(self, request: ObjectQuery):
        await self.ready()
        if request.limit <= 0 or not 0 <= request.start_ms < request.end_ms:
            raise ValueError("invalid object query")
        if request.text_query:
            return await self._semantic_search(request)
        with latency_span("memory.objects.scalar", limit=request.limit):
            page = await self.search_candidates(request)
            loaded = await self.read_candidates(page["records"])
        return {"records": loaded["records"], "truncated": page["truncated"],
                "incomplete": page["incomplete"] or loaded["incomplete"]}

    async def search_candidates(self, request):
        """Local scalar candidates only; callers may union them before hydration."""
        await self.ready()
        if request.text_query:
            raise ValueError("candidate projection only supports scalar queries")
        page = await self.index.run(self.index.search_candidates, request, self.config.query_timeout_sec,
                                    timeout=self.config.query_timeout_sec)
        if page["incomplete"]:
            self._schedule_recovery()
        return page

    async def read_candidates(self, candidates):
        """Never attach a newer payload to an older location/time candidate."""
        await self.ready()
        candidates = {row["id"]: row for row in candidates}
        pending = await self.index.run(self.index.pending)
        ids = [key for key in candidates if key not in pending]
        rows = await self.get_many(ids) if ids else {}
        hashes = await self.index.run(self.index.hashes, ids)
        pending = await self.index.run(self.index.pending)
        result, incomplete = [], len(ids) != len(candidates)
        for key in ids:
            expected = candidates[key]["content_hash"]
            if key in pending or hashes.get(key) != expected:
                incomplete = True
                continue
            row = rows.get(key)
            if row is None:
                raise ObjectStoreUnavailable("object history is temporarily incomplete")
            if content_hash(row) != expected:
                incomplete = True
                continue
            result.append(row.to_dict())
        if pending:
            incomplete = True
            self._schedule_recovery()
        return {"records": result, "incomplete": incomplete}

    async def _semantic_search(self, request):
        clauses = [f"namespace == {json.dumps(self.namespace)}", f"timestamp_ms >= {request.start_ms}",
                   f"timestamp_ms < {request.end_ms}"]
        if request.session_id is not None:
            clauses.append(f"session_id == {json.dumps(request.session_id)}")
        if request.location_text or request.coordinates:
            raise ValueError("combined semantic and place queries are not supported")
        expr = " and ".join(clauses)
        limit = self.config.recall_limit
        async def search(field, data, metric):
            with latency_span("memory.objects.recall", field=field, limit=limit):
                result = await self._client.search(collection_name=self.collection_name, data=[data],
                    anns_field=field, filter=expr, limit=limit,
                    search_params={"metric_type": metric}, output_fields=["id", "timestamp_ms"],
                    consistency_level=self._read_consistency, timeout=self.config.storage_timeout_sec)
            return result[0] if result else []
        async def dense():
            try:
                vectors = await self._embedding.vectors([request.text_query])
            except Exception:
                return None
            return await search("dense_vector", vectors[0], "COSINE")
        dense_result, lexical = await asyncio.gather(dense(), search("sparse_vector", request.text_query, "BM25"))
        diagnostics = {"dense": "unavailable" if dense_result is None else "completed", "bm25": "completed",
                       "truncated": len(lexical) >= limit or len(dense_result or []) >= limit}
        scores, times, details = {}, {}, {}
        for label, hits in (("dense_score", dense_result or []), ("bm25_score", lexical)):
            selected = [hit for hit in hits if (float(hit.get("distance", hit.get("score", 0))) >= request.dense_threshold
                        if label == "dense_score" else float(hit.get("distance", hit.get("score", 0))) > 0)]
            for rank, hit in enumerate(selected, 1):
                row = hit.get("entity", hit)
                key = row["id"]
                scores[key] = scores.get(key, 0) + 1/(60+rank)
                times[key] = row["timestamp_ms"]
                details.setdefault(key, {})[label] = float(hit.get("distance", hit.get("score", 0)))
        pending = await self.index.run(self.index.pending)
        if pending:
            self._schedule_recovery()
        hashes = await self.index.run(self.index.hashes, list(scores))
        ids = [key for key in sorted(scores, key=lambda key: (-scores[key], -times[key], key))
               if key not in pending and key in hashes][:request.limit]
        loaded = await self.read_candidates([{"id": key, "content_hash": hashes[key]} for key in ids])
        records = {row["id"]: row for row in loaded["records"]}
        incomplete = bool(pending) or any(key not in hashes for key in scores) or loaded["incomplete"]
        diagnostics["incomplete"] = incomplete
        return {"records": [{**records[key], "match": {"status": "candidate", "requires_confirmation": True,
                    "retrieval": {"score": scores[key], **details[key]}}} for key in ids if key in records],
                "truncated": len(scores) > request.limit or diagnostics["truncated"], "incomplete": incomplete,
                "diagnostics": diagnostics}

    async def close(self):
        if self._close_task is None:
            self._closing = True
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self):
        self._closed = True
        tasks = {task for task in (self._ready_task, self._recovery_task, *self._writes)
                 if task is not None and not task.done()}
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=1.0)
            for task in pending:
                task.cancel()
                task.add_done_callback(consume_result)
            if pending:
                await asyncio.wait(pending, timeout=1.0)
        cleanup = AsyncOperations()
        closers = [self.index.aclose]
        if self._embedding:
            closers.append(self._embedding.close)
        if self._own_embedding and self._embedding_client:
            close = getattr(self._embedding_client, "aclose", None) or getattr(self._embedding_client, "close", None)
            if close:
                closers.append(close)
        if self._own_client and self._client:
            closers.append(self._client.close)
        results = await asyncio.gather(*(cleanup.run(str(i), close, 1.5)
                                        for i, close in enumerate(closers)), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                import logging
                logging.getLogger(__name__).warning("Object store cleanup incomplete: %r", result)
