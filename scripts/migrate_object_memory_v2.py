# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Explicit object schema upgrade. Dry-run by default; stop the writer first.

python scripts/migrate_object_memory_v2.py sqlite --path data/objects.sqlite3 --apply
python scripts/migrate_object_memory_v2.py milvus --namespace device_a --source object_memories_device_a --target object_memories_v2_device_a --apply
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main_agent.memory.objects.model import ObjectMemoryRecord


def upgrade_sqlite(path, *, apply=False):
    path = Path(path).resolve(strict=True)
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        columns = {row["name"] for row in db.execute("PRAGMA table_info(object_memories)")}
        if "revision" in columns:
            return {"status": "already_v2"}
        rows = db.execute("SELECT * FROM object_memories").fetchall()
        converted = []
        for row in rows:
            value = {key: row[key] for key in row.keys() if key != "namespace"}
            for key in ("image_refs", "source"):
                value[key] = json.loads(value[key])
            converted.append((row["namespace"], ObjectMemoryRecord.parse(value)))
        if not apply:
            return {"status": "dry_run", "records": len(converted)}
        backup = path.with_name(path.name + ".pre-v2.bak")
        if backup.exists():
            raise FileExistsError(f"Backup already exists: {backup}")
        with sqlite3.connect(backup) as target:
            db.backup(target)
        db.execute("BEGIN IMMEDIATE")
        additions = {"owner_name": "TEXT", "first_seen_at_ms": "INTEGER", "last_seen_at_ms": "INTEGER",
                     "last_observation": "TEXT", "revision": "INTEGER NOT NULL DEFAULT 1",
                     "last_mutation_id": "TEXT NOT NULL DEFAULT ''"}
        for key, kind in additions.items():
            if key not in columns:
                db.execute(f"ALTER TABLE object_memories ADD COLUMN {key} {kind}")
        for namespace, record in converted:
            db.execute("UPDATE object_memories SET first_seen_at_ms=?,last_seen_at_ms=?,last_observation=? WHERE namespace=? AND id=?",
                (record.first_seen_at_ms, record.last_seen_at_ms, json.dumps(record.last_observation, ensure_ascii=False), namespace, record.id))
        return {"status": "upgraded", "records": len(converted), "backup": str(backup)}


async def upgrade_milvus(args):
    from config import load_milvus_connection_config
    from pymilvus import MilvusClient
    from main_agent.memory.storage.object_milvus import MilvusObjectMemoryStore
    from main_agent.memory.objects.config import ObjectMemoryConfig
    if args.source == args.target or not args.target.endswith("_" + args.namespace):
        raise ValueError("Use a new target collection retaining the namespace suffix")
    client = MilvusClient(**load_milvus_connection_config().client_kwargs())
    target, iterator, count = None, None, 0
    try:
        info = client.describe_collection(args.source)
        dimension = int(next(field for field in info["fields"] if field["name"] == "dense_vector")["params"]["dim"])
        iterator = client.query_iterator(collection_name=args.source, batch_size=128,
            filter=f"namespace == {json.dumps(args.namespace)}", consistency_level="Strong",
            output_fields=["id", "namespace", "payload_json", "content_hash", "schema_version", "embedding_revision", "dense_vector"])
        revision = None
        while batch := await asyncio.to_thread(iterator.next):
            records, vectors = [], []
            for row in batch:
                if row["schema_version"] != 1 or row["namespace"] != args.namespace:
                    raise ValueError("Source is not an isolated v1 collection")
                raw = json.loads(row["payload_json"])
                canonical = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                if hashlib.sha256(canonical.encode()).hexdigest() != row["content_hash"]:
                    raise ValueError("Source payload integrity mismatch")
                if revision is not None and row["embedding_revision"] != revision:
                    raise ValueError("Mixed source embedding revisions")
                revision = row["embedding_revision"]
                record = ObjectMemoryRecord.parse(raw)
                if record.id != row["id"] or len(row["dense_vector"]) != dimension:
                    raise ValueError("Invalid source ID/vector")
                records.append(record)
                vectors.append(row["dense_vector"])
            if args.apply:
                if target is None:
                    target = MilvusObjectMemoryStore(root_path=args.index_root, namespace=args.namespace,
                        collection_name=args.target, dimension=dimension, embedding_revision=revision,
                        config=ObjectMemoryConfig())
                outcomes = await target.put_many(records, prepared_vectors=vectors)
                if not all(item["persisted"] for item in outcomes.values()):
                    raise RuntimeError("Migration batch unconfirmed; source was not modified")
                check = await target._remote_get([record.id for record in records])
                if any(check.get(record.id) != record for record in records):
                    raise RuntimeError("Migration verification failed")
            count += len(records)
        return {"status": "copied" if args.apply else "dry_run", "records": count,
                "source_unchanged": True, "target": args.target, "embedding_revision": revision}
    finally:
        if iterator is not None:
            iterator.close()
        client.close()
        if target:
            await target.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="backend", required=True)
    local = commands.add_parser("sqlite")
    local.add_argument("--path", required=True)
    remote = commands.add_parser("milvus")
    remote.add_argument("--namespace", required=True)
    remote.add_argument("--source", required=True)
    remote.add_argument("--target", required=True)
    remote.add_argument("--index-root", default="data/object-migration-v2")
    for command in (local, remote):
        command.add_argument("--apply", action="store_true", help="Apply after stopping all writers")
    args = parser.parse_args()
    result = upgrade_sqlite(args.path, apply=args.apply) if args.backend == "sqlite" else asyncio.run(upgrade_milvus(args))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
