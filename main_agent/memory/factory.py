# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Construct factory-owned memory resources without coupling them to host I/O."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .backend import MemoryBackend


def create_memory_backend(
    root_path: str | Path,
    *,
    backend: str = "milvus",
    maintain_facts: bool = True,
    namespace: str | None = None,
) -> MemoryBackend:
    """Create one shared engine; its owning AgentSessionFactory closes it."""
    root = Path(root_path)
    storage_namespace = "session_" + hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:32] if namespace is not None else None
    if backend == "local":
        from .storage.json import LocalJsonMemoryStore
        memory = MemoryBackend(root_path=root, store=LocalJsonMemoryStore(root / "chunks"), storage_namespace=storage_namespace)
    elif backend == "milvus":
        if namespace is not None:
            from .storage.milvus import MilvusMemoryStore
            collection = storage_namespace
            memory = MemoryBackend(root_path=root, store=MilvusMemoryStore(
                root_path=root / "chunks", collection_name=collection), storage_namespace=storage_namespace)
        else:
            memory = MemoryBackend(root_path=root)
    else:
        raise ValueError("memory_backend must be local or milvus")
    if maintain_facts:
        memory.start_fact_maintenance()
    return memory


def session_state_root(memory_root: Path, session_id: str) -> Path:
    """Separate per-session spools/state; preserve the default session's path."""
    if session_id == "default":
        return memory_root / "agent_persona"
    key = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return memory_root / "session_state" / key
