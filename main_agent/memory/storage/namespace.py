# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path

from config.memory_namespace import MEMORY_NAMESPACE_ENV, memory_namespace


def namespaced_memory_root(default: str | Path = "data/memory") -> Path:
    """Resolve MEMORY_ROOT, falling back to a namespace-specific directory."""
    configured = str(os.environ.get("MEMORY_ROOT") or "").strip()
    if configured:
        return Path(configured)
    namespace = memory_namespace()
    root = Path(default)
    return root / namespace if namespace else root


def namespaced_collection(env_name: str, default: str) -> str:
    """Resolve an explicit collection name or suffix its default by namespace."""
    configured = str(os.environ.get(env_name) or "").strip()
    if configured:
        return configured
    namespace = memory_namespace()
    if not namespace:
        return default
    return f"{default}_{namespace.replace('-', '_')}"
