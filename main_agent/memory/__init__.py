# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Memory owned by AgentSession: shared backend and independent session workers.

Keep exports lazy: models and storage helpers must be importable without loading
Runtime, perception, or model clients.
"""
from importlib import import_module

_EXPORTS = {
    "MemoryService": ".service",
    "SharedMemoryView": ".contracts",
    "MemoryBackend": ".backend",
    "create_memory_backend": ".factory",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
