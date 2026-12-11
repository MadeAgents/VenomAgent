# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import deque
from dataclasses import asdict, is_dataclass
from typing import Any, Iterable, Mapping


def to_jsonable(value: Any) -> Any:
    """Convert observability values to stable, bounded JSON-compatible data."""
    if hasattr(value, "model_dump"):
        try:
            return to_jsonable(value.model_dump(mode="json"))
        except Exception:
            try:
                return to_jsonable(value.model_dump(mode="python"))
            except Exception:
                return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        try:
            return to_jsonable(asdict(value))
        except Exception:
            return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"type": "bytes", "length": len(value)}
    if _is_numpy_array(value):
        return {
            "type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Iterable):
        try:
            return [to_jsonable(item) for item in value]
        except (TypeError, ValueError):
            pass
    return str(value)


def _is_numpy_array(value: Any) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype")
