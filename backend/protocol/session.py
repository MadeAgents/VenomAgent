# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Conversation lifecycle messages shared by all transports."""
from __future__ import annotations

from typing import Any


class SessionError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def session_id(package: dict[str, Any]) -> str:
    value = package.get("session_id", "default")
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise SessionError("invalid_session_id", "session_id must be a nonempty string of at most 256 characters")
    return value


def session_result(package: dict[str, Any], *, state: str = "", error: SessionError | None = None) -> dict[str, Any]:
    return {
        "type": "session_result", "action": str(package.get("type", "")).removeprefix("session_"),
        "session_id": package.get("session_id", "default"), "request_id": package.get("request_id", ""),
        "ok": error is None, "state": state,
        **({"error": error.code, "message": str(error)} if error else {}),
    }
