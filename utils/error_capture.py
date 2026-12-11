# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Agent-scoped runtime error capture for durable Monitor records."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import traceback
from pathlib import Path
from typing import Any
from uuid import uuid4

from .observer import emit_event
from .serialization import to_jsonable


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_AGENT_ROOTS = (
    (_PROJECT_ROOT / "main_agent").resolve(),
    (_PROJECT_ROOT / "providers").resolve(),
)
_MAX_STACK_CHARS = 32 * 1024
_HANDLER_LOCK = threading.Lock()
_HANDLER: "AgentErrorHandler | None" = None
_EMITTING = threading.local()


def _is_agent_path(value: str | os.PathLike[str] | None) -> bool:
    if not value:
        return False
    try:
        path = Path(value).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return any(path == root or root in path.parents for root in _AGENT_ROOTS)


def _relative_path(value: str | os.PathLike[str] | None) -> str:
    if not value:
        return ""
    try:
        return Path(value).resolve().relative_to(_PROJECT_ROOT).as_posix()
    except (OSError, RuntimeError, ValueError):
        return str(value)


def _exception_fields(
    exc: BaseException | None,
    *,
    fallback_file: str = "",
    fallback_line: int = 0,
    fallback_function: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    code = {
        "file": _relative_path(fallback_file),
        "line": int(fallback_line or 0),
        "function": fallback_function,
    }
    if exc is None:
        return {"type": "", "message": "", "stack": ""}, code

    rendered = "".join(
        traceback.TracebackException.from_exception(exc).format()
    )
    if len(rendered) > _MAX_STACK_CHARS:
        rendered = rendered[-_MAX_STACK_CHARS:]
        rendered = "[stack truncated]\n" + rendered

    trace = exc.__traceback__
    selected = None
    while trace is not None:
        frame = trace.tb_frame
        if _is_agent_path(frame.f_code.co_filename):
            selected = (frame.f_code.co_filename, trace.tb_lineno, frame.f_code.co_name)
        trace = trace.tb_next
    if selected is not None:
        code = {
            "file": _relative_path(selected[0]),
            "line": int(selected[1]),
            "function": selected[2],
        }
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "stack": rendered,
    }, code


def _fingerprint(
    *,
    node: str,
    message: str,
    exception_type: str,
    code: dict[str, Any],
) -> str:
    normalized = re.sub(r"\b(?:0x)?[0-9a-fA-F]{6,}\b", "<id>", message)
    value = "|".join((
        node,
        exception_type,
        str(code.get("file") or ""),
        str(code.get("line") or 0),
        normalized,
    ))
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:24]


def capture_agent_error(
    *,
    node: str,
    exc: BaseException | None = None,
    message: str = "",
    operation: str = "",
    component: str = "",
    impact: str = "degraded",
    handled: bool = True,
    call_id: str = "",
    tool_name: str = "",
    extra: dict[str, Any] | None = None,
    fallback_file: str = "",
    fallback_line: int = 0,
    fallback_function: str = "",
) -> str:
    """Persist one Agent runtime error without raising into the Agent path."""
    if getattr(_EMITTING, "active", False):
        return ""
    _EMITTING.active = True
    try:
        try:
            exception, code = _exception_fields(
                exc,
                fallback_file=fallback_file,
                fallback_line=fallback_line,
                fallback_function=fallback_function,
            )
            text = message or exception["message"] or exception["type"] or "Agent runtime error"
            error_id = f"err_{uuid4().hex[:16]}"
            payload = {
                "error_id": error_id,
                "fingerprint": _fingerprint(
                    node=node,
                    message=text,
                    exception_type=str(exception.get("type") or ""),
                    code=code,
                ),
                "severity": "ERROR",
                "component": component or node.partition(".")[0] or "agent",
                "node": node or "agent.unknown",
                "operation": operation,
                "message": text,
                "exception": exception,
                "code": code,
                "handled": bool(handled),
                "impact": impact,
                "call_id": call_id,
                "tool_name": tool_name,
                "extra": to_jsonable(extra or {}),
            }
            emit_event("runtime", "error", payload)
            return error_id
        except Exception:
            return ""
    finally:
        _EMITTING.active = False


class AgentErrorHandler(logging.Handler):
    """Capture ERROR records originating in Agent or provider modules only."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.name = "venom-agent-error-capture"

    def emit(self, record: logging.LogRecord) -> None:
        if not _is_agent_path(record.pathname):
            return
        try:
            exc = record.exc_info[1] if record.exc_info else None
            capture_agent_error(
                node=f"{record.name}.{record.funcName}",
                exc=exc,
                message=record.getMessage(),
                operation=record.funcName,
                component=record.name.partition(".")[0],
                impact="background_error",
                handled=True,
                fallback_file=record.pathname,
                fallback_line=record.lineno,
                fallback_function=record.funcName,
            )
        except Exception:
            return


def install_agent_error_capture() -> AgentErrorHandler:
    """Install one process-wide handler whose own filter is Agent-scoped."""
    global _HANDLER
    with _HANDLER_LOCK:
        if _HANDLER is None:
            _HANDLER = AgentErrorHandler()
            logging.getLogger().addHandler(_HANDLER)
        return _HANDLER
