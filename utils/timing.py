# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Best-effort latency diagnostics for asynchronous memory reads."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Awaitable, Callable, Iterator, TypeVar
from uuid import uuid4

from utils.telemetry import record_span


logger = logging.getLogger(__name__)
_read_id: ContextVar[str] = ContextVar("memory_read_id", default="")
_T = TypeVar("_T")


@contextmanager
def memory_read_scope() -> Iterator[str]:
    """Keep prefetch, fallback and background worker records correlated."""
    if current := _read_id.get():
        yield current
        return
    read_id = f"memread_{uuid4().hex[:12]}"
    token = _read_id.set(read_id)
    try:
        yield read_id
    finally:
        _read_id.reset(token)


@contextmanager
def latency_span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
    """Record completed, failed and cancelled work without masking failures.

    Callers provide only IDs, operation names and counts, never query text,
    credentials or database connection strings. Slow calls also reach the
    application log; all calls reach Monitor's existing spans.jsonl sink.
    """
    started = time.perf_counter()
    started_ms = int(time.time() * 1000)
    if read_id := _read_id.get():
        attributes["memory_read_id"] = read_id
    status = "completed"
    try:
        yield attributes
    except BaseException as exc:
        status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
        attributes["error_type"] = type(exc).__name__
        raise
    finally:
        duration_ms = (time.perf_counter() - started) * 1000
        status = str(attributes.pop("status", status))
        try:
            record_span(name, duration_ms, status=status, attributes=attributes,
                        started_timestamp_ms=started_ms)
            if duration_ms >= 500 or status in {"failed", "timeout"}:
                logger.warning("Latency name=%s duration_ms=%.1f status=%s attributes=%s",
                               name, duration_ms, status, attributes)
        except Exception:
            pass  # Diagnostics must never alter the read/cancellation result.


async def timed_await(name: str, awaitable: Awaitable[_T], **attributes: Any) -> _T:
    with latency_span(name, **attributes):
        return await awaitable


def timed_operation(name: str) -> Callable:
    """Time an async operation, including early failures and cancellation."""
    def decorate(function: Callable) -> Callable:
        @wraps(function)
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            with latency_span(name):
                return await function(*args, **kwargs)
        return wrapped
    return decorate


async def timed_to_thread(
    name: str, function: Callable[..., _T], *args: Any, **kwargs: Any,
) -> _T:
    """Separate executor queueing, worker execution and loop resumption.

    Cancellation of to_thread does not stop an already running worker. Its
    .worker span still records the eventual outcome with the same operation
    and memory-read IDs, even after the caller's .await span was cancelled.
    """
    submitted = time.perf_counter()
    operation_id = f"memop_{uuid4().hex[:12]}"
    worker: dict[str, float] = {}

    def run() -> _T:
        worker["started"] = time.perf_counter()
        try:
            with latency_span(name + ".worker", operation_id=operation_id,
                              queue_wait_ms=round((worker["started"] - submitted) * 1000, 3)):
                try:
                    return function(*args, **kwargs)
                finally:
                    worker["finished"] = time.perf_counter()
        finally:
            worker["returned"] = time.perf_counter()

    with latency_span(name + ".await", operation_id=operation_id) as attributes:
        try:
            return await asyncio.to_thread(run)
        finally:
            resumed = time.perf_counter()
            # Copy before inspecting: a cancelled call's worker can still run.
            state = dict(worker)
            attributes["worker_started"] = "started" in state
            attributes["worker_finished"] = "finished" in state
            if "started" in state:
                attributes["queue_wait_ms"] = round((state["started"] - submitted) * 1000, 3)
            if "finished" in state:
                attributes["worker_ms"] = round((state["finished"] - state["started"]) * 1000, 3)
            if "returned" in state:
                attributes["diagnostic_overhead_ms"] = round((state["returned"] - state["finished"]) * 1000, 3)
                attributes["resume_delay_ms"] = round(max(0, resumed - state["returned"]) * 1000, 3)
