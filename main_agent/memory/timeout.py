# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TypeVar


T = TypeVar("T")


async def hard_timeout(awaitable: Awaitable[T], timeout_sec: float) -> T:
    """Return on deadline even when an underlying RPC delays cancellation."""

    task = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({task}, timeout=max(0.001, timeout_sec))
    except asyncio.CancelledError:
        task.cancel()
        task.add_done_callback(consume_task_result)
        raise
    if task not in done:
        task.cancel()
        task.add_done_callback(consume_task_result)
        raise asyncio.TimeoutError
    return task.result()


def consume_task_result(task: asyncio.Future[object]) -> None:
    """Consume detached task failures so they never reach the loop handler."""

    if task.cancelled():
        return
    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass
