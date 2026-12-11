# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded async operations, retaining ownership of calls that ignore cancellation."""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Awaitable
from typing import Any


class OperationBusyError(TimeoutError):
    pass


def consume_result(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()


class AsyncOperations:
    def __init__(self) -> None:
        self.tasks: dict[str, asyncio.Task] = {}
        self.stopping: set[asyncio.Task] = set()
        self.closed = False

    async def run(self, key: str, factory: Callable[[], Awaitable[Any]], timeout: float) -> Any:
        deadline = asyncio.get_running_loop().time() + max(.001, timeout)
        while True:
            if self.closed:
                raise RuntimeError("memory operations are closed")
            previous = self.tasks.get(key)
            if previous is None or previous.done():
                break
            if previous in self.stopping:
                raise OperationBusyError(f"{key} is still stopping after cancellation")
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0 or not (await asyncio.wait({previous}, timeout=remaining))[0]:
                raise OperationBusyError(f"timed out waiting for {key}")
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise OperationBusyError(f"timed out waiting for {key}")
        task = asyncio.create_task(factory(), name=f"memory-operation:{key}")
        self.tasks[key] = task

        def finished(done: asyncio.Task) -> None:
            consume_result(done)
            self.stopping.discard(done)
            if self.tasks.get(key) is done:
                self.tasks.pop(key, None)
        task.add_done_callback(finished)
        try:
            done, _ = await asyncio.wait({task}, timeout=remaining)
            if not done:
                self.stopping.add(task)
                task.cancel()
                raise TimeoutError(f"{key} exceeded {timeout:g}s")
            return task.result()
        except asyncio.CancelledError:
            self.stopping.add(task)
            task.cancel()
            raise

    async def close(self, timeout: float = 1.0) -> None:
        self.closed = True
        tasks = {task for task in self.tasks.values() if not task.done()}
        for task in tasks:
            self.stopping.add(task)
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=max(.001, timeout))
