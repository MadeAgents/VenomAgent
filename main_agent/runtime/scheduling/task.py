# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

from main_agent.tools import InvocationContext

from main_agent.runtime.content.work.contracts import TERMINAL_TASK_STATES, Task
from main_agent.runtime.content.work.tasks import TaskBoard, TaskStateError


class TaskScheduler:
    """Own task activation and cancellation; Task Brain owns execution policy."""

    def __init__(self, task_board: TaskBoard, runner: Any, control: Any) -> None:
        self._tasks = task_board
        self._runner = runner
        self._control = control
        self._wake = asyncio.Event()
        self._active: asyncio.Task[None] | None = None
        self._active_id = ""
        self._closed = False
        self._running = False
        self._activation_lock = asyncio.Lock()
        self._unsubscribe = task_board.subscribe(self._changed)
        set_waker = getattr(runner, "set_execution_waker", None)
        if callable(set_waker):
            set_waker(self._wake.set)

    async def run(self) -> None:
        self._running = True
        self._wake.set()
        try:
            while not self._closed:
                await self._wake.wait()
                self._wake.clear()
                await self._activate_available()
        finally:
            await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._running = False
        self._unsubscribe()
        set_waker = getattr(self._runner, "set_execution_waker", None)
        if callable(set_waker):
            set_waker(None)
        self._wake.set()
        async with self._activation_lock:
            if self._active is not None:
                self._active.cancel()
                await asyncio.gather(self._active, return_exceptions=True)
            self._active = None
            self._active_id = ""

    async def _activate_available(self) -> None:
        async with self._activation_lock:
            if self._closed or not self._running:
                return
            if self._active is not None:
                if not self._active.done():
                    return
                with suppress(asyncio.CancelledError, Exception):
                    await self._active
                self._active = None
                self._active_id = ""
            if getattr(self._runner, "execution_blocked_reason", ""):
                return
            task = self._tasks.current_running()
            if task is None:
                try:
                    task = await self._tasks.start_next()
                except TaskStateError:
                    self._wake.set()
                    return
            if task is not None:
                self._active_id = task.id
                self._active = asyncio.create_task(self._runner.run_task(task), name=f"task-brain:{task.id}")
                self._active.add_done_callback(lambda _done: self._wake.set())

    async def submission_result(self, task_id: str) -> dict[str, Any]:
        """Return admission facts after a real scheduler decision, never a prediction."""
        await self._activate_available()
        task = self._tasks.get(task_id)
        if task is None:
            return {"status": "unavailable", "message": "任务已不存在"}
        running = self._tasks.current_running()
        queued = [row.id for row in self._tasks.snapshot() if row.state == "queued"]
        position = queued.index(task_id) + 1 if task_id in queued else None
        if task.state == "running":
            message = "任务已启动"
        elif task.state == "queued":
            message = f"任务已排队，排队位置 {position}"
            if not self._running:
                message += "；调度器尚未运行"
            elif blocked := getattr(self._runner, "execution_blocked_reason", ""):
                message += f"；{blocked}"
            elif running is not None:
                message += "；等待当前任务结束"
            else:
                message += "；等待执行槽位释放"
        else:
            message = "任务当前状态：" + task.state
        return {"status": task.state, "started": task.state == "running", "queue_position": position,
                "active_task_id": running.id if running is not None else "", "message": message}

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_task_id": self._active_id,
            "runner_active": self._active is not None and not self._active.done(),
            "closed": self._closed,
            "execution_blocked_reason": getattr(self._runner, "execution_blocked_reason", ""),
        }

    def _changed(self, task: Task) -> None:
        if task.id == self._active_id and (
            task.state == "paused"
            or task.state in TERMINAL_TASK_STATES
        ):
            context = InvocationContext(scope="task", task_id=task.id, session_id=task.session_id)
            # task_complete/task_fail run inside a tool coroutine, not the
            # runner itself. Let those calls return and record their result.
            owns_execution = getattr(self._control, "is_current_execution", None)
            internal = self._active is asyncio.current_task() or (
                callable(owns_execution) and owns_execution(context)
            )
            if not internal:
                self._control.cancel(context)
                if self._active is not None:
                    self._active.cancel()
        self._wake.set()
