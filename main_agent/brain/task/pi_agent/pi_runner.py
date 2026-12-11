# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import os
import shutil
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

from main_agent.runtime import Task, TaskBoard, TaskInbox
from main_agent.runtime.content.work.contracts import TERMINAL_TASK_STATES
from main_agent.runtime.execution.control import BrainOutput, ControlOutcome
from main_agent.runtime.observability import RuntimeObservability
from main_agent.runtime.content.work.task_inputs import TaskSupplement
from main_agent.tools import InvocationContext, ToolCall, ToolResult

from main_agent.brain.context import clock_text, frame_clock
from main_agent.brain.floorplan import _READLINE_LIMIT, parse_slam_pose, pose_moved, render_floorplan
from main_agent.prompts import compose_system, get_agent_prompt, task_user
from main_agent.skills import install_workspace_skills, render_skill_catalog

from .pi_config import render_pi_llm_config


_PACKAGE = Path(__file__).resolve().parent
_WORKSPACE = _PACKAGE / "workspace"
_CLI = _PACKAGE / "pi" / "packages" / "coding-agent" / "dist" / "bundle" / "cli.js"
_PROJECT_ROOT = _PACKAGE.parents[3]
Spawn = Callable[[list[str], Path, Mapping[str, str]], Awaitable[Any]]


class PiTaskBrainRunner:
    """Keep one pi RPC process for the life of this runner.

    Task brain keeps its history in the runner object and rebuilds a turn from
    the task board after a restart. This runner does the same: the subprocess
    stays up across suspend, each task has its own session, and a new process
    starts a new session whose first prompt is the persisted task state.
    """

    def __init__(
        self,
        task_board: TaskBoard,
        registry: Any,
        control: Any,
        observability: RuntimeObservability | None,
        *,
        subscribe,
        read,
        agent_prompt=None,
        visual_revision=None,
        wait_visual=None,
        subscribed_context=None,
        observations: Any = None,
        task_inputs: TaskInbox | None = None,
        bridge: Any | None = None,
        spawn: Spawn | None = None,
        env: Mapping[str, str] | None = None,
        workspace: Path | None = None,
        runtime_dir: Path | None = None,
        node: str | None = None,
        cli: Path | None = None,
        terminate_timeout_sec: float = 2.0,
        capability_prompt: str = "",
        device_prompt: str = "",
        plan_board: Any | None = None,
        skill_registry: Any | None = None,
        input_context: Any | None = None,
        media_loader: Any | None = None,
        body_state_provider: Callable[[], str] | None = None,
        body_state_event: asyncio.Event | None = None,
        result_frames: Any | None = None,
        speaker_turn_policy: Any | None = None,
        device_stop: Callable[[str], Any] | None = None,
        device_stop_recovery: Callable[[Any], Awaitable[bool]] | None = None,
    ) -> None:
        self.task_board = task_board
        self.task_inputs = task_inputs or TaskInbox(task_board)
        self._read, self._subscribe = read, subscribe
        self._agent_prompt = agent_prompt or get_agent_prompt().for_scope
        self._subscribed_context = subscribed_context
        self.registry = registry
        self.control = control
        self.observability = observability or RuntimeObservability()
        self.observations = observations
        if bridge is None and registry is not None and control is not None:
            from .pi_bridge import PiBridgeServer

            bridge = PiBridgeServer(
                task_board, registry, control, observations, read=read, subscribe=subscribe,
                visual_revision=visual_revision, wait_visual=wait_visual, subscribed_context=subscribed_context,
                observability=self.observability,
                body_state_provider=body_state_provider,
                body_state_event=body_state_event,
                speaker_turn_policy=speaker_turn_policy,
                result_frames=result_frames,
                input_context=input_context,
                media_loader=media_loader,
            )
        self._bridge = bridge
        self._device_stop = device_stop
        self._device_stop_tasks: dict[str, asyncio.Task[bool]] = {}
        self._device_stop_error = ""
        # Cover the 20s stop receipt wait plus busy retries and scheduling.
        self._device_stop_timeout_sec = 25.0
        self._device_stop_recovery = device_stop_recovery
        self._stop_blocks: dict[object, str] = {}
        self._stop_recoveries: set[asyncio.Task[bool]] = set()
        self._stop_recovery_by_task: dict[str, asyncio.Task[bool]] = {}
        self._execution_waker: Callable[[], None] | None = None
        self._closing = False
        self._input_context = input_context
        self._resumed_tasks: set[str] = set()
        self._spawn = spawn or self._spawn_pi
        self._env = env
        self._runtime_dir = runtime_dir.resolve() if runtime_dir is not None else None
        resident_base = (
            self._runtime_dir / "pi_resident" if self._runtime_dir is not None
            else _PROJECT_ROOT / "data" / "pi_agent"
        )
        self._resident_path = resident_base / uuid4().hex
        self._workspace = workspace.resolve() if workspace is not None else self._resident_path / "workspace"
        self._node = node
        self._cli = cli or _CLI
        self._terminate_timeout_sec = terminate_timeout_sec
        self._capability_prompt = str(capability_prompt or "").strip()
        self._device_prompt = str(device_prompt or "").strip()
        self._plan_board = plan_board
        self._skill_registry = skill_registry
        self._body_state_provider = body_state_provider
        self._task_subscription = subscribe("task.state_changed", callback=lambda event: self._task_changed(task_board.get(event.ref)))
        self._unsubscribe = self._task_subscription.close
        self._active: asyncio.Task[None] | None = None
        self._active_task_id = ""
        self._process: Any | None = None
        self._reader: asyncio.Task[None] | None = None
        self._stderr: asyncio.Task[None] | None = None
        self._records: asyncio.Queue[dict[str, Any] | None] | None = None
        self._archive: Any | None = None
        self._archive_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._sessions: dict[str, str] = {}
        self._stop_mode: str | None = None
        self._stop_event = asyncio.Event()
        self._paused = False
        self._turn: Any | None = None
        self._prompt_seq = 0
        self._monitor_task_id = ""
        self._task_system_prompt = ""
        self._monitor_messages: list[dict[str, Any]] = []
        self._pending_llm: dict[str, dict[str, Any]] = {}
        self._open_tools: dict[str, Any] = {}
        self._command_timeout_sec = 10.0
        self._usage: dict[str, Any] = {}
        self._terminal_tool_seen = False
        self._idle_settles = 0
        self._floorplan_pose: tuple[float, float] | None = None
        # Prompt command id -> (reason, supplement); used to catch failed
        # prompt deliveries (e.g. compaction in progress) without killing the
        # task, and redeliver supplements after the next settle.
        self._open_prompts: dict[str, tuple[str, TaskSupplement | None]] = {}
        self._pending_redelivery: deque[TaskSupplement] = deque()
        self._prompt_deliveries: dict[str, tuple[str, TaskSupplement, tuple[TaskSupplement, ...]]] = {}
        self._interrupt_supplement: TaskSupplement | None = None

    async def run_task(self, initial: Task) -> None:
        if initial.state != "running":
            return
        if self.execution_blocked_reason:
            raise RuntimeError(self.execution_blocked_reason)
        self._active = asyncio.current_task()
        self._active_task_id = initial.id
        if initial.id != self._monitor_task_id:
            self._monitor_task_id = initial.id
            self._monitor_messages = []
            self._pending_llm = {}
            self._open_tools = {}
        self._stop_mode = None
        self._terminal_tool_seen = False
        self._idle_settles = 0
        self._floorplan_pose = None
        self._open_prompts = {}
        self._pending_redelivery.clear()
        self._prompt_deliveries.clear()
        self._interrupt_supplement = None
        self._stop_event = asyncio.Event()
        self._set_paused(False)
        subscription = self.task_inputs.subscribe(initial.id, session_id=initial.session_id)
        supplements: asyncio.Queue[TaskSupplement | None] = asyncio.Queue()
        consumer = asyncio.create_task(
            self._consume_supplements(initial, subscription, supplements),
            name=f"pi-supplements:{initial.id}",
        )
        archive_path = self._events_path(initial.id)
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        archive = archive_path.open("ab")
        await self._attach_archive(archive)
        self._records = asyncio.Queue()
        try:
            process = await self._ensure_process(initial)
            resumed = await self._bind_session(process, initial)
            opening = self._opening_message(initial, resume_session=resumed)
            pending = self._input_context.pending(initial, self.task_inputs.snapshot(initial.id)) if self._input_context else ()
            supplement = pending[-1] if pending else None
            if supplement is not None:
                opening += "\n" + "\n".join(f"[supplement] {item.text}" for item in pending)
            await self._send_prompt(
                process, initial, opening,
                "task_resumed" if resumed or initial.id in self._resumed_tasks else "task_started",
                supplement=supplement, included_supplements=pending,
            )
            await self._drive(initial, process, supplements)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._fail_if_running(initial.id, exc)
        finally:
            # Scheduler/close may cancel us again while the device is stopping.
            # Keep the execution slot until the independent cleanup has settled.
            cleanup = asyncio.create_task(self._finish_execution(initial, consumer, subscription, archive))
            cancelled = False
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    cancelled = True
            cleanup.result()
            if self._active is asyncio.current_task():
                self._active = None
                self._active_task_id = ""
            if cancelled:
                raise asyncio.CancelledError

    async def _finish_execution(self, task: Task, consumer: Any, subscription: Any, archive: Any) -> None:
        if self._motion_in_flight(task):
            self._dispatch_device_stop(task, "execution_ended")
            self._cancel_running_tools(task)
        await self._abort_if_running()
        pending = self._device_stop_tasks.get(task.id)
        if pending is not None:
            await pending
            self._device_stop_tasks.pop(task.id, None)
        self._stop_recovery_by_task.pop(task.id, None)
        self._interrupt_supplement = None
        self._clear_interrupted()
        self._set_paused(False)
        consumer.cancel()
        with suppress(asyncio.CancelledError):
            await consumer
        subscription.close()
        self._records = None
        await self._close_archive(archive)
        if self._input_context:
            current = self.task_board.get(task.id)
            if current is None or current.state in TERMINAL_TASK_STATES:
                self._input_context.forget(task.id)
                self._resumed_tasks.discard(task.id)
            else:
                self._resumed_tasks.add(task.id)

    @property
    def execution_blocked_reason(self) -> str:
        if self._device_stop_error:
            return self._device_stop_error
        if any(not pending.done() for pending in self._device_stop_tasks.values()):
            return "正在等待设备停止结果"
        return ""

    def set_execution_waker(self, callback: Callable[[], None] | None) -> None:
        self._execution_waker = callback

    async def close(self) -> None:
        self._closing = True
        self._unsubscribe()
        self._stop_mode = "terminate"
        self._stop_event.set()
        if self._active is not None and self._active is not asyncio.current_task():
            self._active.cancel()
            await asyncio.gather(self._active, return_exceptions=True)
        self._active = None
        if self._device_stop_tasks:
            await asyncio.gather(*self._device_stop_tasks.values())
        recoveries = list(self._stop_recoveries)
        for recovery in recoveries:
            recovery.cancel()
        await asyncio.gather(*recoveries, return_exceptions=True)
        self._stop_recovery_by_task.clear()
        await self._stop_process()
        closer = getattr(self._bridge, "close", None)
        if callable(closer):
            await closer()

    async def _ensure_process(self, task: Task) -> Any:
        # The process is resident, but the bridge's task and motion veto are
        # scoped to this execution (including a resumed task).
        bridge_url = await self._bridge_url(task.id)
        process = self._process
        if self._process_reusable(process):
            self._publish_task_files(task)
            return process
        self._sessions.clear()
        await self._stop_process()
        session_dir = self._session_dir()
        agent_dir = self._agent_dir()
        session_dir.mkdir(parents=True, exist_ok=True)
        agent_dir.mkdir(parents=True, exist_ok=True)
        self._publish_task_files(task)
        self._prepare_workspace()
        rendered = render_pi_llm_config(self._env, output_dir=agent_dir)
        project_pi = self._workspace / ".pi"
        project_pi.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rendered.settings_path, project_pi / "settings.json")
        command = [
            self._node_executable(),
            str(self._cli),
            "--mode", "rpc",
            "--approve",
            "--session-dir", str(session_dir),
        ]
        process_env = os.environ.copy()
        if self._env is not None:
            process_env.update(self._env)
        process_env["PI_CODING_AGENT_DIR"] = str(agent_dir)
        process_env["PI_TASK_ID"] = task.id
        process_env["PI_TASK_FILE"] = str(self._task_file())
        process_env["PI_TASK_SYSTEM_FILE"] = str(agent_dir / "task-system.md")
        if bridge_url:
            process_env["PI_BRIDGE_URL"] = bridge_url
        process = await self._spawn(command, self._workspace, process_env)
        self._process = process
        self._reader = asyncio.create_task(self._read_stdout(process), name="pi-stdout")
        self._stderr = asyncio.create_task(self._drain_stderr(process), name="pi-stderr")
        return process

    def _prepare_workspace(self) -> None:
        self._workspace.mkdir(parents=True, exist_ok=True)
        # Production runners own their workspace; the package is a read-only
        # template so model settings from another runtime cannot override ours.
        if self._workspace == self._resident_path / "workspace":
            shutil.copyfile(_WORKSPACE / "AGENTS.md", self._workspace / "AGENTS.md")
            shutil.copytree(
                _WORKSPACE / ".pi" / "extensions", self._workspace / ".pi" / "extensions",
                dirs_exist_ok=True,
            )
            shutil.copyfile(
                _WORKSPACE / ".pi" / "floorplan-context.ts",
                self._workspace / ".pi" / "floorplan-context.ts",
            )
            install_workspace_skills(self._workspace)

    def _process_reusable(self, process: Any) -> bool:
        if process is None or getattr(process, "returncode", None) is not None:
            return False
        reader = self._reader
        stderr = self._stderr
        if reader is None or reader.done():
            return False
        if stderr is None or stderr.done():
            return False
        return True

    def _abandon_process(self, process: Any) -> None:
        if self._process is not process:
            return
        self._sessions.clear()
        if getattr(process, "returncode", None) is None:
            with suppress(Exception):
                process.kill()
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(RuntimeError("pi stdout closed"))

    def _publish_task_files(self, task: Task) -> None:
        agent_dir = self._agent_dir()
        agent_dir.mkdir(parents=True, exist_ok=True)
        self._task_file().write_text(task.id, encoding="utf-8")
        self._task_system_prompt = self._compose_task_system_prompt(task)
        (agent_dir / "task-system.md").write_text(self._task_system_prompt, encoding="utf-8")
        self.observability.emit(
            "pi_session",
            scope="task",
            task_id=task.id,
            session_id=str(task.session_id or "default"),
            data={
                "session_dir": str(self._session_dir()),
                "events_path": str(self._events_path(task.id)),
            },
        )

    async def _bind_session(self, process: Any, task: Task) -> bool:
        existing = self._sessions.get(task.id, "")
        if existing:
            try:
                await self._request(process, {"type": "switch_session", "sessionPath": existing})
            except TimeoutError:
                raise
            except Exception:
                self._sessions.pop(task.id, None)
            else:
                return True
        await self._request(process, {"type": "new_session"})
        state = await self._request(process, {"type": "get_state"})
        session_file = str(state.get("sessionFile") or "").strip()
        if not session_file:
            raise RuntimeError("pi new_session did not return sessionFile")
        self._sessions[task.id] = session_file
        return False

    def _opening_message(self, task: Task, *, resume_session: bool) -> str:
        panel = self._task_panel(task, "task_resumed" if resume_session else "task_started")
        if resume_session:
            return panel
        return f"[task:{task.id}] {task.content}\n\n{panel}"

    def _current_body_state(self) -> str:
        provider = self._body_state_provider
        if not callable(provider):
            return ""
        try:
            return str(provider() or "").strip()
        except Exception:
            return ""

    def _task_panel(self, task: Task, reason: str) -> str:
        plan = None
        getter = getattr(self._plan_board, "get_for_task", None)
        if callable(getter):
            plan = getter(task.id)
        notes = ""
        if plan is not None:
            notes = "\n".join(
                f"  - 第 {step.index} 步 [{step.status}] {step.text}：{step.note}"
                for step in plan.steps
                if step.note
            )
        return task_user(
            "current_task",
            content=task.content,
            state=task.state,
            message=str(task.message or ""),
            plan_summary=plan.summary() if plan is not None else "",
            plan_revision=plan.revision if plan is not None else 0,
            plan_notes=notes,
            reason=reason,
            clock=clock_text(),
            body_state=self._current_body_state(),
            execution_text="",
        )

    async def _drive(
        self,
        task: Task,
        process: Any,
        supplements: asyncio.Queue[TaskSupplement | None],
    ) -> None:
        records = self._records
        if records is None:
            raise RuntimeError("pi stdout reader is not attached")
        settled = False
        while self._stop_mode is None:
            if self._pending_redelivery and settled:
                supplement = self._pending_redelivery.popleft()
                await self._deliver_supplement(process, task, supplement, steer=False)
                settled = False
            record_task = asyncio.create_task(records.get())
            waiters = {record_task, asyncio.create_task(self._stop_event.wait())}
            # Supplements ride while the agent runs: steer delivers them after
            # the current tool batch, well before the next settle.
            supplement_task = asyncio.create_task(supplements.get())
            waiters.add(supplement_task)
            pose_task = None
            if settled:
                pose_task = asyncio.create_task(asyncio.sleep(2.0))
                waiters.add(pose_task)
            try:
                await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for item in waiters:
                    if not item.done():
                        item.cancel()
                await asyncio.gather(*waiters, return_exceptions=True)
            # A queue get can finish after asyncio.wait captures its done set
            # but before this coroutine resumes. Process every consumed item,
            # especially the user-message receipt that releases a motion veto.
            done = {item for item in waiters if not item.cancelled()}
            if self._reader is not None and self._reader.done() and records.empty():
                self._reader.result()
            if self._stop_mode is not None:
                break
            if supplement_task in done:
                supplement = supplement_task.result()
                if (supplement is not None
                        and not (self._input_context and self._input_context.consumed(task, supplement))
                        and not any(supplement in delivery[2] for delivery in self._prompt_deliveries.values())):
                    await self._deliver_supplement(process, task, supplement, steer=True)
                    settled = False
            if pose_task is not None and pose_task in done and settled and self._pose_moved():
                await self._send_prompt(process, task, "[pose] 位置变化较大，这是最新平面图。", "pose_moved")
                settled = False
            if record_task in done:
                record = record_task.result()
                if record is None:
                    self._process = None
                    if self._stop_mode is None:
                        raise RuntimeError("pi exited before the task finished")
                    break
                settled = self._accept_record(task, record) or settled
                if settled and supplements.empty() and not self._pending_redelivery:
                    settled = await self._resume_if_idle(process, task)

    async def _deliver_supplement(
        self, process: Any, task: Task, supplement: TaskSupplement, *, steer: bool,
    ) -> None:
        message = f"[supplement] {supplement.text}"
        if supplement.interrupt:
            # System veto: abort the in-flight tool (device-side cancel rides
            # the control plane) and block further body moves from the same
            # tool batch until this prompt reaches the model.
            motion_in_flight = self._motion_in_flight(task)
            self._interrupt_supplement = supplement
            self._set_interrupted(supplement.text)
            self._cancel_running_tools(task)
            if motion_in_flight:
                # tool_cancel only releases the in-flight call; the chassis
                # keeps executing its motion program. Dispatch the device's
                # authoritative stop so the body actually halts before the
                # task brain re-decides.
                pending = self._dispatch_device_stop(task, "interrupt_supplement")
                if not await asyncio.shield(pending):
                    if not await self._await_supplement_stop(task):
                        return
                self._device_stop_tasks.pop(task.id, None)
                self._stop_recovery_by_task.pop(task.id, None)
            message += (
                "\n（系统已中止在途动作；被打断的工具会返回中断说明。"
                "请根据本补充重新决策：调整计划、继续执行或结束任务。）"
            )
        await self._send_prompt(
            process, task, message, "interaction_supplement",
            supplement=supplement, steer=steer,
        )

    async def _await_supplement_stop(self, task: Task) -> bool:
        """Hold the current supplement until its stop is confirmed, without
        turning a recoverable local timeout into a terminal task failure.
        """
        recovery = self._stop_recovery_by_task.get(task.id)
        if recovery is None:
            raise RuntimeError(self.execution_blocked_reason)
        stopped = asyncio.create_task(self._stop_event.wait())
        self.task_board.set_execution_wait(task.id, "device_stop_confirmation")
        try:
            with suppress(Exception):
                self.observability.emit(
                    "task_supplement_waiting_for_stop", scope="task", task_id=task.id,
                    session_id=str(task.session_id or "default"),
                    data={"reason": self.execution_blocked_reason},
                )
            # asyncio.wait leaves recovery alive if this runner is cancelled.
            # It still owns the device block needed by the next queued task.
            await asyncio.wait({recovery, stopped}, return_when=asyncio.FIRST_COMPLETED)
            current = self.task_board.get(task.id)
            if self._closing or self._stop_mode is not None or current is None or current.state != "running":
                return False
            if not recovery.result() or self._device_stop_error:
                raise RuntimeError(self.execution_blocked_reason)
            return True
        finally:
            self.task_board.set_execution_wait(task.id, "")
            stopped.cancel()
            await asyncio.gather(stopped, return_exceptions=True)

    def _cancel_running_tools(self, task: Task) -> int:
        cancel = getattr(self.control, "cancel", None)
        if not callable(cancel):
            return 0
        context = InvocationContext(scope="task", task_id=task.id,
                                    session_id=str(task.session_id or "default"))
        with suppress(Exception):
            return int(cancel(context) or 0)
        return 0

    def _motion_in_flight(self, task: Task) -> bool:
        snapshot = self.task_board.execution(task.id)
        return (
            snapshot is not None
            # A failed/cancelled tool result does not confirm physical stop.
            and snapshot.phase in {"dispatched", "running", "failed"}
            and self._tool_moves_body(snapshot.tool)
        )

    async def _stop_device_motion(self, task: Task, *, reason: str) -> bool:
        stop = self._device_stop
        outcome = None
        error = ""
        try:
            if not callable(stop):
                raise RuntimeError("设备未提供停止能力")
            async with asyncio.timeout(self._device_stop_timeout_sec):
                outcome = stop(str(task.session_id or "default"))
                if hasattr(outcome, "__await__"):
                    outcome = await outcome
            if isinstance(outcome, dict):
                status = outcome.get("status")
                ok = (status in {"completed", "ok"} if status else
                      outcome.get("stopped") is True or outcome.get("ok") is True)
                ok = (ok and not outcome.get("error") and outcome.get("ok") is not False
                      and outcome.get("stopped") is not False)
            else:
                ok = getattr(outcome, "status", "") == "completed" and not getattr(outcome, "error", "")
            if not ok:
                error = f"设备停止结果未确认：{outcome!r}"
        except (Exception, asyncio.CancelledError) as exc:
            error = f"设备停止失败：{str(exc) or type(exc).__name__}"
        if error:
            # Each unresolved request owns a block; a later stop's success
            # cannot clear an earlier stop that might still execute late.
            token = object()
            self._stop_blocks[token] = error
            self._device_stop_error = error
            if self._device_stop_recovery is not None and not self._closing:
                recovery = asyncio.create_task(self._recover_device_stop(token, outcome, task))
                self._stop_recovery_by_task[task.id] = recovery
                self._stop_recoveries.add(recovery)
                recovery.add_done_callback(self._stop_recoveries.discard)
        with suppress(Exception):
            self.observability.emit(
                "task_device_stop", scope="task", task_id=task.id,
                session_id=str(task.session_id or "default"),
                data={"reason": reason, "outcome": repr(outcome), "ok": not error, "error": error},
            )
        return not error

    async def _recover_device_stop(self, token: object, outcome: Any, task: Task) -> bool:
        try:
            confirmed = await self._device_stop_recovery(outcome)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            with suppress(Exception):
                self.observability.emit(
                    "task_device_stop_recovery_failed", scope="task", task_id=task.id,
                    data={"error": str(exc)},
                )
            return False
        if not confirmed or self._closing or token not in self._stop_blocks:
            return False
        self._stop_blocks.pop(token)
        self._device_stop_error = next(iter(self._stop_blocks.values()), "")
        with suppress(Exception):
            self.observability.emit(
                "task_device_stop_recovered", scope="task", task_id=task.id,
                session_id=str(task.session_id or "default"),
                data={"call_id": getattr(outcome, "call_id", ""),
                      "remaining_blocks": len(self._stop_blocks)},
            )
        if self._execution_waker is not None:
            self._execution_waker()
        return True

    def _dispatch_device_stop(self, task: Task, reason: str) -> asyncio.Task[bool]:
        """One stop per cleanup; its lifetime is independent of the runner."""

        existing = self._device_stop_tasks.get(task.id)
        if existing is not None:
            return existing
        pending = asyncio.create_task(
            self._stop_device_motion(task, reason=reason),
            name=f"pi-device-stop:{task.id}",
        )
        self._device_stop_tasks[task.id] = pending
        return pending

    def _set_interrupted(self, reason: str) -> None:
        setter = getattr(self._bridge, "set_interrupted", None)
        if callable(setter):
            setter(reason)

    def _clear_interrupted(self) -> None:
        clearer = getattr(self._bridge, "clear_interrupted", None)
        if callable(clearer):
            clearer()

    def _accept_record(self, task: Task, record: dict[str, Any]) -> bool:
        if record.get("type") == "response":
            command_id = str(record.get("id") or "")
            prompt = self._open_prompts.pop(command_id, None)
            if record.get("success") is False:
                delivery = self._prompt_deliveries.pop(command_id, None)
                if prompt is not None and prompt[1] is not None:
                    # pi rejected the prompt (e.g. compaction running). The
                    # supplement is redelivered after the next settle instead
                    # of failing the task.
                    for supplement in delivery[2] if delivery is not None else (prompt[1],):
                        if supplement not in self._pending_redelivery:
                            self._pending_redelivery.append(supplement)
                    return False
                raise RuntimeError(str(record.get("error") or "pi command failed"))
        kind = str(record.get("type") or "")
        if kind == "message_update":
            usage = _provider_usage(record.get("usage"))
            if usage:
                self._usage = usage
            return False
        if kind == "message_end":
            message = record.get("message")
            if isinstance(message, dict) and str(message.get("role") or "") == "user":
                self._accept_prompt_delivery(task, message)
            self._note_message(task, message)
            return False
        if kind == "tool_execution_start":
            self._open_tool_turn(
                task,
                str(record.get("toolCallId") or ""),
                str(record.get("toolName") or ""),
                record.get("args") if isinstance(record.get("args"), dict) else {},
            )
            return False
        if kind == "tool_execution_end":
            self._close_tool_turn(task, record)
            # Keep _floorplan_pose at the pose of the last map image the model
            # saw. The bridge owns which tools attach that image.
            if self._tool_moves_body(str(record.get("toolName") or "")):
                self._remember_floorplan_pose()
            return False
        if kind != "agent_settled":
            return False
        usage = dict(self._usage)
        latency_ms = float(getattr(self._bridge, "tool_latency_ms", 0.0) or 0.0)
        self.observability.emit(
            "pi_settled",
            scope="task",
            task_id=task.id,
            session_id=str(task.session_id or "default"),
            data={
                "aborted": bool(record.get("aborted")),
                "usage": usage,
                "bridge_latency_ms": round(latency_ms, 3) if not usage else 0.0,
            },
        )
        return True

    def _accept_prompt_delivery(self, task: Task, message: dict[str, Any]) -> None:
        # RPC success only acknowledges queueing. A user message event means
        # Pi has actually injected that input before its next model request.
        text = _pi_text(message.get("content"))
        for command_id, (sent_text, supplement, included) in tuple(self._prompt_deliveries.items()):
            if text != sent_text:
                continue
            self._prompt_deliveries.pop(command_id)
            self._reset_prompt_state("interaction_supplement")
            if self._input_context:
                self._input_context.begin_prompt(task, supplement=supplement, resumed=True)
                self._input_context.mark_consumed(task, included)
            if self._interrupt_supplement in included:
                self._interrupt_supplement = None
                self._clear_interrupted()
            break

    def _reset_prompt_state(self, reason: str) -> None:
        self._usage = {}
        if reason != "missing_tool":
            self._terminal_tool_seen = False
        if self._bridge is not None:
            self._bridge.tool_latency_ms = 0.0

    async def _send_prompt(
        self, process: Any, task: Task, message: str, reason: str, *,
        supplement=None, steer: bool = False,
        included_supplements: tuple[TaskSupplement, ...] = (),
    ) -> None:
        if self._input_context and supplement is None:
            # Internal nudges and pose updates keep the last delivered user input.
            message += self._input_context.begin_prompt(
                task, supplement=supplement, resumed=reason != "task_started")
        if self._subscribed_context is not None:
            from main_agent.brain.context import subscribed_message
            from types import SimpleNamespace
            selected = await self._subscribed_context(task.id)
            for note in subscribed_message(SimpleNamespace(subscribed_content=selected)):
                message += "\n" + note.content
        self._prompt_seq += 1
        if supplement is None:
            self._reset_prompt_state(reason)
        self.observability.emit(
            "turn_started",
            scope="task",
            task_id=task.id,
            session_id=str(task.session_id or "default"),
            data={
                "source": "task",
                "trigger": "pi_prompt",
                "reason": reason,
                "source_timestamp_ms": (supplement.source_timestamp_ms if supplement is not None else
                                        self._input_context.context_for(task, "").source_timestamp_ms
                                        if self._input_context else int(task.source_timestamp_ms or 0)),
                "input": {
                    "task_id": task.id,
                    "message": message,
                    "pi_session_dir": self._sessions.get(task.id) or str(self._session_dir()),
                    "pi_events": str(self._events_path(task.id)),
                },
            },
        )
        command: dict[str, Any] = {
            "id": f"prompt-{self._prompt_seq}",
            "type": "prompt",
            "message": message,
        }
        if steer:
            # While the agent runs, pi queues this ahead of the next LLM call
            # (after the current tool batch); when idle it starts a turn now.
            command["streamingBehavior"] = "steer"
        self._open_prompts[str(command["id"])] = (reason, supplement)
        images: list[dict[str, str]] = []
        if reason == "task_started":
            # The opening prompt is the only place the task brain meets the
            # scene; tool results are otherwise the sole carriers of camera
            # frames, and a task that opens with look_target would start blind.
            opening = await self._opening_image(task)
            if opening is not None:
                image, captured_ms, people_note = opening
                images.append(image)
                stamp = f"拍摄时间：{frame_clock(captured_ms, with_date=True)}" if captured_ms else ""
                command["message"] += f"\n\n【任务开始画面】附件第一张图是任务开始时的现场画面。{stamp}"
                if people_note:
                    command["message"] += f"\n\n{people_note}"
        frame = render_floorplan(self._current_body_state())
        if frame is not None:
            command["message"] += f"\n\n{frame.caption}"
            # The image rides only when the pose moved since the last map the
            # model saw; other turns keep the text coordinates in the caption.
            if pose_moved(self._floorplan_pose, frame.pose):
                images.append(frame.pi_image())
                self._floorplan_pose = (frame.pose.x, frame.pose.y)
            del frame
        if images:
            command["images"] = images
        if supplement is not None:
            self._prompt_deliveries[str(command["id"])] = (
                command["message"], supplement, included_supplements or (supplement,),
            )
        await self._write_command(process, command)

    def _remember_floorplan_pose(self) -> None:
        pose = parse_slam_pose(self._current_body_state())
        if pose is not None:
            self._floorplan_pose = (pose.x, pose.y)

    async def _opening_image(self, task: Task) -> tuple[dict[str, str], int, str] | None:
        opener = getattr(self._bridge, "opening_image", None)
        if not callable(opener):
            return None
        with suppress(Exception):
            return await opener(str(task.session_id or "default"))
        return None

    def _tool_moves_body(self, name: str) -> bool:
        moves = getattr(self._bridge, "moves_body", None)
        return bool(moves(name)) if callable(moves) else False

    def _pose_moved(self) -> bool:
        return pose_moved(self._floorplan_pose, parse_slam_pose(self._current_body_state()))

    async def _consume_supplements(
        self,
        task: Task,
        subscription: Any,
        supplements: asyncio.Queue[TaskSupplement | None],
    ) -> None:
        task_session = str(task.session_id or "default")
        while True:
            supplement = await subscription.get()
            if task_session != "default" and str(supplement.session_id or "default") != task_session:
                continue
            await supplements.put(supplement)

    async def _read_stdout(self, process: Any) -> None:
        try:
            while True:
                line = await _read_rpc_line(process.stdout)
                if not line:
                    return
                text = line.decode("utf-8").strip()
                if not text:
                    continue
                record = json.loads(text)
                if record.get("type") == "response":
                    future = self._pending.get(str(record.get("id") or ""))
                    if future is not None and not future.done():
                        future.set_result(record)
                        continue
                await self._append_archive(line)
                records = self._records
                if records is not None:
                    await records.put(record)
        finally:
            current = self._process is process
            self._abandon_process(process)
            # Wake _drive on read/decode errors as well as EOF. A reader cancelled
            # during process replacement must not notify the next task's queue.
            if current and self._records is not None:
                self._records.put_nowait(None)

    async def _attach_archive(self, archive: Any) -> None:
        async with self._archive_lock:
            self._archive = archive

    async def _close_archive(self, archive: Any) -> None:
        async with self._archive_lock:
            if self._archive is archive:
                self._archive = None
            with suppress(Exception):
                archive.close()

    async def _append_archive(self, line: bytes) -> None:
        payload = line if line.endswith(b"\n") else line + b"\n"
        async with self._archive_lock:
            archive = self._archive
            if archive is None:
                return
            try:
                archive.write(payload)
                archive.flush()
            except Exception:
                return

    async def _request(self, process: Any, command: dict[str, Any]) -> dict[str, Any]:
        self._prompt_seq += 1
        command_id = str(command.get("id") or f"cmd-{self._prompt_seq}")
        payload = dict(command)
        payload["id"] = command_id
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[command_id] = future
        try:
            await self._write_command(process, payload)
            record = await asyncio.wait_for(future, timeout=self._command_timeout_sec)
        except TimeoutError:
            await self._stop_process(force=True)
            raise
        finally:
            self._pending.pop(command_id, None)
        if record.get("success") is False:
            raise RuntimeError(str(record.get("error") or "pi command failed"))
        data = record.get("data") if isinstance(record.get("data"), dict) else {}
        if data.get("cancelled"):
            raise RuntimeError(f"pi {payload['type']} cancelled")
        return data

    async def _abort_if_running(self) -> None:
        process = self._process
        if process is None or getattr(process, "returncode", None) is not None:
            return
        with suppress(Exception):
            await self._write_command(process, {"type": "abort"})

    async def _write_command(self, process: Any, command: Mapping[str, Any]) -> None:
        payload = json.dumps(command, ensure_ascii=False).encode("utf-8") + b"\n"
        process.stdin.write(payload)
        await process.stdin.drain()

    async def _stop_process(self, *, force: bool = False) -> None:
        process = self._process
        self._process = None
        self._sessions.clear()
        reader = self._reader
        stderr = self._stderr
        self._reader = None
        self._stderr = None
        if reader is not None:
            reader.cancel()
        if stderr is not None:
            stderr.cancel()
        with suppress(asyncio.CancelledError, Exception):
            if reader is not None:
                await reader
        with suppress(asyncio.CancelledError, Exception):
            if stderr is not None:
                await stderr
        if process is None or getattr(process, "returncode", None) is not None:
            self._finish_turn("cancelled")
            return
        if force:
            with suppress(Exception):
                process.kill()
            with suppress(Exception):
                await process.wait()
            self._finish_turn("cancelled")
            return
        try:
            with suppress(Exception):
                await self._write_command(process, {"type": "abort"})
            stdin = process.stdin
            if stdin is not None and not stdin.is_closing():
                stdin.close()
                await stdin.wait_closed()
            try:
                async with asyncio.timeout(self._terminate_timeout_sec):
                    await process.wait()
            except TimeoutError:
                process.kill()
                await process.wait()
        finally:
            self._finish_turn("cancelled")

    def _task_changed(self, task: Task) -> None:
        if task is None:
            return
        if task.id != self._active_task_id:
            return
        if task.state in {"paused", *TERMINAL_TASK_STATES} and self._motion_in_flight(task):
            # Snapshot before the scheduler's cancellation settles the tool.
            self._dispatch_device_stop(task, f"task_{task.state}")
        if task.state == "paused":
            self._set_paused(task.pause_reason == "user_requested")
            self._stop_mode = "graceful"
            self._stop_event.set()
            return
        self._set_paused(False)
        if task.state in TERMINAL_TASK_STATES:
            self._stop_mode = "terminate"
            self._stop_event.set()

    def _set_paused(self, paused: bool) -> None:
        self._paused = paused
        setter = getattr(self._bridge, "set_paused", None)
        if callable(setter):
            setter(paused)

    async def _bridge_url(self, task_id: str) -> str:
        if self._bridge is None:
            return ""
        start = getattr(self._bridge, "start", None)
        if callable(start):
            url = await start(task_id)
            if url:
                return str(url)
        return str(getattr(self._bridge, "url", "") or "")

    async def _resume_if_idle(self, process: Any, task: Task) -> bool:
        """Nudge once when a turn settles without a tool.

        A second empty settle does not fail the task here. Two minutes without
        progress fails it from the task board and releases this runner.
        """

        current = self.task_board.get(task.id)
        if current is None or current.state != "running" or self._terminal_tool_seen:
            return True
        self._idle_settles += 1
        if self._idle_settles != 1:
            return True
        await self._send_prompt(
            process,
            task,
            "上一轮没有调用工具，任务仍在运行。立刻调用一个工具继续，或调用 task_complete / task_fail 结束。不要停住。",
            "missing_tool",
        )
        return False

    async def _fail_if_running(self, task_id: str, exc: BaseException) -> None:
        current = self.task_board.get(task_id)
        if current is not None and current.state == "running":
            await self.task_board.transition(task_id, "failed", message=str(exc) or type(exc).__name__)

    def _note_message(self, task: Task, message: Any) -> None:
        if not isinstance(message, dict):
            return
        role = str(message.get("role") or "")
        tool_calls = _pi_tool_calls(message.get("content"))
        if role == "assistant" and tool_calls:
            prior = self._with_system_prompt(self._messages_for(task, tool_calls[0]["id"]))
            for call in tool_calls:
                self._pending_llm[call["id"]] = {
                    "messages": prior,
                    "response": _PiToolResponse(message, call),
                    "duration_ms": float(message.get("durationMs") or 0),
                    "arguments": call["arguments"],
                }
        rendered = _monitor_message(message)
        if rendered is not None:
            self._monitor_messages.append(rendered)

    def _compose_task_system_prompt(self, task: Task) -> str:
        """Replace pi's own system prompt with AGENTS.md and the skill catalog.

        User-turn panels and history summaries still come from task_brain.yaml.
        Only skill names and descriptions are injected here; the model loads
        full instructions with skill_load when a manual applies.
        """

        agents = (_WORKSPACE / "AGENTS.md").read_text(encoding="utf-8").strip()
        parts = [agents]
        if self._skill_registry is not None:
            catalog = render_skill_catalog(self._skill_registry, "task")
            if catalog:
                parts.append(catalog)
        if self._device_prompt:
            parts.append(self._device_prompt)
        if self._capability_prompt:
            parts.append(self._capability_prompt)
        return compose_system("\n\n".join(part for part in parts if part),
            self._agent_prompt("task", session_id=task.session_id, task_id=task.id))

    def _with_system_prompt(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Pi stores an empty system message; the model receives task-system.md."""
        text = self._task_system_prompt.strip()
        if not text:
            try:
                text = (self._agent_dir() / "task-system.md").read_text(encoding="utf-8").strip()
            except OSError:
                text = ""
        if not text:
            return messages
        if any(
            item.get("role") == "system" and str(item.get("content") or "").strip()
            for item in messages
        ):
            return messages
        return [{"role": "system", "content": text}, *messages]

    def _messages_for(self, task: Task, call_id: str) -> list[dict[str, Any]]:
        if any(item.get("role") == "system" for item in self._monitor_messages):
            return list(self._monitor_messages)
        loaded = _load_session_messages(self._sessions.get(task.id, ""), until_call_id=call_id)
        return loaded or list(self._monitor_messages)

    def _open_tool_turn(
        self,
        task: Task,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
    ) -> Any | None:
        if not call_id:
            return None
        existing = self._open_tools.get(call_id)
        if existing is not None:
            return existing
        decision = self._pending_llm.get(call_id) or {}
        if not name:
            name = str(getattr(decision.get("response"), "tool_name", "") or "")
        if not arguments and isinstance(decision.get("arguments"), dict):
            arguments = decision["arguments"]
        turn = self.observability.begin_turn(
            scope="task",
            task_id=task.id,
            session_id=str(task.session_id or "default"),
            source="task",
            trigger="tool_result",
            reason="tool_result",
            source_timestamp_ms=int(task.source_timestamp_ms or 0),
            input_data={"task_id": task.id, "call_id": call_id},
        )
        duration_ms = max(0.0, float(decision.get("duration_ms") or 0))
        if duration_ms:
            turn.started_timestamp_ms -= int(duration_ms)
            turn.started_monotonic -= duration_ms / 1000.0
        response = decision.get("response") or _PiToolResponse(
            {"provider": "pi", "model": "", "content": []},
            {"id": call_id, "name": name, "arguments": arguments},
        )
        self.observability.llm_finished(
            turn,
            messages=self._with_system_prompt(
                decision.get("messages") or self._messages_for(task, call_id)
            ),
            response=response,
            duration_ms=duration_ms,
        )
        self._open_tools[call_id] = turn
        return turn

    def _close_tool_turn(self, task: Task, record: dict[str, Any]) -> None:
        call_id = str(record.get("toolCallId") or "")
        name = str(record.get("toolName") or "")
        arguments = {}
        decision = self._pending_llm.get(call_id) or {}
        if isinstance(decision.get("arguments"), dict):
            arguments = decision["arguments"]
        turn = self._open_tools.get(call_id) or self._open_tool_turn(task, call_id, name, arguments)
        if turn is None:
            return
        self._open_tools.pop(call_id, None)
        result = record.get("result") if isinstance(record.get("result"), dict) else {}
        failed = bool(record.get("isError")) or bool(result.get("isError"))
        content = _pi_text(result.get("content"))
        outcome = ControlOutcome(
            output=BrainOutput(
                text="",
                tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),),
            ),
            results=(ToolResult(
                call_id,
                "failed" if failed else "completed",
                content,
            ),),
        )
        self.observability.finish_turn(
            turn,
            outcomes=(outcome,),
            status="failed" if failed else "completed",
        )
        if name in {"task_complete", "task_fail", "task_pause"}:
            self._terminal_tool_seen = True
        self._idle_settles = 0

    def _finish_turn(self, status: str) -> None:
        self._turn = None
        turns = list(self._open_tools.values())
        self._open_tools.clear()
        self._pending_llm.clear()
        for turn in turns:
            self.observability.finish_turn(turn, status=status)

    def _events_path(self, task_id: str) -> Path:
        return self._runtime_root() / "pi_events" / f"{task_id}.jsonl"

    def _resident_root(self) -> Path:
        return self._resident_path

    def _session_dir(self) -> Path:
        return self._resident_root() / "sessions"

    def _agent_dir(self) -> Path:
        return self._resident_root() / "agent"

    def _task_file(self) -> Path:
        return self._agent_dir() / "current-task-id"

    def _runtime_root(self) -> Path:
        if self._runtime_dir is not None:
            return self._runtime_dir
        return _PROJECT_ROOT / "data" / "monitor" / date.today().isoformat()

    def _node_executable(self) -> str:
        if self._node:
            return self._node
        values = os.environ if self._env is None else self._env
        configured = str(values.get("PI_NODE") or "").strip()
        if configured:
            return configured
        found = shutil.which("node")
        if found:
            return found
        raise FileNotFoundError("node is required to spawn pi; set PI_NODE")

    async def _spawn_pi(self, command: list[str], cwd: Path, env: Mapping[str, str]) -> Any:
        if not self._cli.is_file():
            raise FileNotFoundError(
                f"pi CLI is not built: {self._cli} (see the README section \"Task brain (pi)\")"
            )
        return await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            env=dict(env),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_READLINE_LIMIT,
        )

    async def _drain_stderr(self, process: Any) -> None:
        stderr = getattr(process, "stderr", None)
        if stderr is None:
            return
        while True:
            line = await stderr.readline()
            if not line:
                return


async def _read_rpc_line(stream: asyncio.StreamReader) -> bytes:
    """Read one complete JSONL event, including large text/image tool results."""
    parts = bytearray()
    while True:
        try:
            parts.extend(await stream.readuntil(b"\n"))
            return bytes(parts)
        except asyncio.LimitOverrunError as exc:
            # Consume the available prefix so the pipe can resume reading. Decode
            # only after assembly; UTF-8 characters may straddle these chunks.
            parts.extend(await stream.readexactly(exc.consumed))
        except asyncio.IncompleteReadError as exc:
            parts.extend(exc.partial)
            return bytes(parts)


class _PiToolResponse:
    def __init__(self, message: dict[str, Any], call: dict[str, Any]) -> None:
        self.provider = str(message.get("provider") or "pi")
        self.model = str(message.get("model") or "")
        self.text = ""
        self.tool_name = str(call.get("name") or "")
        self.tool_calls = ({
            "id": call.get("id") or "",
            "type": "function",
            "function": {
                "name": self.tool_name,
                "arguments": call.get("arguments") or {},
            },
        },)
        self.usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
        self.reasoning_content = _pi_thinking(message.get("content"))


def _pi_tool_calls(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    calls = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "toolCall":
            continue
        call_id = str(part.get("id") or "")
        if not call_id:
            continue
        arguments = part.get("arguments")
        calls.append({
            "id": call_id,
            "name": str(part.get("name") or ""),
            "arguments": arguments if isinstance(arguments, dict) else {},
        })
    return calls


def _pi_thinking(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(part.get("thinking") or "").strip()
        for part in content
        if isinstance(part, dict) and part.get("type") == "thinking" and str(part.get("thinking") or "").strip()
    )


def _monitor_visible(role: str, content: Any) -> dict[str, Any] | None:
    """Keep text and all input images, tagging floor plans for Monitor."""

    items: list[dict[str, Any]] = []
    if isinstance(content, str):
        text = content.strip()
        return {"role": role, "content": content} if text else None
    if isinstance(content, list):
        recent_text = ""
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                text = str(part.get("text") or "")
                if text.strip():
                    recent_text = text
                    items.append({"type": "text", "text": text})
                continue
            if part.get("type") != "image" or not part.get("data"):
                continue
            mime = str(part.get("mimeType") or "image/jpeg").strip() or "image/jpeg"
            image = {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{part.get('data')}"},
            }
            if "空间平面图" in recent_text:
                image["kind"] = "floorplan"
            items.append(image)
    if not items:
        return None
    if len(items) == 1 and items[0].get("type") == "text":
        return {"role": role, "content": items[0]["text"]}
    return {"role": role, "content": items}


def _pi_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(part.get("text") or "")
        for part in content
        if isinstance(part, dict) and part.get("type") == "text" and str(part.get("text") or "")
    )


def _monitor_message(message: dict[str, Any]) -> dict[str, Any] | None:
    role = str(message.get("role") or "")
    if role == "system":
        text = message.get("content") if isinstance(message.get("content"), str) else _pi_text(message.get("content"))
        return {"role": "system", "content": text} if text else None
    if role == "user":
        return _monitor_visible(role, message.get("content"))
    if role == "assistant":
        calls = _pi_tool_calls(message.get("content"))
        text = _pi_text(message.get("content"))
        payload: dict[str, Any] = {"role": "assistant", "content": text}
        if calls:
            payload["tool_calls"] = [{
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            } for call in calls]
        return payload if text or calls else None
    if role == "toolResult":
        visible = _monitor_visible("tool", message.get("content"))
        if visible is None:
            visible = {"role": "tool", "content": ""}
        visible["tool_call_id"] = str(message.get("toolCallId") or "")
        visible["name"] = str(message.get("toolName") or "")
        return visible
    return None


def _load_session_messages(path: str, *, until_call_id: str) -> list[dict[str, Any]]:
    if not path:
        return []
    messages: list[dict[str, Any]] = []
    try:
        handle = Path(path).open(encoding="utf-8")
    except OSError:
        return []
    with handle:
        for line in handle:
            if "toolCall" not in line and '"role":"system"' not in line and '"role": "system"' not in line and '"role":"user"' not in line and '"role": "user"' not in line and "toolResult" not in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = row.get("message") if isinstance(row.get("message"), dict) else None
            if message is None or row.get("type") != "message":
                continue
            if until_call_id and any(call["id"] == until_call_id for call in _pi_tool_calls(message.get("content"))):
                break
            rendered = _monitor_message(message)
            if rendered is not None:
                messages.append(rendered)
    return messages


def _provider_usage(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    tokens = [value.get(key) for key in ("input", "output", "totalTokens")]
    if any(isinstance(item, (int, float)) and not isinstance(item, bool) and item for item in tokens):
        return dict(value)
    return {}
