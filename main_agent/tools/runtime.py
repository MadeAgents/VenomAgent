# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import inspect
from collections import OrderedDict
from typing import Any

from .contracts import InvocationContext, ToolCall, ToolResult
from .registry import ToolRegistry


class ToolsRuntime:
    """Resolve, validate and execute tools with one hard timeout boundary."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry
        self._inflight: dict[str, asyncio.Task[Any]] = {}
        self._owners: dict[str, InvocationContext] = {}
        self.object_dependencies = None
        self._cancelled_turns: OrderedDict[tuple[str, str, str, str], None] = OrderedDict()
        self.late_result_sink = None

    @staticmethod
    def _result(call: ToolCall, content: Any) -> ToolResult:
        # Adapters may return a normalized failure/cancellation receipt. Ordinary
        # handlers keep returning values, including a successful empty value.
        if isinstance(content, ToolResult):
            return ToolResult(call.id, content.status, content.content)
        return ToolResult(call.id, "completed", content)

    def _watch_late_result(self, task: asyncio.Task[Any], call: ToolCall, context: InvocationContext) -> None:
        def finished(done: asyncio.Task[Any]) -> None:
            if done.cancelled():
                return
            try:
                content = done.result()
                result = self._result(call, content)
            except Exception as exc:
                result = ToolResult(call.id, "failed", str(exc) or type(exc).__name__)
            if self.late_result_sink is not None:
                value = self.late_result_sink(call, result, context)
                if inspect.isawaitable(value):
                    receipt = asyncio.create_task(value, name=f"late-tool-receipt:{call.id}")
                    receipt.add_done_callback(_retrieve_task_exception)
        task.add_done_callback(finished)

    @staticmethod
    def _turn_key(context: InvocationContext) -> tuple[str, str, str, str]:
        return context.scope, context.session_id, context.task_id, context.turn_id

    def is_cancelled(self, context: InvocationContext) -> bool:
        current = asyncio.current_task()
        return bool(current and current.cancelling() or context.turn_id
                    and self._turn_key(context) in self._cancelled_turns)

    async def execute(self, call: ToolCall, context: InvocationContext) -> ToolResult:
        if self.is_cancelled(context):
            return ToolResult(call.id, "cancelled", "execution was interrupted")
        spec = self.registry.resolve(context.scope, call.name)
        if spec is None:
            registered = any(spec.name == call.name for spec in self.registry.all_specs())
            hint = "请仅调用本轮 tools 列表中提供的工具，不要再次调用该工具。"
            if context.scope == "interaction" and self.registry.resolve("interaction", "task_create"):
                hint += "需要找人、找物或执行设备动作时，请用 task_create 描述目标，交给 Task Brain 执行。"
            hint += "同批其他调用的结果仍然有效，不要重复已成功的播报或任务创建。"
            return ToolResult(call.id, "failed", {
                "error": "tool_not_available",
                "reason": "scope_denied" if registered else "not_found",
                "tool": call.name,
                "scope": context.scope,
                "message": (
                    f"工具 {call.name} 不允许由 {context.scope} 调用，本次未执行。"
                    if registered else f"工具 {call.name} 不存在，本次未执行。"
                ),
                "hint": hint,
            })
        if not spec.implemented:
            return ToolResult(call.id, "failed", {"error": "not_implemented", "tool": call.name,
                "message": f"当前环境没有 {call.name} 能力，尚未绑定实现。"})
        error = _validate_arguments(spec.schema_for(context.scope), call.arguments)
        if error:
            return ToolResult(call.id, "failed", error)
        if context.scope == "task" and spec.provider_id != "builtin" and self.object_dependencies:
            valid = self.object_dependencies(context.task_id)
            if inspect.isawaitable(valid):
                valid = await valid
            if not valid:
                return ToolResult(call.id, "failed", {"status": "state_changed",
                    "message": "任务依赖的物品/地点已被纠正，重新查询并更新目标后才能继续动作。"})

        async def invoke() -> Any:
            value = spec.handler(call, context)
            return await value if inspect.isawaitable(value) else value

        task = asyncio.create_task(invoke(), name=f"tool:{call.name}:{call.id}")
        self._inflight[call.id] = task
        self._owners[call.id] = context
        try:
            done, _ = await asyncio.wait({task}, timeout=spec.timeout_sec)
            if not done:
                task.cancel()
                # A handler that suppresses cancellation must not hold the
                # Brain loop hostage. Retrieve any eventual exception quietly.
                self._watch_late_result(task, call, context)
                return ToolResult(
                    call.id,
                    "failed",
                    f"{call.name} timed out after {spec.timeout_sec:g}s",
                )
            content = task.result()
            return self._result(call, content)
        except asyncio.CancelledError:
            if not task.cancelling():
                task.cancel()
            self._watch_late_result(task, call, context)
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            return ToolResult(call.id, "cancelled", "cancelled")
        except Exception as exc:
            return ToolResult(call.id, "failed", str(exc) or type(exc).__name__)
        finally:
            self._inflight.pop(call.id, None)
            self._owners.pop(call.id, None)

    async def execute_many(
        self,
        calls: tuple[ToolCall, ...],
        context: InvocationContext,
    ) -> tuple[ToolResult, ...]:
        # Model order is deterministic. Parallel execution can be introduced
        # later per ToolSpec without changing the Brain/Control protocol.
        results: list[ToolResult] = []
        for call in calls:
            results.append(await self.execute(call, context))
        return tuple(results)

    def cancel(self, call_id: str) -> bool:
        task = self._inflight.get(call_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    def cancel_scope(self, context: InvocationContext) -> int:
        matches = [
            call_id
            for call_id, owner in self._owners.items()
            if owner.scope == context.scope
            and owner.session_id == context.session_id
            and (not context.task_id or owner.task_id == context.task_id)
            and (not context.turn_id or owner.turn_id == context.turn_id)
        ]
        owners = [context, *(self._owners[call_id] for call_id in matches)]
        for owner in owners:
            if owner.turn_id:
                self._cancelled_turns[self._turn_key(owner)] = None
        while len(self._cancelled_turns) > 256:
            self._cancelled_turns.popitem(last=False)
        return sum(1 for call_id in matches if self.cancel(call_id))

    def is_current_execution(self, context: InvocationContext) -> bool:
        """Whether this coroutine is a tool owned by the given scope."""
        current = asyncio.current_task()
        return any(
            self._inflight.get(call_id) is current
            and owner.scope == context.scope
            and owner.task_id == context.task_id
            and owner.session_id == context.session_id
            for call_id, owner in self._owners.items()
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "inflight": [
                {
                    "call_id": call_id,
                    "scope": owner.scope,
                    "task_id": owner.task_id,
                    "turn_id": owner.turn_id,
                }
                for call_id, owner in self._owners.items()
            ]
        }


def _validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> str:
    function = schema.get("function") if isinstance(schema, dict) else None
    parameters = function.get("parameters") if isinstance(function, dict) else None
    if not isinstance(parameters, dict):
        return ""
    if parameters.get("type") == "object" and not isinstance(arguments, dict):
        return "tool arguments must be an object"
    required = parameters.get("required") or []
    missing = [str(name) for name in required if name not in arguments]
    if missing:
        return "missing required arguments: " + ", ".join(missing)
    if parameters.get("additionalProperties") is False:
        properties = parameters.get("properties") or {}
        unknown = [name for name in arguments if name not in properties]
        if unknown:
            return "unknown arguments: " + ", ".join(unknown)
    return ""


def _retrieve_task_exception(task: asyncio.Task[Any]) -> None:
    if task.cancelled():
        return
    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass
