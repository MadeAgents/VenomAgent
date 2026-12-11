# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from main_agent.runtime.content.work.plans import PlanBoard
from main_agent.runtime.content.work.tasks import TaskBoard

from ..contracts import InvocationContext, ToolCall, ToolSpec


def _terminal_schema(
    name: str,
    description: str,
    *,
    message_required: bool,
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "一句话简短文本。",
                    },
                },
                "required": ["message"] if message_required else [],
                "additionalProperties": False,
            },
        },
    }


TASK_COMPLETE_SCHEMA = _terminal_schema(
    "task_complete",
    "当前任务中由 Task Brain 负责的执行部分已结束。message 写结果或关键结论；"
    "还有说话事项时必须注明尚未播报、对象和内容，交由 Interaction 兑现，不表示已送达。"
    "误收纯说话任务也以此交接，不算失败；没有汇报或交接内容时可省略 message。",
    message_required=False,
)
TASK_FAIL_SCHEMA = _terminal_schema(
    "task_fail",
    "Task Brain 负责的执行部分确实无法完成。message 一句话写明原因。"
    "没有 speak 能力或需要 Interaction 说话不算失败；执行已结束用 task_complete 交接，"
    "当前阶段受阻但以后可以恢复时用 task_pause。",
    message_required=True,
)
TASK_PAUSE_SCHEMA = _terminal_schema(
    "task_pause",
    "当前执行阶段无法继续但任务以后仍可恢复。message 必须简短说明已完成的进展、阻塞原因和恢复条件；"
    "将任务标为 paused（pause_reason=blocked），释放执行槽，其他排队任务可继续执行；"
    "本任务由 Interaction 使用 task_manage resume 重新排队恢复。单独调用。",
    message_required=True,
)


def task_tools(
    task_board: TaskBoard,
    *,
    plan_board: PlanBoard | None = None,
) -> tuple[ToolSpec, ...]:
    async def finish(
        call: ToolCall,
        context: InvocationContext,
        state: str,
        message: str,
    ) -> dict[str, Any]:
        if not context.task_id:
            raise ValueError(f"{call.name} requires current task_id")
        task = await task_board.transition(
            context.task_id,
            state,  # type: ignore[arg-type]
            message=message,
        )
        payload = task.model_dump(mode="json")
        return payload

    async def complete(call: ToolCall, context: InvocationContext) -> dict[str, Any]:
        # An omitted summary clears any stale progress note: it must not
        # survive into the terminal record as a delivery claim. Brevity of a
        # given summary is a prompt contract, not a runtime gate.
        return await finish(
            call,
            context,
            "completed",
            message=str(call.arguments.get("message") or "").strip(),
        )

    async def fail(call: ToolCall, context: InvocationContext) -> dict[str, Any]:
        return await finish(
            call,
            context,
            "failed",
            message=str(call.arguments.get("message") or "").strip(),
        )

    async def task_pause(call: ToolCall, context: InvocationContext) -> dict[str, Any]:
        message = str(call.arguments.get("message") or "").strip()
        if not message:
            raise ValueError(
                "task_pause requires a non-empty message explaining progress, blocker and resume condition"
            )
        if not context.task_id:
            raise ValueError("task_pause requires current task_id")
        task = task_board.get(context.task_id)
        if task is None or task.state != "running":
            raise ValueError("task_pause requires a running task")
        # Runner records this result before pausing: the scheduler may cancel
        # the active coroutine as soon as it observes the phase-terminal state.
        return {
            "paused": True,
            "pause_reason": "blocked",
            "message": message,
            "resume_by": "interaction",
        }

    return (
        ToolSpec(
            name="task_pause",
            schema=TASK_PAUSE_SCHEMA,
            handler=task_pause,
            scopes=frozenset({"task"}),
            timeout_sec=5.0,
        ),
        ToolSpec(
            name="task_complete",
            schema=TASK_COMPLETE_SCHEMA,
            handler=complete,
            scopes=frozenset({"task"}),
            timeout_sec=5.0,
        ),
        ToolSpec(
            name="task_fail",
            schema=TASK_FAIL_SCHEMA,
            handler=fail,
            scopes=frozenset({"task"}),
            timeout_sec=5.0,
        ),
    )
