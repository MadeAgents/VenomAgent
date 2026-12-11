# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from main_agent.runtime import TaskBoard
from main_agent.runtime.content.work.task_frames import TaskFrameBoard
from main_agent.runtime.content.work.task_inputs import TaskInbox
from main_agent.contracts.output import split_speech_text
from main_agent.runtime.content.work.mission import MissionStateError, MissionStore
from main_agent.runtime.content.work.reminder import ReminderError, ReminderStore

from ..contracts import InvocationContext, ToolCall, ToolSpec


_SPEAK_SCHEMA = {
    "type": "function",
    "function": {
        "name": "speak",
        "description": "向用户播报 text，调用会打断当前正在播报的话。调用前确认是否正在播报，并判断新信息是否值得打断；不值得打断时暂不调用，待当前播报结束后再说。text 只填写要说的话，默认25字以内，根据当前任务或话题直接说重点，不要套话；仅用户明确要求详细汇报时不限字数。",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "delivery": {
                    "type": "object", "description": "为任务正式转达时填写；接收人须已确认，content 复制原待转达内容用于判重。",
                    "properties": {"task_id": {"type": "string"}, "recipient": {"type": "string"},
                                   "content": {"type": "string"}},
                    "required": ["task_id", "recipient", "content"], "additionalProperties": False,
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
}

_SILENT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "silent",
        "description": "保持沉默。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}

_SPEECH_CONTROL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "speech_control",
        "description": "切换声音输出。",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["mute", "unmute"],
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
}


_TASK_CREATE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "task_create",
        "description": (
            "创建并提交当前可执行的外部动作任务，由 Task Brain 执行；已有任务运行时排队。独立诉求分别创建。"
            "不确定能力时先用 catalog_list(kind=tool) 查询；仅为已实现且 via_task=true 的工具安排执行任务。"
        ),
        "parameters": {
            "type": "object",
            "properties": {

                "content": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "写清动作、对象、必要约束和完成标准；补全指代，保留用户指定的数量、方向、顺序及交接要求。不编排设备工具；纯播报用 speak，未来条件或周期安排用 Mission/Reminder。"
                    ),
                },
                "origin": {
                    "type": "string",
                    "enum": ["user", "mission"],
                    "description": "普通任务默认 user；Mission 子任务填 mission。",
                },
                "purpose": {
                    "type": "string",
                    "enum": ["general", "reply_turn"],
                    "description": "系统内部参数，普通任务省略。",
                },
                "mission_id": {
                    "type": "string",
                    "description": "origin=mission 时必填，复制未结束的 Mission ID。",
                },
            },
            "required": ["content"],
            "additionalProperties": False,
        },
    },
}

_MISSION_CREATE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "mission_create",
        "description": (
            "创建跟踪事项（Mission）：需要持续跟进到有结局的一件事，一句话写清要跟进什么。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "最终交付物及完成界线，一句话。"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
}

_MISSION_UPDATE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "mission_update",
        "description": "修改跨步骤承诺的内容或备注，不改变其状态。",
        "parameters": {
            "type": "object",
            "properties": {
                "mission_id": {"type": "string"},
                "text": {"type": "string", "description": "修改后的描述，一句话。"},
                "note": {
                    "type": "string",
                    "description": "备注：当前判断、下一步打算或失败原因。",
                },
            },
            "required": ["mission_id"],
            "additionalProperties": False,
        },
    },
}

_MISSION_MANAGE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "mission_manage",
        "description": "阻塞、暂停、恢复或结束跨步骤承诺；暂停或结束前先处理关联的未完成 Task。",
        "parameters": {
            "type": "object",
            "properties": {
                "mission_id": {"type": "string"},
                "action": {"type": "string", "enum": ["block", "pause", "resume", "complete", "fail", "cancel"]},
                "note": {"type": "string", "description": "当前判断或结果；fail 时必填原因。"},
            },
            "required": ["mission_id", "action"],
            "additionalProperties": False,
        },
    },
}

_REMINDER_TIMES = {
    "at": {"type": "string", "description": "带时区的 ISO 8601 日期时间。"},
    "after_sec": {"type": "integer", "minimum": 1, "description": "本次指令时间之后多少秒，Runtime 负责换算。"},
    "daily": {"type": "object", "properties": {
        "time": {"type": "string", "description": "每天当地 HH:MM 时间。"},
        "timezone": {"type": "string", "description": "IANA 时区，例如 Asia/Shanghai。"}},
        "required": ["time", "timezone"], "additionalProperties": False},
    "interval_sec": {"type": "integer", "minimum": 1, "description": "固定秒间隔。"},
}

_REMINDER_CREATE_SCHEMA = {
    "type": "function", "function": {
        "name": "reminder_create",
        "description": "登记未来关注。at、after_sec、daily、interval_sec 最多选一个；全省略则将 text 作为条件委托常驻看板。条件、动作、一次或持续要求及结束条件写进 text；一次兑现后也须显式关闭。成功回执才代表已登记。",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string", "description": "未来需要处理的事项，一句话。"},
            **_REMINDER_TIMES,
        }, "required": ["text"], "additionalProperties": False},
    },
}

_REMINDER_UPDATE_SCHEMA = {
    "type": "function", "function": {
        "name": "reminder_update",
        "description": "修改提醒。只改 text 保留时间安排；四个时间参数互斥，更换时间会撤销旧的待处理投递。at=null 转成常驻条件委托。",
        "parameters": {"type": "object", "properties": {
            "reminder_id": {"type": "string"},
            "text": {"type": "string"},
            **_REMINDER_TIMES,
            "at": {"type": ["string", "null"]},
        }, "required": ["reminder_id"], "additionalProperties": False},
    },
}

_REMINDER_CLOSE_SCHEMA = {
    "type": "function", "function": {
        "name": "reminder_close", "description": "关闭已兑现或被撤销的提醒。",
        "parameters": {"type": "object", "properties": {
            "reminder_id": {"type": "string"},
        }, "required": ["reminder_id"], "additionalProperties": False},
    },
}

_REMINDER_RESOLVE_SCHEMA = {"type": "function", "function": {
    "name": "reminder_resolve", "description": (
        "记录条件委托的本次处理，不关闭委托。source_ref 复用当前证据中的相遇、语音段或观察引用；"
        "同一情况保持同一引用，不因换帧或复检重建引用。handled=本次已安排或兑现；deferred=延期；"
        "dismissed=本次跳过；cleared=有新证据确认原条件已解除。note 写实际结果。"
        "handled 须与本轮成功动作对应，播报等待播放成功；一次性要求兑现后再显式 reminder_close。"),
    "parameters": {"type": "object", "properties": {
        "reminder_id": {"type": "string"},
        "source_ref": {"type": "string"},
        "note": {"type": "string"},
        "outcome": {"type": "string", "enum": ["handled", "deferred", "dismissed", "cleared"]},
    }, "required": ["reminder_id", "source_ref", "note", "outcome"], "additionalProperties": False},
}}

_REMINDER_MANAGE_SCHEMA = {"type": "function", "function": {
    "name": "reminder_manage", "description": "显式暂停、恢复或关闭 Reminder；关闭条件委托才能停止以后的关注。",
    "parameters": {"type": "object", "properties": {
        "reminder_id": {"type": "string"}, "action": {"type": "string", "enum": ["pause", "resume", "close"]}},
        "required": ["reminder_id", "action"], "additionalProperties": False}}}

_REMINDER_LIST_SCHEMA = {"type": "function", "function": {
    "name": "reminder_list", "description": "按需查询本会话的定时安排及条件委托，供查看、修改或取消；定时规则不常驻看板。",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}

_STOP_SCHEMA = {
    "type": "function",
    "function": {
        "name": "stop",
        "description": (
            "立即取消所有未结束的任务并中断当前播报。用户表达停止、放弃意图时调用，"
            "调用后用一句话简短确认即可。"
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
}

STOP_ACK_TEXT = "好的，已停止"


def interaction_tools(
    task_board: TaskBoard,
    *,
    mission_store: MissionStore | None = None,
    reminder_store: ReminderStore | None = None,
    task_inputs: TaskInbox | None = None,
    task_frames: TaskFrameBoard | None = None,
    output_state: Any | None = None,
    object_store: Any | None = None,
    on_speak: Callable[..., Awaitable[None] | None] | None = None,
    on_interrupt: Callable[[str], Awaitable[None] | None] | None = None,
    on_device_stop: Callable[[str], Awaitable[Any] | Any] | None = None,
    on_speech_control: Callable[[str], Awaitable[Any] | Any] | None = None,
    speaker_turn_policy: Any | None = None,
) -> tuple[ToolSpec, ...]:
    # Serialize Mission status changes with child admission. Otherwise a pause
    # can pass its live-child check while a new Task is being submitted.
    mission_dispatch_lock = asyncio.Lock()

    async def speak(call: ToolCall, context: InvocationContext) -> Any:
        text, _ = split_speech_text(call.arguments.get("text"))
        if not text:
            raise ValueError("speak requires text")
        if call.arguments.get("delivery") is not None:
            delivery = call.arguments["delivery"]
            task_id = str(delivery.get("task_id") or "") if isinstance(delivery, dict) else ""
            if output_state is None:
                raise RuntimeError("output state is not configured")
            output_state.deliveries.reserve(call, context, task_board.get(task_id))
        if on_speak is not None:
            # scope ("interaction"/"task") tells the audio boundary and the
            # gate which brain owns the broadcast they may have to cut.
            try:
                result = on_speak(str(call.arguments.get("text") or ""), origin=str(context.scope or ""),
                                  turn_id=context.turn_id, call_id=call.id)
                if hasattr(result, "__await__"):
                    result = await result  # type: ignore[misc]
                if isinstance(result, dict):
                    return result
            except BaseException:
                if output_state is not None:
                    output_state.deliveries.failed(call.id)
                raise
        return text

    async def silent(call: ToolCall, context: InvocationContext) -> str:
        del call, context
        return ""

    async def speech_control(call: ToolCall, context: InvocationContext) -> Any:
        del context
        action = str(call.arguments.get("action") or "").strip().lower()
        if action not in {"mute", "unmute"}:
            raise ValueError("speech_control action must be mute or unmute")
        if on_speech_control is None:
            raise RuntimeError("speech control is not configured")
        result = on_speech_control(action)
        if hasattr(result, "__await__"):
            result = await result  # type: ignore[misc]
        return result if result is not None else {"muted": action == "mute"}

    async def task_create(call: ToolCall, context: InvocationContext) -> dict[str, Any]:
        if str(call.arguments.get("origin") or "user").strip() == "mission":
            async with mission_dispatch_lock:
                return await create_task(call, context)
        return await create_task(call, context)

    async def create_task(call: ToolCall, context: InvocationContext) -> dict[str, Any]:
        raw_content = call.arguments.get("content")
        if not isinstance(raw_content, str) or not raw_content.strip():
            raise ValueError("task_create requires non-empty content prepared by Interaction")
        content = raw_content.strip()
        origin = str(call.arguments.get("origin") or "user").strip() or "user"
        if origin not in {"user", "mission"}:
            raise ValueError("task_create origin must be user or mission")
        purpose = str(call.arguments.get("purpose") or "general").strip() or "general"
        if purpose not in {"general", "reply_turn"}:
            raise ValueError("task_create purpose must be general or reply_turn")
        if purpose == "reply_turn":
            if origin != "user":
                raise ValueError("reply_turn must be a user-origin task")
            if speaker_turn_policy is None:
                return {"status": "skipped", "created": False, "reason": "unsupported_embodiment"}
        explicitly_start = call.arguments.get("explicitly_start", False)
        if not isinstance(explicitly_start, bool):
            raise ValueError("task_create explicitly_start must be boolean")
        if explicitly_start and origin != "user":
            raise ValueError("task_create explicitly_start is only valid for origin=user")
        mission_id = str(call.arguments.get("mission_id") or "").strip()
        if origin == "mission":
            if mission_store is None:
                raise RuntimeError("mission store is not configured")
            if not mission_id:
                raise ValueError(
                    "task_create origin=mission requires mission_id; "
                    f"active missions: {_describe_active_missions(mission_store)}"
                )
            if not any(
                mission.id == mission_id and mission.status == "active" for mission in mission_store.unfinished()
            ):
                raise ValueError(
                    f"task_create found no active mission {mission_id}; "
                    f"active missions: {_describe_active_missions(mission_store)}"
                )
        elif mission_id:
            raise ValueError("task_create mission_id is only valid with origin=mission")
        session_id = str(getattr(context, "session_id", "default") or "default")
        source_timestamp_ms = max(
            0, int(getattr(context, "source_timestamp_ms", 0) or 0)
        )
        memory_refs = tuple(str(ref) for ref in call.arguments.get("memory_refs") or ())
        memory_revision = int(call.arguments.get("memory_revision") or 0)
        if memory_refs:
            try:
                valid = object_store is not None and await asyncio.to_thread(
                    object_store.dependencies_valid, memory_refs, memory_revision)
            except Exception:
                valid = False
            if not valid:
                return {"status": "state_changed", "created": False,
                        "message": "引用的物品依据已失效或暂时无法确认，请重新查询后再派任务。"}
            if origin == "mission" and not any(
                mission.id == mission_id and mission.status == "active" for mission in mission_store.unfinished()
            ):
                return {"status": "state_changed", "created": False,
                        "message": "任务所属的跟踪事项已暂停、受阻或结束，请确认当前事项后再派任务。"}
        task = await task_board.submit(
            content,
            origin=origin,
            purpose=purpose,
            mission_id=mission_id,
            session_id=session_id,
            source_timestamp_ms=source_timestamp_ms,
            memory_refs=memory_refs,
            memory_revision=memory_revision,
            explicitly_start=explicitly_start,
        )
        if task_frames is not None:
            # Freeze what the user was looking at; the shared visual window
            # rolls on with the live stream and would lose it otherwise.
            task_frames.capture(task.id, session_id=session_id)
        return task.model_dump(mode="json")

    async def mission_create(call: ToolCall, context: InvocationContext) -> Any:
        del context
        if mission_store is None:
            raise RuntimeError("mission store is not configured")
        text = str(call.arguments.get("text") or "").strip()
        if not text:
            raise ValueError("mission_create requires text")
        try:
            state = await mission_store.create_mission(text)
            return state.model_dump(mode="json")
        except MissionStateError as exc:
            raise ValueError(
                f"{exc}; active missions: {_describe_active_missions(mission_store)}"
            ) from exc

    async def mission_update(call: ToolCall, context: InvocationContext) -> Any:
        del context
        if mission_store is None:
            raise RuntimeError("mission store is not configured")
        mission_id = str(call.arguments.get("mission_id") or "").strip()
        if not mission_id:
            raise ValueError(
                "mission_update requires mission_id; "
                f"active missions: {_describe_active_missions(mission_store)}"
            )
        try:
            state = await mission_store.update_mission(
                mission_id,
                text=_optional(call.arguments, "text"),
                note=_optional(call.arguments, "note"),
            )
            return state.model_dump(mode="json")
        except MissionStateError as exc:
            raise ValueError(
                f"{exc}; active missions: {_describe_active_missions(mission_store)}"
            ) from exc

    async def mission_manage(call: ToolCall, context: InvocationContext) -> Any:
        async with mission_dispatch_lock:
            return await manage_mission(call, context)

    async def manage_mission(call: ToolCall, context: InvocationContext) -> Any:
        del context
        if mission_store is None:
            raise RuntimeError("mission store is not configured")
        mission_id = str(call.arguments.get("mission_id") or "").strip()
        action = str(call.arguments.get("action") or "").strip()
        if action in {"pause", "complete", "fail", "cancel"}:
            live = [task.id for task in task_board.snapshot() if task.mission_id == mission_id and task.state not in {"completed", "failed", "cancelled"}]
            if live:
                raise ValueError(f"stop or finish linked Tasks first: {', '.join(live)}")
        try:
            state = await mission_store.manage_mission(
                mission_id, action, note=str(call.arguments.get("note") or "")
            )
            if action in {"complete", "fail", "cancel"} and reminder_store is not None:
                for reminder in tuple(reminder_store.active()):
                    if reminder.mission_id == mission_id:
                        await reminder_store.close(reminder.id)
            return state.model_dump(mode="json")
        except MissionStateError as exc:
            raise ValueError(
                f"{exc}; active missions: {_describe_active_missions(mission_store)}"
            ) from exc

    def _at_ms(value: Any) -> int:
        try:
            parsed = datetime.fromisoformat(str(value).strip())
        except (ValueError, TypeError) as exc:
            raise ValueError("at must be an ISO 8601 date-time with timezone") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("at must include a timezone offset")
        return int(parsed.timestamp() * 1000)

    async def reminder_create(call: ToolCall, context: InvocationContext) -> Any:
        if reminder_store is None:
            raise RuntimeError("reminder store is not configured")
        if any(key in call.arguments for key in ("event", "repeat", "mission_id")):
            raise ValueError("conditions belong in text; event, repeat and mission_id are not Reminder parameters")
        if sum(key in call.arguments for key in _REMINDER_TIMES) > 1:
            raise ValueError("at, after_sec, daily and interval_sec are mutually exclusive")
        at_ms = _at_ms(call.arguments["at"]) if "at" in call.arguments else None
        try:
            row = await reminder_store.create(
                str(call.arguments.get("text") or ""), at_ms=at_ms,
                interval_sec=call.arguments.get("interval_sec"), after_sec=call.arguments.get("after_sec"),
                daily=call.arguments.get("daily"), source_timestamp_ms=context.source_timestamp_ms,
                session_id=context.session_id,
            )
            return row.model_dump(mode="json")
        except (ReminderError, ValueError) as exc:
            raise ValueError(str(exc)) from exc

    async def reminder_update(call: ToolCall, context: InvocationContext) -> Any:
        if reminder_store is None:
            raise RuntimeError("reminder store is not configured")
        current = reminder_store.get(str(call.arguments.get("reminder_id") or ""))
        if current is None or current.session_id != context.session_id:
            raise ValueError("unknown reminder in this session")
        if any(key in call.arguments for key in ("event", "repeat")):
            raise ValueError("conditions and repetition belong in text")
        if sum(key in call.arguments for key in _REMINDER_TIMES) > 1:
            raise ValueError("at, after_sec, daily and interval_sec are mutually exclusive")
        changes: dict[str, Any] = {}
        if "text" in call.arguments:
            changes["text"] = call.arguments["text"]
        if "at" in call.arguments:
            changes["at_ms"] = _at_ms(call.arguments["at"]) if call.arguments["at"] is not None else None
        for key in ("interval_sec", "after_sec", "daily"):
            if key in call.arguments:
                changes[key] = call.arguments[key]
        try:
            row = await reminder_store.update(str(call.arguments.get("reminder_id") or ""),
                source_timestamp_ms=context.source_timestamp_ms, **changes)
            return row.model_dump(mode="json")
        except (ReminderError, ValueError) as exc:
            raise ValueError(str(exc)) from exc

    async def reminder_close(call: ToolCall, context: InvocationContext) -> Any:
        if reminder_store is None:
            raise RuntimeError("reminder store is not configured")
        current = reminder_store.get(str(call.arguments.get("reminder_id") or ""))
        if current is None or current.session_id != context.session_id:
            raise ValueError("unknown reminder in this session")
        try:
            row = await reminder_store.close(str(call.arguments.get("reminder_id") or ""))
            return row.model_dump(mode="json")
        except ReminderError as exc:
            raise ValueError(str(exc)) from exc

    async def reminder_resolve(call: ToolCall, context: InvocationContext) -> Any:
        if reminder_store is None:
            raise RuntimeError("reminder store is not configured")
        reminder = reminder_store.get(str(call.arguments.get("reminder_id") or ""))
        if reminder is None or reminder.session_id != context.session_id:
            raise ValueError("unknown condition reminder in this session")
        outcome = call.arguments["outcome"]
        if outcome not in {"handled", "deferred", "dismissed", "cleared"}:
            raise ValueError("unknown condition outcome")
        return await reminder_store.record_condition(reminder.id, str(call.arguments.get("source_ref") or ""),
            str(call.arguments.get("note") or ""), "pending" if outcome == "handled" else outcome)

    async def reminder_manage(call: ToolCall, context: InvocationContext) -> Any:
        if reminder_store is None:
            raise RuntimeError("reminder store is not configured")
        reminder = reminder_store.get(str(call.arguments.get("reminder_id") or ""))
        if reminder is None or reminder.session_id != context.session_id:
            raise ValueError("unknown reminder in this session")
        return (await reminder_store.manage(reminder.id, str(call.arguments.get("action") or ""))).model_dump(mode="json")

    async def reminder_list(call: ToolCall, context: InvocationContext) -> Any:
        if reminder_store is None:
            raise RuntimeError("reminder store is not configured")
        return [row.model_dump(mode="json") for row in reminder_store.snapshot().reminders
                if row.session_id == context.session_id and row.status != "closed"]

    async def task_manage(call: ToolCall, context: InvocationContext) -> dict[str, Any]:
        action = str(call.arguments.get("action") or "").strip().lower()
        task_id = str(call.arguments.get("task_id") or "").strip()
        task = task_board.get(task_id)
        if task is None or task.session_id != context.session_id:
            raise ValueError("unknown task in this session")
        if "interrupt" in call.arguments and action != "supplement":
            raise ValueError("interrupt is only valid for supplement")
        if "pause_reason" in call.arguments and action != "pause":
            raise ValueError("pause_reason is only valid for pause")
        if action == "supplement":
            if task_inputs is None:
                raise RuntimeError("task supplements are not configured")
            if task.state not in {"queued", "running", "paused"}:
                raise ValueError("task supplement requires a queued, running or paused task")
            supplement = task_inputs.append(
                task_id,
                str(call.arguments.get("content") or ""),
                session_id=context.session_id,
                source_timestamp_ms=context.source_timestamp_ms,
                interrupt=call.arguments.get("interrupt", False),
                event_name=str((context.decision_context.get("subscribed_event") or {}).get("name") or ""),
            )
            return {
                "task_id": task_id,
                "accepted": True,
                "interrupt": supplement.interrupt,
                "timestamp_ms": supplement.timestamp_ms,
            }
        if action == "resume" and "content" in call.arguments:
            if task_inputs is None:
                raise RuntimeError("task supplements are not configured")
            task = task_board.get(task_id)
            if task is None or task.state != "paused":
                raise ValueError("resume content is only valid for a paused task")
            task_inputs.append(
                task_id,
                str(call.arguments.get("content") or ""),
                session_id=context.session_id,
                source_timestamp_ms=context.source_timestamp_ms,
            )
        task = await task_board.manage(
            task_id, action, message=call.arguments.get("message"),
            pause_reason=call.arguments.get("pause_reason"),
        )
        return task.model_dump(mode="json")

    async def stop(call: ToolCall, context: InvocationContext) -> dict[str, Any]:
        del call
        # The board cancels running and pending work atomically. Its scheduler
        # listener then aborts the active runner and its in-flight tool call.
        cancelled = [task.id for task in await task_board.cancel_all()]
        if on_interrupt is not None:
            value = on_interrupt("user_stop")
            if hasattr(value, "__await__"):
                await value  # type: ignore[misc]
        result = {"stopped": True, "cancelled_tasks": cancelled}
        if on_device_stop is not None:
            # Wired only when the device registered a stop/soft_stop tool:
            # that call is the authoritative stop, sent as a real tool_call
            # to the device (tool_cancel alone only aborts the in-flight
            # call). Without a registered device stop this stays unset and
            # the built-in default above is the whole stop. Best effort — a
            # failed device stop must never break the local stop or its
            # spoken ack.
            try:
                outcome = on_device_stop(context.session_id)
                if hasattr(outcome, "__await__"):
                    outcome = await outcome  # type: ignore[misc]
            except Exception:
                outcome = None
            summary = _device_stop_summary(outcome)
            if summary is not None:
                result["device_stop"] = summary
        return result

    return (
        ToolSpec("speak", _SPEAK_SCHEMA, speak, frozenset({"interaction"}), timeout_sec=60.0, effect="external"),
        ToolSpec("silent", _SILENT_SCHEMA, silent, frozenset({"interaction"}), timeout_sec=2.0),
        ToolSpec(
            "speech_control",
            _SPEECH_CONTROL_SCHEMA,
            speech_control,
            frozenset({"interaction"}),
            timeout_sec=5.0,
            effect="external",
        ),
        ToolSpec("task_create", _TASK_CREATE_SCHEMA, task_create, frozenset({"interaction"}), timeout_sec=5.0),
        ToolSpec(
            "mission_create",
            _MISSION_CREATE_SCHEMA,
            mission_create,
            frozenset({"interaction"}),
            timeout_sec=10.0,
        ),
        ToolSpec(
            "mission_update",
            _MISSION_UPDATE_SCHEMA,
            mission_update,
            frozenset({"interaction"}),
            timeout_sec=10.0,
        ),
        ToolSpec(
            "mission_manage",
            _MISSION_MANAGE_SCHEMA,
            mission_manage,
            frozenset({"interaction"}),
            timeout_sec=10.0,
        ),
        ToolSpec("reminder_create", _REMINDER_CREATE_SCHEMA, reminder_create, frozenset({"interaction"}), timeout_sec=10.0),
        ToolSpec("reminder_update", _REMINDER_UPDATE_SCHEMA, reminder_update, frozenset({"interaction"}), timeout_sec=10.0),
        ToolSpec("reminder_close", _REMINDER_CLOSE_SCHEMA, reminder_close, frozenset({"interaction"}), timeout_sec=10.0),
        ToolSpec("reminder_resolve", _REMINDER_RESOLVE_SCHEMA, reminder_resolve, frozenset({"interaction"}), timeout_sec=10.0),
        ToolSpec("reminder_manage", _REMINDER_MANAGE_SCHEMA, reminder_manage, frozenset({"interaction"}), timeout_sec=10.0),
        ToolSpec("reminder_list", _REMINDER_LIST_SCHEMA, reminder_list, frozenset({"interaction"}), timeout_sec=5.0, effect="read"),
        ToolSpec("stop", _STOP_SCHEMA, stop, frozenset({"interaction"}), timeout_sec=5.0, effect="external"),
        ToolSpec(
            "task_manage",
            _task_manage_schema(supplements_enabled=task_inputs is not None),
            task_manage,
            frozenset({"interaction"}),
            timeout_sec=5.0,
        ),
    )


def _device_stop_summary(outcome: Any) -> dict[str, Any] | None:
    """Flatten the device-stop dispatch outcome for the stop tool result."""

    if outcome is None:
        return None
    if isinstance(outcome, dict):
        return outcome
    status = str(getattr(outcome, "status", "") or "")
    if not status:
        return None
    summary = {"status": status}
    error = str(getattr(outcome, "error", "") or "")
    if error:
        summary["error"] = error
    return summary




def _describe_active_missions(store: MissionStore) -> str:
    """One line naming every unfinished mission — same copy-safe addressing
    contract used by Mission tools."""

    missions = store.unfinished()
    if not missions:
        return "无在册跟踪事项"
    return "；".join(
        f"{mission.id}({mission.status}) "
        f"{mission.text}"
        for mission in missions
    )


def _optional(arguments: dict[str, Any], key: str) -> str | None:
    """None when absent, the stripped value when present (empty string counts)."""

    if key not in arguments:
        return None
    return str(arguments.get(key) or "").strip()


def _task_manage_schema(*, supplements_enabled: bool) -> dict[str, Any]:
    actions = ["pause", "resume", "cancel", "complete"]
    properties: dict[str, Any] = {
        "task_id": {"type": "string"},
        "action": {"type": "string", "enum": actions},
        "message": {"type": "string", "description": "记录暂停、取消等操作的原因；complete 时必填，说明原任务完成的实际依据；转达须已完成播报。"},
        "pause_reason": {
            "type": "string", "enum": ["user_requested", "blocked"],
            "description": "仅 pause：用户主动暂停用 user_requested（默认），执行受阻用 blocked。",
        },
    }
    description = "暂停、恢复、取消或主动完成任务；complete 适用于 running/paused，全部要求已达成才完成；resume 将 paused 任务重新排队。user_requested 仅在用户明确要求继续时恢复；blocked 在确认阻塞解除后恢复。"
    if supplements_enabled:
        actions.append("supplement")
        properties["content"] = {
            "type": "string",
            "description": "转发给 Task Brain 的补充信息；resume 时先保存补充再恢复执行。",
        }
        properties["interrupt"] = {
            "type": "boolean",
            "default": False,
            "description": "仅 supplement：true 中断当前推理和动作后重新决策；false 等当前执行轮结束，在下一次决策前应用补充。默认 false。",
        }
        description += "新消息统一用 supplement；排队或暂停时只保存、不启动任务，interrupt 仅控制运行中的执行是否中断。恢复用 resume，也可附 content。"
    return {
        "type": "function",
        "function": {
            "name": "task_manage",
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": ["task_id", "action"],
                "additionalProperties": False,
            },
        },
    }
