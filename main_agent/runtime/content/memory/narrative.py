# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Historical facts for Interaction and its memory, never a Task execution log."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

from main_agent.runtime.content.memory.timeline import RuntimeEvent

TERMINAL = {"completed": "已标记完成", "failed": "执行失败", "cancelled": "已取消"}
TASK_STATES = {
    "staged": "已创建，待提交", "queued": "已创建并提交，排队中",
    "running": "开始运行", "paused": "已暂停", "suspended": "已挂起",
    **TERMINAL,
}
TOOLS = frozenset({"speak", "defer", "speech_control", "stop", "task_create",
                   "task_manage", "mission_create", "mission_update", "mission_manage",
                   "reminder_create", "reminder_update", "reminder_close",
                   "goal_track", "memory_search", "take_note"})


def _text(value: Any) -> str:
    return str(value or "").strip()


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def historical_events(
    events: Iterable[RuntimeEvent], *, include_task_lifecycle: bool = False,
) -> tuple[RuntimeEvent, ...]:
    """Annotate once before clipping; source events/IDs remain unchanged in storage.

    Interaction includes committed lifecycle changes; memory keeps its existing
    terminal-only snapshot policy. Tool returns are fallback evidence when no
    matching snapshot exists. Matching always requires the same session/task.
    """
    ordered = sorted(events, key=lambda e: e.timestamp_ms)
    terminals = {
        (e.session_id, e.data.get("id") or e.ref, e.data.get("state"),
         _text(e.data.get("message")))
        for e in ordered if e.kind == "task_state" and e.data.get("state") in TERMINAL
    }
    names: dict[tuple[str, str], str] = {}
    last_states: dict[tuple[str, str], tuple[str, str]] = {}
    merged_sources: dict[str, list[tuple[str, str]]] = {}
    stop_owners: dict[str, RuntimeEvent] = {}
    stop_feedback: dict[str, list[str]] = {}
    lifecycle_states: dict[tuple[str, str, str], list[RuntimeEvent]] = {}
    event_positions = {(event.session_id, event.id): index for index, event in enumerate(ordered)}
    call_starts: dict[tuple[str, str, str], int] = {}
    prior_states: dict[tuple[str, str], str] = {}
    if include_task_lifecycle:
        for event in ordered:
            if event.kind != "task_state":
                continue
            task_id = _text(event.data.get("id") or event.ref)
            state = _text(event.data.get("state"))
            key = (event.session_id, task_id)
            previous = event.data.get("previous_state", prior_states.get(key, ""))
            prior_states[key] = state
            if task_id and state in TASK_STATES and state != previous:
                lifecycle_states.setdefault((*key, state), []).append(event)
    for stop in ordered:
        if stop.kind != "tool_completed" or stop.data.get("tool_name") != "stop" or stop.data.get("status", "completed") != "completed":
            continue
        ids = _mapping(stop.data.get("content")).get("cancelled_tasks") or ()
        for task_id in ids:
            matches = [e for e in ordered if e.kind == "task_state"
                       and e.session_id == stop.session_id
                       and (e.data.get("id") or e.ref) == task_id
                       and e.data.get("state") == "cancelled"
                       and e.timestamp_ms <= stop.timestamp_ms and e.id not in stop_owners]
            if matches:
                state = matches[-1]
                stop_owners[state.id] = stop
                stop_feedback.setdefault(stop.id, []).append(
                    f'任务「{_text(state.data.get("content"))}」已取消。'
                    + (f'已有执行反馈：{_text(state.data["message"])}' if state.data.get("message") else "")
                    + (f'（任务ID：{task_id}）' if include_task_lifecycle else ""))
    result = []
    for event in ordered:
        d = event.data
        call_ref = _text(event.ref or d.get("call_id"))
        call_key = (event.session_id, _text(d.get("scope")), call_ref)
        if event.kind == "tool_started" and call_ref:
            call_starts[call_key] = event_positions[(event.session_id, event.id)]
        if "history_text" in d:
            result.append(event)
            continue
        if event.kind == "task_state":
            key = (event.session_id, _text(d.get("id") or event.ref))
            if d.get("content"):
                names[key] = _text(d["content"])
            signature = (_text(d.get("state")), _text(d.get("message")))
            previous = last_states.get(key)
            last_states[key] = signature
            if signature == previous:
                continue
            state = _text(d.get("state"))
            if state not in (TASK_STATES if include_task_lifecycle else TERMINAL):
                continue
            previous_state = _text(d.get("previous_state", previous[0] if previous else ""))
            if include_task_lifecycle and state not in TERMINAL and state == previous_state:
                continue  # Progress/priority updates do not restart a lifecycle phase.
            if event.id in stop_owners:
                continue
            state_text = (TASK_STATES if include_task_lifecycle else TERMINAL)[state]
            if include_task_lifecycle:
                if state == "queued" and previous_state == "staged":
                    state_text = "已提交，排队中"
                elif state == "queued" and previous_state == "paused":
                    state_text = "已恢复，排队中"
                elif state == "running" and previous_state == "suspended":
                    state_text = "已恢复运行"
            body = f'后台任务「{names.get(key) or "未命名任务"}」{state_text}。'
            if d.get("message") and state in {*TERMINAL, "paused", "suspended"}:
                label = "执行反馈" if state in TERMINAL else "原因"
                body += f'{label}：{_text(d["message"])}'
            if include_task_lifecycle:
                body += f'（任务ID：{key[1]}）'
        # Retired Goal records remain readable in historical timelines.
        elif event.kind in {"plan_changed", "mission_state", "goal_state"}:
            # Current boards provide snapshots; explicit management tools below
            # record reactions, rather than replaying whole boards as new facts.
            continue
        elif event.kind in {"tool_started", "tool_completed"}:
            name = _text(d.get("tool_name"))
            if name == "thinking":
                if not (include_task_lifecycle and d.get("scope") == "task"):
                    result.append(event)
                continue
            a, c = _mapping(d.get("arguments")), _mapping(d.get("content"))
            task_id = _text(c.get("id") or c.get("task_id") or a.get("task_id") or d.get("task_id"))
            key = (event.session_id, task_id)
            if name in {"task_create", "task_manage", "task_complete", "task_fail"} and c.get("content"):
                names[key] = _text(c["content"])
            if (include_task_lifecycle and task_id and event.kind == "tool_completed"
                    and d.get("status", "completed") == "completed"):
                states: tuple[str, ...] = ()
                if name == "task_create":
                    states = (_text(c["state"]),) if c.get("submission") and c.get("state") in {"queued", "running"} else ("staged", "queued")
                elif name == "task_manage" and a.get("action") == "pause":
                    states = ("paused",)
                elif name == "task_manage" and a.get("action") == "resume":
                    states = (_text(c["state"]),) if c.get("state") in {"queued", "running"} else ("queued", "running")
                matches = [state_event for state in states
                           for state_event in lifecycle_states.get((*key, state), ())]
                start = call_starts.get(call_key, -1) if call_ref else -1
                finish = event_positions[(event.session_id, event.id)]
                matches = [e for e in matches
                           if start < event_positions[(e.session_id, e.id)] < finish]
                if matches:
                    owner = max(matches, key=lambda e: event_positions[(e.session_id, e.id)])
                    merged_sources.setdefault(owner.id, []).append((event.session_id, event.id))
                    continue
            terminal_tool = name in {"task_complete", "task_fail"}
            if terminal_tool:
                if event.kind != "tool_completed" or d.get("status", "completed") != "completed":
                    continue
                state = "completed" if name == "task_complete" else "failed"
                message = _text(c.get("message") or a.get("message"))
                if (event.session_id, task_id, state, message) in terminals:
                    matches = [e for e in ordered if e.kind == "task_state"
                               and (e.session_id, e.data.get("id") or e.ref, e.data.get("state"), _text(e.data.get("message")))
                               == (event.session_id, task_id, state, message)]
                    owner = min(matches, key=lambda e: abs(e.timestamp_ms - event.timestamp_ms))
                    merged_sources.setdefault(owner.id, []).append((event.session_id, event.id))
                    continue
                body = f'后台任务「{names.get(key) or "未命名任务"}」{TERMINAL[state]}。'
                if message:
                    body += f"执行反馈：{message}"
                if include_task_lifecycle and task_id:
                    body += f"（任务ID：{task_id}）"
            else:
                if name not in TOOLS or d.get("scope") == "task":
                    continue
                if name == "task_manage" and a.get("action") == "cancel" and (
                    event.session_id, task_id, "cancelled", _text(c.get("message"))
                ) in terminals and d.get("status", "completed") == "completed":
                    matches = [e for e in ordered if e.kind == "task_state"
                               and (e.session_id, e.data.get("id") or e.ref, e.data.get("state"), _text(e.data.get("message")))
                               == (event.session_id, task_id, "cancelled", _text(c.get("message")))]
                    owner = min(matches, key=lambda e: abs(e.timestamp_ms - event.timestamp_ms))
                    merged_sources.setdefault(owner.id, []).append((event.session_id, event.id))
                    continue
                body = tool_text(d, task_name=_text(d.get("task_name")) or names.get(key, ""), pending=event.kind == "tool_started")
                if event.id in stop_feedback:
                    body += "".join(stop_feedback[event.id])
                elif name == "stop" and c.get("cancelled_tasks") and d.get("status", "completed") == "completed":
                    body += "已取消当前任务。"
                if include_task_lifecycle and task_id and name in {"task_create", "task_manage"}:
                    body += f"（任务ID：{task_id}）"
        else:
            result.append(event)
            continue
        if body:
            sources = [(event.session_id, event.id)]
            sources.extend((e.session_id, e.id) for e in ordered if stop_owners.get(e.id) is event)
            result.append(replace(event, data={**d, "history_text": body,
                                              "history_source_events": sources}))
    return tuple(replace(e, data={**e.data, "history_source_events": [
        *e.data.get("history_source_events", [(e.session_id, e.id)]),
        *merged_sources.get(e.id, ()),
    ]}) if e.id in merged_sources else e for e in result)


def tool_text(data: dict, *, task_name: str = "", pending: bool = False) -> str:
    name = _text(data.get("tool_name"))
    a, c = _mapping(data.get("arguments")), _mapping(data.get("content"))
    if name == "memory_search" and bool(set(a) & {"object", "place"}):
        target = _text(a.get("object") or a.get("place") or a.get("text"))
        if pending:
            return f"小欧已请求物品记忆操作「{target}」，结果待确认。"
        failed = data.get("status") in {"failed", "timeout", "cancelled"} or c.get("status") in {"failed", "timeout", "disabled"} or c.get("error")
        if failed:
            return f"小欧的物品记忆查询或操作「{target}」未完成。"
        if name == "memory_search":
            outcome = "找到历史线索" if c.get("data", {}).get("objects") else "本次没有匹配记录，不代表没有见过"
            return f"小欧检索物品「{target}」：{outcome}。"
        return f"小欧处理物品记忆「{target}」：" + ("已保存。" if c.get("persisted") else "尚未确认保存。")
    task = task_name or _text(c.get("content") or a.get("content")) or "对应任务"
    action = _text(a.get("action"))
    target = _text(a.get("text") or a.get("content"))
    subject = _text(data.get("subject_name"))
    for row in c.get("missions", ()) if isinstance(c.get("missions"), list) else ():
        if isinstance(row, dict) and row.get("id") == a.get("mission_id"):
            subject = subject or _text(row.get("text"))
    for row in c.get("goals", ()) if isinstance(c.get("goals"), list) else ():
        if isinstance(row, dict) and row.get("id") == a.get("goal_id"):
            subject = subject or _text(row.get("goal"))
    if name == "task_create":
        body = f'小欧已提交后台任务「{task}」。'
    elif name == "task_manage":
        verbs = {"pause": "暂停", "resume": "恢复", "cancel": "取消"}
        if action == "supplement":
            body = f'小欧已向任务「{task_name or "对应任务"}」转交补充要求：“{_text(a.get("content"))}”。'
        else:
            body = f'小欧已{verbs.get(action, "调整")}任务「{task}」。'
    elif name == "speak":
        action = "已安排待播" if c.get("submission") == "queued" else "发言"
        body = f'小欧{action}：“{_text(a.get("text"))}”'
    elif name == "defer":
        body = f'小欧将输入“{_text(a.get("text"))}”标记为待响应。'
    elif name == "speech_control":
        body = "小欧已关闭语音输出。" if action == "mute" else "小欧已恢复语音输出。"
    elif name == "take_note":
        note = _text(a.get("text") or _mapping(a.get("object")).get("description"))
        body = (f'任务已记录笔记：“{note}”。' if c.get("scope") == "task" and c.get("status") == "recorded"
                else f'小欧已保存记忆：“{note}”。' if c.get("persisted") is True
                else f'小欧尚未确认保存记忆：“{note}”，状态：{_text(c.get("status")) or "unknown"}。')
    elif name == "memory_search":
        # Search results are old evidence, not new events to archive again.
        body = f'小欧已检索与「{_text(a.get("person") or a.get("object") or a.get("place"))}」相关的历史记忆。'
        hits = c.get("items")
        if isinstance(hits, (list, tuple)):
            body += "找到相关记录。" if hits else "未找到相关记录。"
    elif name == "stop":
        body = "小欧已处理停止请求。"
        device = _mapping(c.get("device_stop"))
        if device.get("status") == "completed":
            body += "设备停止调用返回成功。"
        elif device:
            body += f'设备停止调用状态：{_text(device.get("status"))}。{_text(device.get("error"))}'
        else:
            body += "尚无设备停止确认。"
    elif name.startswith("mission_"):
        label = "跟踪事项"
        if name == "mission_create":
            body = f'小欧已登记{label}「{target}」。'
        elif name == "mission_manage":
            outcome = {"complete": "完成", "fail": "失败", "cancel": "取消", "block": "受阻", "resume": "进行中"}.get(a.get("action"), "更新")
            body = f'小欧已将跟踪事项「{subject or "对应事项"}」标记为{outcome}。'
        else:
            body = f'小欧已更新跟踪事项「{subject or "对应事项"}」。'
            if target:
                body += f"要求：{target}。"
            if a.get("status"):
                body += "已设为进行中。"
        if a.get("note"):
            body += f'记录备注：{_text(a["note"])}'
    elif name.startswith("reminder_"):
        verb = {"reminder_create": "登记", "reminder_update": "更新", "reminder_close": "关闭"}.get(name, "处理")
        body = f'小欧已{verb}提醒「{target or subject or "对应提醒"}」。'
    elif name == "goal_track":
        verb = {"pause": "暂停", "resume": "恢复跟踪", "complete": "标记完成", "cancel": "取消"}.get(action, "登记")
        body = f'小欧已{verb}目标「{target or subject or "对应目标"}」。'
    else:
        return ""
    # Never wrap a success claim in an error prefix: failed effects are unknown.
    if pending:
        if name == "memory_search" and bool(set(a) & {"object", "place"}):
            detail, state = "", "物品检索未完成" if name == "memory_search" else "物品操作未完成"
        subject_text = task_name or target or _text(a.get("query")) or subject
        return f"小欧正在请求操作「{name}{':' + action if action else ''}」：{subject_text}，尚未收到结果。"
    status = _text(data.get("status")) or "completed"
    if status != "completed":
        detail = _text(c.get("error") or c.get("message") or (data.get("content") if isinstance(data.get("content"), str) else ""))
        state = "已接受，等待完成" if status == "accepted" else (
            "结果尚未确认" if status in {"timeout", "cancelled"} else "操作失败")
        if name == "memory_search" and bool(set(a) & {"object", "place"}):
            detail, state = "", "物品检索未完成" if name == "memory_search" else "物品操作未完成"
        subject_text = task_name or target or _text(a.get("query")) or subject
        return f"小欧请求操作「{name}{':' + action if action else ''}」：{state}。{subject_text} {detail}".strip()
    return body
