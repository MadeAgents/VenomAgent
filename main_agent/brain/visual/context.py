# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Derive visual attention from existing owner content, without a focus store."""
from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from types import SimpleNamespace

from main_agent.brain.context import subscribed_message
from main_agent.prompts import get_agent_prompt

MAX_CONTEXT_CHARS = 2400


@dataclass(frozen=True)
class VisualContext:
    text: str
    key: str
    task_id: str = ""
    focused: bool = False
    agent_prompt: str = ""


class VisualContextBuilder:
    def __init__(self, read, selected_content, agent_prompt=None):
        self._read, self._selected = read, selected_content
        self._agent_prompt = agent_prompt or get_agent_prompt().for_scope

    def options(self, name, session_id):
        return self._selected("visual", name, session_id=session_id)

    async def _content(self, name, session_id, empty=None, **query):
        options = self.options(name, session_id)
        if options is None:
            return empty
        return await self._read(name, {**options, **query, "session_id": session_id})

    async def build(self, sample) -> VisualContext:
        session = sample.session_id
        names = ("inputs", "tasks", "plans", "missions", "reminders", "state", "presence")
        values = await asyncio.gather(*(self._content(name, session) for name in names))
        inputs, tasks, plans, missions, reminders, state, presence = values
        user = next((item for item in reversed(inputs or ())
                     if item.session_id == session and item.trigger in {"text", "manual", "speech_final"}
                     and item.text is not None and not item.metadata.get("system_origin")), None)
        tasks = tuple(item for item in tasks or () if item.session_id == session)
        active = [item for item in tasks if item.purpose != "reply_turn" and (
            item.state in {"running", "queued"} or item.state == "paused" and item.pause_reason == "blocked")]
        task = next((item for status in ("running", "paused", "queued")
                     for item in active if item.state == status), None)
        plan = next((item for item in plans or () if task and item.task_id == task.id), None)
        step = (plan.active_step or next((item for item in plan.steps if not item.terminal), None)) if plan else None
        supplements, tools, execution = (), (), None
        if task:
            execution = await self._read("task", {"session_id": session, "task_id": task.id, "include_memory": False})
            supplements = execution.supplements
            tools = execution.tool_results
        commitments = tuple(item for item in getattr(missions, "missions", ())
                            if item.status in {"active", "blocked"})
        watches = tuple(item for item in getattr(reminders, "reminders", ())
                        if item.status == "active" and getattr(item, "session_id", session) == session
                        and not item.timed)
        rules = self._selected("visual", session_id=session)
        agent_prompt = self._agent_prompt("visual", session_id=session)
        custom_names = tuple(name for name in rules if name not in {"perception", "state", "work", "agent"})
        custom_values = await asyncio.gather(*(self._read(name, {**rules[name], "session_id": session,
            "task_id": task.id if task else "", "scope": "visual"}) for name in custom_names))
        notes = subscribed_message(SimpleNamespace(subscribed_content=dict(zip(custom_names, custom_values))))
        custom_text = "\n".join(note.content for note in notes)
        # Progress sentences, poses and tool completion times are context, not a
        # new goal. They must not starve inference by invalidating every result.
        key = (user.input_id if user else "", str(user.text.value) if user else "",
               (task.id, task.content, task.state) if task else (),
               (step.index, step.text, step.status) if step else (),
               tuple((item.timestamp_ms, item.source_timestamp_ms, item.event_name, item.text, item.interrupt)
                     for item in supplements),
               tuple((item.id, item.text, item.status) for item in commitments),
               tuple((item.id, item.text) for item in watches),
               custom_text, tuple(rules.get("agent", {}).get("include", ())),
               tuple(name for name in ("inputs", "tasks", "plans", "missions", "reminders")
                     if self.options(name, session) is not None))
        focus_key = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:20]
        lines = []
        if task:
            lines.append(f"当前任务[{task.id}]（{task.state}）：{task.content[:800]}")
        if step:
            lines.append(f"当前步骤[{step.index}]：{step.text}；步骤记录：{step.note[:200]}")
        if plan and getattr(plan, "text", ""):
            lines.append("Task Agent 已发布的计划：" + plan.text[:600])
        ended = [item for item in tasks if item.state in {"paused", "completed", "cancelled", "failed"} and item not in active]
        if ended:
            lines.append("以下任务不推进：" + "；".join(f"{item.state}：{item.content[:120]}" for item in ended[-3:]))
        if supplements:
            lines.append("任务补充：" + "；".join(item.text[:200] for item in supplements[-8:]))
        if user:
            lines.append(f"最近用户输入：{str(user.text.value or '')[:600]}")
        if task and execution:
            lines.append(f"执行进展：{execution.execution_phase}：{execution.execution_text[:240]}；{task.message[:200]}")
        if tools:
            lines.append("近期工具证据：" + "；".join(
                f"{call.name}（{result.status}）：{str(result.content)[:200]}" for call, result in tools[-2:]))
        if commitments:
            lines.append("待跟进委托：" + "；".join(f"{item.text}（{item.status}）{item.note[:120]}" for item in commitments))
        if watches:
            lines.append("关注事项：" + "；".join(item.text for item in watches))
            ids = {item.id for item in watches}
            records = [item for item in getattr(reminders, "handling", ()) if item.reminder_id in ids]
            if records:
                lines.append("关注处理记录（同一次情况不重复兑现）：" + "；".join(
                    f"{item.reminder_id}/{item.source_ref}：{item.outcome}，{item.note}" for item in records[-8:]))
        if custom_text:
            lines.append(custom_text)
        if state and state.body_state:
            lines.append("身体状态：" + state.body_state[:200])
        if presence and presence.get("available"):
            lines.append("当前人物可见性：" + json.dumps(presence.get("faces", ()), ensure_ascii=False, default=str)[:300])
        return VisualContext("\n".join(lines)[:MAX_CONTEXT_CHARS], focus_key,
                             task.id if task else "", bool(task or commitments or watches), agent_prompt)
