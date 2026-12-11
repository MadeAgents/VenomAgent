# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Tool-free agenda owner using Runtime content selection and event subscriptions."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from main_agent.brain.context import clock_text, frame_clock, memory_message
from main_agent.perception.visual_images import frame_image_async
from main_agent.perception.person_events import person_event_fact
from main_agent.prompts import compose_system, get_agent_prompt, get_prompt_manager
from main_agent.runtime.content.memory.projection import project_timeline
from main_agent.runtime.content.work.contracts import TERMINAL_TASK_STATES
from main_agent.runtime.content.work.mission import render_mission_context
from main_agent.runtime.scheduling.catalog import VISUAL_EVENTS
from main_agent.tools import InvocationContext
from providers.llm import LLMMessage
from utils.serialization import to_jsonable

logger = logging.getLogger(__name__)


class TodoBrain:
    def __init__(self, llm: Any, read, subscribe, selected_content, *,
                 session_id: str = "default",
                 visual_max_age_ms: int = 3000, interaction_prompt_addendum: str = "", changed=None,
                 agent_prompt=None, agenda=None) -> None:
        self._llm, self._read, self._selected = llm, read, selected_content
        self._session_id = str(session_id or "default")
        self._addendum = interaction_prompt_addendum.strip()
        self._agent_prompt = agent_prompt or get_agent_prompt().for_scope
        self._functional_prompt = get_prompt_manager().render_text("todo_brain", ("system",), file="todo_brain.yaml")
        if self._addendum:
            self._functional_prompt += "\n\n" + self._addendum
        from main_agent.runtime.content.work.todo import TodoContent
        self._agenda = agenda if agenda is not None else TodoContent()
        self._pending: set[str] = set()
        self._changed = asyncio.Event()
        self._closed = False
        self._worker: asyncio.Task | None = None
        self._visual_available = None
        self._visual_state_known = False
        self._content_changed = changed or (lambda: None)
        context = InvocationContext(scope="todo", session_id=self._session_id)
        for name, options in (("perception", {"include": ["inputs", "frames", "presence"],
                "frames": {"count": 1, "max_age_ms": visual_max_age_ms}}),
                ("work", {"include": ["tasks", "missions", "reminders"]}), ("state", {}), ("memory", {})):
            subscribe("content", name, context=context, options=options)
        for name in ("user.input", "task.state_changed", "device.state_changed", "todo.inspect", *VISUAL_EVENTS):
            subscribe("event", name, context=context, wake=self._event)

    def markdown(self, query: dict | None = None) -> str:
        session = str((query or {}).get("session_id") or "default")
        return self._agenda.read(session) if session == self._session_id else ""

    def notify(self, reason: str) -> None:
        if not self._closed:
            self._pending.add(reason)
            self._changed.set()

    def _event(self, context, name, event) -> None:
        if event.session_id not in {self._session_id, "runtime"}:
            return
        if name == "user.input":
            metadata = event.data.get("metadata") or {}
            if (event.kind not in {"text", "manual", "speech_final"}
                    or metadata.get("system_origin") or metadata.get("decision_eligible") is False):
                return
        elif name == "task.state_changed":
            if (event.data.get("state") == event.data.get("previous_state")
                    and event.data.get("pause_reason") == event.data.get("previous_pause_reason")):
                return  # Progress and tool results are not task state changes.
        elif name == "device.state_changed":
            if "visual_available" not in event.data:
                return
            available = event.data["visual_available"]
            if not self._visual_state_known:
                self._visual_available, self._visual_state_known = available, True
                return
            if available == self._visual_available:
                return
            self._visual_available = available
        self.notify(name)

    async def run(self) -> None:
        self._worker = asyncio.current_task()
        self.notify("startup")
        try:
            while not self._closed:
                await self._changed.wait()
                if self._closed:
                    break
                await asyncio.sleep(0.2)
                reasons, self._pending = self._pending, set()
                self._changed.clear()
                try:
                    await asyncio.wait_for(self._refresh(reasons), timeout=30.0)
                except Exception:
                    logger.warning("Todo refresh failed for %s", self._session_id, exc_info=True)
        finally:
            self._worker = None

    async def close(self) -> None:
        self._closed = True
        self._changed.set()
        worker = self._worker
        if worker is not None and worker is not asyncio.current_task():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    async def _content(self, name: str, empty=None):
        options = self._selected("todo", name, session_id=self._session_id)
        if options is None:
            return empty
        return await self._read("long_term" if name == "memory" else name, {**options, "session_id": self._session_id})

    async def _refresh(self, reasons: set[str]) -> None:
        # Read Memory first, then acquire volatile owner snapshots after that await.
        memory = await self._content("memory")
        names = ("tasks", "missions", "state", "presence", "deliveries", "timeline", "summaries", "frames")
        tasks, missions, state, presence, deliveries, events, summaries, frames = await asyncio.gather(
            *(self._content(name) for name in names))
        tasks = tuple(tasks or ())
        self._visual_available = getattr(state, "visual_available", None)
        self._visual_state_known = True
        events, summaries, frames = events or (), summaries or (), frames or ()
        active = [task for task in tasks if task.state not in TERMINAL_TASK_STATES]
        terminal = [task for task in tasks if task.state in TERMINAL_TASK_STATES][-10:]
        task_rows = [{"id": task.id, "state": task.state, "pause_reason": task.pause_reason,
                      "content": task.content, "message": task.message} for task in (*active, *terminal)]
        dialogue = []
        for event in project_timeline(events, audience="dialogue")[-20:]:
            data = event.data
            if data.get("metadata", {}).get("system_origin"):
                continue
            agent = event.kind == "tool_completed"
            text = (data.get("arguments") or {}).get("text") if agent else data.get("text")
            if text:
                dialogue.append(f"{frame_clock(event.timestamp_ms, with_date=True)} "
                                f"{'助手' if agent else '用户'}：{str(text)[:800]}")
        visual_events = []
        for event in events:
            metadata = event.data.get("metadata") or {}
            facts = [person_event_fact(item) for item in metadata.get("person_events", ())]
            text = str(metadata.get("visual_event_text") or "")
            if facts or text:
                visual_events.append(f"{frame_clock(event.timestamp_ms, with_date=True)}：" + "；".join([*facts, text]).rstrip("；"))

        def render(value):
            return json.dumps(to_jsonable(value), ensure_ascii=False, separators=(",", ":"))

        user_prompt = get_prompt_manager().render_text("todo_brain", ("user",), file="todo_brain.yaml",
            clock=clock_text(), reasons="、".join(sorted(reasons)),
            previous=self.markdown({"session_id": self._session_id}) or "（空）",
            memory=memory_message(memory, summaries).content[0]["text"][:12000] if memory is not None else "（无）",
            dialogue="\n".join(dialogue) or "（无）", tasks=render(task_rows)[:8000],
            missions=render_mission_context(missions, tasks=tasks)[:4000] if missions is not None else "（无）",
            state=render({"state": state, "person_presence": presence, "deliveries": deliveries})[:4000],
            visual_events="\n".join(visual_events[-10:])[:3000] or "（无）")
        content = [{"type": "text", "text": user_prompt}]
        reminders = await self._content("reminders")
        if reminders is not None and reminders.reminders:
            content.append({"type": "text", "text": "条件关注看板（只提供建议，不重复已安排事项）："
                + render(reminders)})
        if frames and getattr(state, "visual_available", None) is not False:
            latest = frames[-1]
            if latest.image is not None:
                image = await frame_image_async(latest.image.value, variant="annotated")
                if image.url:
                    content.extend((
                        {"type": "text", "text": f"当前画面（{frame_clock(latest.timestamp_ms, with_date=True)}）："},
                        {"type": "image_url", "image_url": {"url": image.url}},
                    ))
        system_prompt = compose_system(self._functional_prompt,
            self._agent_prompt("todo", session_id=self._session_id))
        response = await self._llm.chat(messages=[LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=content)], temperature=0.2, max_tokens=4096, thinking=False)
        if response.tool_calls:
            raise ValueError("Todo only accepts Markdown")
        markdown = _clean_agenda(response.text, self.markdown({"session_id": self._session_id}))
        if not self._closed and markdown != self.markdown({"session_id": self._session_id}):
            self._agenda.put(self._session_id, markdown)
            self._content_changed()


def _clean_agenda(text: str, previous: str) -> str:
    retired = {line[6:].strip() for line in previous.splitlines() if line.startswith("- [x] ")}
    pending, completed = {}, {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if (len(line) < 7 or line[:3] != "- [" or line[4:6] != "] "
                or line[3] not in " xX×" or not line[6:].strip()):
            raise ValueError("Invalid Markdown agenda")
        (pending if line[3] == " " else completed)[line[6:].strip()] = None
    return "\n".join([*(f"- [ ] {item}" for item in pending if item not in completed),
                      *[f"- [x] {item}" for item in completed if item not in retired][-3:]])
