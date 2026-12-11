# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from main_agent.brain.context import subscribed_message

import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from main_agent.brain.context import (
    clock_text,
    frame_clock,
    identity_labels,
    memory_message,
    native_tool_messages,
    recognized_people_labels,
    task_supplements_message,
)
from main_agent.contracts import BrainInput, VisualFrameInput
from main_agent.perception.visual_images import frame_image, prepare_frame_images
from main_agent.prompts import compose_system, task_system, task_user
from main_agent.runtime import Plan, Task
from main_agent.runtime.content.work.task_frames import TaskFrameSnapshot, start_frame_refs
from main_agent.runtime.content.views.provider import RuntimeViewProvider
from main_agent.runtime.content.work.task_notes import render_task_notes
from main_agent.skills import SkillRegistry, render_skill_catalog
from main_agent.tools import ToolCall, ToolResult
from providers.llm import LLMMessage

from .history import compact, image_urls, limit_text, text_of, summarize_history, logger


@dataclass
class _TaskHistory:
    messages: list[LLMMessage] = field(default_factory=list)
    frame_refs: list[str] = field(default_factory=list)
    start_frame_refs: list[str] = field(default_factory=list)
    supplements: set[tuple[str, int, str]] = field(default_factory=set)
    people_labels: dict[str, str] = field(default_factory=dict)
    face_subjects: dict[str, str] | None = None
    session_id: str = "default"
    pinned: int = 0
    summary: str = ""
    compacted_turns: int = 0
    images: dict[int, str] = field(default_factory=dict)
    memory_status: str = ""
    summary_mode: str = "none"
    pending_media: list[tuple[ToolCall, ToolResult]] = field(default_factory=list)
    media_refs: dict[int, tuple[str, ...]] = field(default_factory=dict)
    media_report: list[dict[str, Any]] = field(default_factory=list)
    summary_task: asyncio.Task[None] | None = None
    summary_revision: int = 0
    hard_summary_batches: list[list[LLMMessage]] = field(default_factory=list)
    hard_summary_previous: str = ""
    summary_is_soft: bool = False
    pending_candidate: dict[str, str] | None = None


@dataclass(frozen=True)
class TaskBrainContext:
    task: Task
    messages: tuple[LLMMessage, ...]
    manifest: dict[str, Any]
    session_id: str = "default"
    source_timestamp_ms: int = 0


class TaskContextBuilder:
    """Own append-only task conversations, independent of rolling Runtime views."""

    def __init__(
        self,
        views: RuntimeViewProvider,
        *,
        capability_prompt: str = "",
        device_prompt: str = "",
        max_history_turns: int = 24,
        max_history_chars: int = 48_000,
        max_history_images: int = 24,
        summary_chars: int = 6_000,
        summary_llm: Any = None,
        summary_timeout_sec: float = 20.0,
        skill_registry: SkillRegistry | None = None,
        media_loader: Any | None = None,
    ) -> None:
        if max_history_turns < 1 or max_history_images < 4 or summary_chars < 256:
            raise ValueError("Invalid task history limits")
        if max_history_chars <= summary_chars + 10_000:
            raise ValueError("Task text budget must leave room for instructions and current state")
        self._max_history_turns = max_history_turns
        self._max_history_chars = max_history_chars
        self._max_history_images = max_history_images
        self._summary_chars = summary_chars
        self._summary_llm = summary_llm
        self._summary_timeout_sec = max(0.001, summary_timeout_sec)
        self._views = views
        self._histories: dict[str, _TaskHistory] = {}
        self._capability_prompt = str(capability_prompt or "").strip()
        self._device_prompt = str(device_prompt or "").strip()
        self._functional_prompt = task_system(
            device_prompt=self._device_prompt, capability_prompt=self._capability_prompt)
        self._skill_registry = skill_registry
        self._media_loader = media_loader

    async def build(
        self,
        task_id: str,
        *,
        reason: str = "",
        session_id: str = "default",
        source_timestamp_ms: int = 0,
    ) -> TaskBrainContext:
        existing = self._histories.get(task_id)
        if existing is not None:
            session_id = existing.session_id
        candidate = existing.pending_candidate if existing is not None else None
        identity_observations = ([candidate] if candidate else [])
        view = await self._views.read("task", {
            "task_id": task_id,
            "include_memory": existing is None or candidate is not None,
            "query": "",
            "session_id": str(session_id or "default"),
            "now_ms": int(source_timestamp_ms or 0),
            "identity_observations": identity_observations,
            "trigger": {
                "kind": "task",
                "reason": reason,
                "ts_ms": int(source_timestamp_ms or 0),
            },
        })
        await prepare_frame_images((
            *(_frame(item) for item in view.frames),
            *(view.start_snapshot.frames if view.start_snapshot is not None else ()),
        ), resolution="original")
        history = self._histories.get(task_id)
        first_turn = history is None
        if history is None:
            history = _TaskHistory(session_id=view.session_id)
            self._histories[task_id] = history
        elif history.session_id != view.session_id:
            raise ValueError("Task history cannot cross sessions")
        if history.pending_media:
            if self._media_loader is not None:
                media, report = await self._media_loader.load(
                    tuple(history.pending_media),
                    exclude_refs=(ref for refs in history.media_refs.values() for ref in refs),
                )
                history.media_report = report["media"]
                if media is not None:
                    history.messages.append(media)
                    history.media_refs[id(media)] = tuple(report["loaded_refs"])
            history.pending_media.clear()
        messages = history.messages
        face_subjects = getattr(view.memory, "face_identity_map", None)
        if view.memory is None and history.face_subjects is not None:
            face_subjects = history.face_subjects
        history.face_subjects = face_subjects
        people_labels = identity_labels(
            view.memory if view.memory is not None else SimpleNamespace(
                people={}, face_identity_map=face_subjects,
            ),
            (*view.frames, *(view.start_snapshot.frames if view.start_snapshot else ())),
        )
        history.people_labels.update(people_labels)
        while len(history.people_labels) > 256:
            history.people_labels.pop(next(iter(history.people_labels)))
        system_prompt = compose_system(self._functional_prompt, self._views.agent_prompt(
            "task", session_id=view.session_id, task_id=task_id))
        if not first_turn and messages[0].content != system_prompt:
            messages[0] = LLMMessage(role="system", content=system_prompt)
        if first_turn:
            messages.append(LLMMessage(role="system", content=system_prompt))
            messages.append(limit_text(memory_message(view.memory, view.summaries, people_labels=people_labels, include_objects=False), 6000))
            messages.append(LLMMessage(role="user", content=f"初始任务：{view.task.content}"))
            history.memory_status = str(getattr(view.memory, "status", "") or "")
            # Pin submission-time evidence once, independently of the live cache.
            start_content = _start_frame_content(
                view.start_snapshot, people_labels, face_subjects=face_subjects,
            )
            if start_content:
                messages.append(LLMMessage(role="user", content=start_content))
                history.start_frame_refs = start_frame_refs(view.start_snapshot)
        elif candidate is not None:
            face_key = f"face:{candidate['identity_store_id']}:{candidate['person_id']}"
            subject_id = str((face_subjects or {}).get(face_key) or "")
            person = (getattr(view.memory, "people", {}) or {}).get(subject_id) if subject_id else None
            if subject_id and person is not None:
                focused = SimpleNamespace(
                    people={subject_id: person}, face_identity_map={face_key: subject_id},
                    facts=(), text="", status="",
                )
                fact_text = text_of(memory_message(
                    focused, include_history=False, people_labels={subject_id: subject_id},
                ))
                messages.append(limit_text(LLMMessage(role="user", content=[{
                    "type": "text",
                    "text": f"## 当前寻人候选\n{face_key} → {subject_id}\n{fact_text}",
                }]), 6000))
            else:
                messages.append(LLMMessage(role="user", content=[{
                    "type": "text",
                    "text": f"## 当前寻人候选\n{face_key} 的人物记忆暂不可用；不能凭称呼猜测身份。",
                }]))
            history.pending_candidate = None
        supplements = []
        for item in view.supplements:
            key = (item.session_id, item.timestamp_ms, item.text)
            if key not in history.supplements:
                history.supplements.add(key)
                supplements.append(item)
        # Inbox itself is bounded; keep only its current dedup keys.
        history.supplements.intersection_update(
            (item.session_id, item.timestamp_ms, item.text) for item in view.supplements
        )
        if supplements:
            messages.append(task_supplements_message(supplements))
        # Tool observations were frozen at completion, never rebuilt from the
        # rolling window. Only external/start turns take a current snapshot here.
        if first_turn or supplements or reason == "task_started":
            latest = next((item for item in reversed(view.frames) if _image_url(item)), None)
            self.append_observation(task_id, latest, label="当前最新画面")
        if first_turn:
            history.pinned = len(messages)
        panel = limit_text(LLMMessage(role="user", content=[{
            "type": "text",
            "text": _task_text(
                view.task,
                view.plan,
                reason,
                body_state=(
                    str(getattr(view.state, "body_state", "") or "")
                    if view.state is not None
                    else ""
                ),
                execution_text=str(getattr(view, "execution_text", "") or ""),
            ),
        }]), 8000)
        notes_text = render_task_notes(getattr(view, "notes", ()))
        if notes_text:
            panel = LLMMessage(role="user", content=[*panel.content, {
                "type": "text", "text": task_user("task_notes", notes=notes_text),
            }])
        retained, fallback_summary, removed = compact(
            history.messages, history.pinned, history.summary,
            max_turns=self._max_history_turns,
            max_chars=self._max_history_chars - self._summary_chars - 8200 - len(notes_text),
            max_images=self._max_history_images,
            summary_chars=self._summary_chars,
        )
        if removed:
            retained_ids = {id(message) for message in retained}
            removed_messages = [m for m in history.messages if id(m) not in retained_ids]
            previous_summary = history.summary
            if history.summary_is_soft:
                self._cancel_summary(history)
            # A hard budget must hold even while the background request runs.
            history.summary = fallback_summary
            history.summary_mode = "extractive_fallback"
            self._queue_hard_summary(
                task_id, history, task=view.task.content, state=text_of(panel),
                previous=previous_summary, messages=removed_messages,
            )
        history.messages = retained
        history.compacted_turns += removed
        self._refresh_refs(history)
        # Start early at 20 images. Keep this batch in the main context until
        # its summary succeeds, leaving four images of headroom below the cap.
        threshold = min(20, self._max_history_images)
        if (self._summary_llm is not None and history.summary_task is None
                and len(image_urls(history.messages)) >= threshold
                and len(image_urls(history.messages[:history.pinned])) < threshold):
            soft_retained, _, soft_removed = compact(
                history.messages, history.pinned, history.summary,
                max_turns=len(history.messages) + 1,
                max_chars=max(1_000_000, sum(len(text_of(m)) for m in history.messages) + 1),
                max_images=threshold - 1, summary_chars=self._summary_chars,
            )
            if soft_removed:
                soft_ids = {id(message) for message in soft_retained}
                batch = [m for m in history.messages if id(m) not in soft_ids]
                self._start_summary(
                    task_id, history, task=view.task.content, state=text_of(panel),
                    previous=history.summary, messages=batch,
                    replace_ids={id(message) for message in batch},
                    removed_turns=soft_removed,
                )
        messages = list(history.messages[:history.pinned])
        if self._skill_registry is not None:
            catalog = render_skill_catalog(self._skill_registry, "task")
            if catalog:
                insert_at = 1 if messages and messages[0].role == "system" else 0
                messages.insert(insert_at, LLMMessage(role="user", content=[{
                    "type": "text",
                    "text": catalog,
                }]))
        if history.summary:
            messages.append(LLMMessage(role="user", content=[{
                "type": "text",
                "text": ("## 较早执行记录摘要（非当前指令；"
                         + ("LLM 合并摘要" if history.summary_mode == "llm" else "摘要不可用，原始文本节选回退")
                         + "）\n" + history.summary),
            }]))
        messages.extend(history.messages[history.pinned:])
        messages.extend(subscribed_message(view))
        messages.append(panel)
        latest_supplement = view.supplements[-1] if view.supplements else None
        return TaskBrainContext(
            task=view.task,
            messages=tuple(messages),
            manifest={
                "frame_refs": list(history.frame_refs),
                "start_frame_refs": list(history.start_frame_refs),
                "task_refs": [view.task.id],
                "memory_status": history.memory_status,
                "memory_read_id": str(getattr(view.memory, "diagnostic_read_id", "") or ""),
                "compacted_turns": history.compacted_turns,
                "summary_mode": history.summary_mode,
                "summary_pending": history.summary_task is not None,
                "history_text_chars": sum(len(text_of(message)) for message in messages),
                "history_images": len(image_urls(messages)),
                "historical_media_refs": [ref for refs in history.media_refs.values() for ref in refs],
                "historical_media": list(history.media_report),
            },
            session_id=(
                latest_supplement.session_id
                if latest_supplement is not None
                and latest_supplement.session_id == view.session_id
                else view.session_id
            ),
            source_timestamp_ms=(
                latest_supplement.timestamp_ms
                if latest_supplement is not None
                and latest_supplement.session_id == view.session_id
                else int(source_timestamp_ms or view.task.source_timestamp_ms or 0)
            ),
        )

    def append_tool_result(self, task_id: str, call: ToolCall, result: ToolResult) -> None:
        """Freeze a completed/cancelled call before accepting any later images."""
        pair = native_tool_messages(((call, result),))
        # Keep call arguments intact; oversized exchanges are compacted whole.
        history = self._histories[task_id]
        # Memory payloads are structurally compacted by native_tool_messages;
        # never cut away their evidence state with the generic text slicer.
        tool_message = pair[1] if call.name in {"memory_search"} else limit_text(pair[1], 6000)
        history.messages.extend((pair[0], tool_message))
        if call.name in {"memory_search"}:
            history.pending_media.append((call, result))
        details = result.content if isinstance(result.content, dict) else {}
        identity = details.get("matched_identity")
        if (call.name == "robot_rotate_until_target"
                and result.status == "completed"
                and details.get("outcome") == "candidate_for_review"
                and isinstance(identity, dict)
                and identity.get("person_id") and identity.get("identity_store_id")):
            self._histories[task_id].pending_candidate = {
                "person_id": str(identity["person_id"]),
                "identity_store_id": str(identity["identity_store_id"]),
            }

    def append_protocol_feedback(
        self, task_id: str, *, max_tokens: int, output_limited: bool = True,
    ) -> None:
        """Feed one tool-less completion back as runtime evidence.

        An orphan ``role=tool`` message would violate the chat protocol because
        the model emitted no matching tool call.  Keep the same tool-result
        semantics in an explicitly labelled runtime user message instead.
        """
        status = "max_tokens_without_tool" if output_limited else "missing_tool_call"
        detail = (
            f"上一轮输出达到 max_tokens={max_tokens} 且没有产生工具调用。"
            if output_limited else "上一轮没有产生工具调用。"
        )
        self._histories[task_id].messages.append(LLMMessage(
            role="user",
            content=[{
                "type": "text",
                "text": (
                    "## Runtime tool_result：TaskBrain 输出校验\n"
                    f"status={status}；{detail}"
                    "本轮不要思考，不生成推理文本；立即调用且只调用一个最合适的工具。\n"
                    "/no_think"
                ),
            }],
        ))

    def append_observation(
        self, task_id: str, observation: BrainInput | None, *, label: str,
    ) -> None:
        history = self._histories[task_id]
        image = _image_url(observation) if observation is not None else ""
        content: list[dict[str, Any]] = [{"type": "text", "text": f"## {label}"}]
        if observation is not None and observation.metadata.get("visual_event_text"):
            content.append({"type": "text", "text": f"视觉事件：{observation.metadata['visual_event_text']}"})
        if image and observation is not None:
            if observation.session_id != history.session_id:
                raise ValueError("Task observation cannot cross sessions")
            frame = _frame(observation)
            stamp = int(frame.source_ts or observation.timestamp_ms) if frame else observation.timestamp_ms
            content.append({"type": "text", "text": f"采集时间：{frame_clock(stamp, with_date=True)}"})
            people = recognized_people_labels(
                frame, history.people_labels, face_subjects=history.face_subjects,
                include_candidates=True,
            )
            if people:
                content.append({"type": "text", "text": f"识别人物：{'、'.join(people)}"})
            content.append({"type": "image_url", "image_url": {"url": image}})
            history.frame_refs.append(observation.image.id)
        else:
            content.append({"type": "text", "text": "未取得新画面；不能据此确认动作后的视觉效果。"})
        message = LLMMessage(role="user", content=content)
        history.messages.append(message)
        if image and observation is not None:
            history.images[id(message)] = observation.image.id

    def drop(self, task_id: str) -> None:
        history = self._histories.pop(task_id, None)
        if history is not None:
            self._cancel_summary(history)

    async def close(self) -> None:
        jobs = [history.summary_task for history in self._histories.values()
                if history.summary_task is not None]
        for history in self._histories.values():
            self._cancel_summary(history)
        if jobs:
            await asyncio.gather(*jobs, return_exceptions=True)

    @staticmethod
    def _refresh_refs(history: _TaskHistory) -> None:
        retained_ids = {id(message) for message in history.messages}
        history.images = {key: ref for key, ref in history.images.items() if key in retained_ids}
        history.media_refs = {key: refs for key, refs in history.media_refs.items() if key in retained_ids}
        history.frame_refs = [history.images[id(message)] for message in history.messages
                              if id(message) in history.images]

    @staticmethod
    def _cancel_summary(history: _TaskHistory) -> None:
        history.summary_revision += 1
        if history.summary_task is not None:
            history.summary_task.cancel()
            history.summary_task = None
        history.summary_is_soft = False
        history.hard_summary_batches.clear()
        history.hard_summary_previous = ""

    def _queue_hard_summary(
        self, task_id: str, history: _TaskHistory, *, task: str, state: str,
        previous: str, messages: list[LLMMessage],
    ) -> None:
        if self._summary_llm is None or not messages:
            return
        if history.summary_task is None:
            history.hard_summary_previous = previous
        history.hard_summary_batches.append(messages)
        if history.summary_task is not None:
            return
        revision = history.summary_revision

        async def run() -> None:
            merged = history.hard_summary_previous
            try:
                while history.hard_summary_batches:
                    batch = history.hard_summary_batches.pop(0)
                    merged = await summarize_history(
                        self._summary_llm, task=task, state=state,
                        previous=merged, messages=batch,
                        max_chars=self._summary_chars,
                        timeout_sec=self._summary_timeout_sec,
                    )
                    if (self._histories.get(task_id) is not history
                            or history.summary_revision != revision):
                        return
                history.summary = merged
                history.summary_mode = "llm"
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("Task history summary failed; retaining excerpts (%s)",
                               type(exc).__name__)
            finally:
                if history.summary_task is asyncio.current_task():
                    history.hard_summary_batches.clear()
                    history.hard_summary_previous = ""
                    history.summary_task = None

        history.summary_is_soft = False
        history.summary_task = asyncio.create_task(run(), name=f"task-summary:{task_id}")

    def _start_summary(
        self, task_id: str, history: _TaskHistory, *, task: str, state: str,
        previous: str, messages: list[LLMMessage],
        replace_ids: set[int] | None = None, removed_turns: int = 0,
    ) -> None:
        if self._summary_llm is None or not messages:
            return
        revision = history.summary_revision

        async def run() -> None:
            try:
                summary = await summarize_history(
                    self._summary_llm, task=task, state=state, previous=previous,
                    messages=messages, max_chars=self._summary_chars,
                    timeout_sec=self._summary_timeout_sec,
                )
                if (self._histories.get(task_id) is not history
                        or history.summary_revision != revision):
                    return
                if replace_ids is not None:
                    current_ids = {id(message) for message in history.messages}
                    if not replace_ids <= current_ids:
                        return
                    history.messages = [message for message in history.messages
                                        if id(message) not in replace_ids]
                    history.compacted_turns += removed_turns
                    self._refresh_refs(history)
                history.summary = summary
                history.summary_mode = "llm"
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("Task history summary failed; retaining history/excerpts (%s)",
                               type(exc).__name__)
            finally:
                if history.summary_task is asyncio.current_task():
                    history.summary_task = None
                    history.summary_is_soft = False

        history.summary_task = asyncio.create_task(run(), name=f"task-summary:{task_id}")
        history.summary_is_soft = True


def _task_text(
    task: Task,
    plan: Plan | None,
    reason: str,
    *,
    body_state: str = "",
    execution_text: str = "",
) -> str:
    plan_notes = "\n".join(
        f"  - 第 {step.index} 步 [{step.status}] {step.text}：{step.note}"
        for step in (plan.steps if plan is not None else ())
        if step.note
    )
    return task_user(
        "current_task",
        content=task.content,
        state=task.state,
        message=str(task.message or ""),
        plan_summary=plan.summary() if plan is not None else "",
        plan_revision=plan.revision if plan is not None else 0,
        plan_notes=plan_notes,
        reason=str(reason or ""),
        clock=clock_text(),
        body_state=body_state,
        execution_text=execution_text,
    )


def _start_frame_content(
    snapshot: TaskFrameSnapshot | None,
    people_labels: dict[str, str] | None = None,
    *, face_subjects: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Render the submission-time frames as one labeled, time-stamped block."""

    if snapshot is None:
        return []
    items: list[dict[str, Any]] = []
    for frame in snapshot.frames:
        image = frame_image(frame, variant="annotated", resolution="original").url
        if not image:
            continue
        stamp = int(frame.source_ts or 0) or snapshot.captured_at_ms
        items.append({
            "type": "text",
            "text": task_user("task_start_frame_item", clock=frame_clock(stamp)),
        })
        people = recognized_people_labels(
            frame, people_labels or {}, face_subjects=face_subjects,
            include_candidates=True,
        )
        if people:
            items.append({
                "type": "text",
                "text": f"识别人物：{'、'.join(people)}",
            })
        items.append({"type": "image_url", "image_url": {"url": image}})
    if not items:
        return []
    heading = task_user(
        "task_start_frames",
        clock=frame_clock(snapshot.captured_at_ms, with_date=True),
    )
    return [{"type": "text", "text": heading}, *items]


def _image_url(observation: BrainInput) -> str:
    if observation.image is None or not isinstance(observation.image.value, dict):
        return ""
    try:
        frame = VisualFrameInput.model_validate(observation.image.value)
    except Exception:
        return ""
    return frame_image(frame, variant="annotated", resolution="original").url


def _frame(observation: BrainInput) -> VisualFrameInput | None:
    if observation.image is None or not isinstance(observation.image.value, dict):
        return None
    try:
        return VisualFrameInput.model_validate(observation.image.value)
    except Exception:
        return None
