# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from main_agent.brain.context import subscribed_message


import json
import time
from dataclasses import dataclass, replace
from hashlib import sha1
from typing import Any, Callable
from pathlib import Path
from types import SimpleNamespace

from config import ContextCacheConfig
from .epoch import EpochHistory, fingerprint, text_chars
from main_agent.runtime.content.memory.coverage import source_coverage

from main_agent.brain.context import (
    clock_text,
    current_input_message,
    frame_clock,
    identity_labels,
    memory_message,
    native_tool_messages,
    recognized_people_labels,
    speaker_label,
    _history_summaries,
    _dialogue_text,
    _person_observations,
)
from main_agent.memory.retrieval.search_text import render_search_result
from main_agent.contracts import BrainInput, VisualFrameInput
from main_agent.perception.visual_images import frame_image, prepare_frame_images
from main_agent.perception.person_events import person_event_fact
from main_agent.brain.floorplan import floorplan_reference, render_floorplan
from utils.time_range import event_time_label
from main_agent.prompts import compose_system, interaction_system, interaction_user
from main_agent.runtime import RuntimeEvent
from main_agent.runtime.content.work.contracts import TERMINAL_TASK_STATES
from main_agent.runtime.content.views.provider import RuntimeViewProvider
from main_agent.runtime.content.memory.projection import USER_EVENT_KINDS, bounded_interaction_history
from main_agent.runtime.scheduling.review import (
    cause_priority,
    review_causes,
    review_data,
    review_reason_labels,
)
from main_agent.runtime.content.perception.observations import event_visual_batch, visual_received_at_ms
from main_agent.runtime.content.work.mission import MissionState, render_mission_context
from main_agent.runtime.content.work.task_notes import render_task_notes
from main_agent.tools import InvocationContext, ToolCall, ToolResult
from providers.llm import LLMMessage
from utils.serialization import to_jsonable
from utils.telemetry import record_span


@dataclass(frozen=True)
class InteractionContext:
    messages: tuple[LLMMessage, ...]
    source: BrainInput | None
    reason: str
    manifest: dict[str, Any]
    current_frames: tuple[BrainInput, ...] = ()
    final_answer_only: bool = False

    def with_tool_results(
        self,
        history: tuple[tuple[ToolCall, ToolResult], ...],
    ) -> "InteractionContext":
        """Append one provider-native assistant/tool exchange for continuation."""

        return InteractionContext(
            messages=(*self.messages, *native_tool_messages(history)),
            source=self.source,
            reason=self.reason,
            manifest=self.manifest,
            current_frames=self.current_frames,
            final_answer_only=self.final_answer_only,
        )


def _subscription_messages(view, source=None):
    content = dict(getattr(view, "subscribed_content", {}) or {})
    if not getattr(view, "tasks", ()) and getattr(view, "task_notes", None):
        content["task_notes"] = view.task_notes
    work = dict(content.pop("work", {}) or {})
    todo = work.pop("todo", "")
    if work:
        content["work"] = work
    messages = []
    if isinstance(todo, str) and todo.strip():
        messages.append(_line_message(
            "## 待办任务\n"
            "这是 TodoBrain 根据当前职责、历史和现场整理的后续工作建议，列入清单不代表已调用 task_create。"
            "你负责实际推进：选择条件已满足且现有 Task 尚未覆盖的下一项外部动作，本轮下发；已有任务继续跟进，"
            "不一次性把清单全部排队。等待确认的事项不阻塞其他独立工作，用户不回复时适时转去做其他事情。"
            "[x] 表示已完成或已取消，不再下发。用户主动暂停的工作须等明确要求继续，受阻暂停须先确认阻塞解除。\n"
            + todo.strip()))
    messages.extend(subscribed_message(SimpleNamespace(subscribed_content=content), source))
    return messages


class InteractionContextBuilder:
    """Build a compact interaction prompt from Runtime-owned views."""

    def __init__(
        self,
        views: RuntimeViewProvider,
        *,
        default_session_id: str = "default",
        visual_frames_per_turn: int = 3,
        visual_frame_max_age_ms: int = 3_000,
        media_loader: Any | None = None,
        system_prompt_addendum: str = "",
        context_cache: ContextCacheConfig | None = None,
        retained_history_frames: int = 40,
        summary_llm: Any | None = None,
        cache_namespace: str | Callable[[], str] = "interaction",
        summary_archive_path: Path | None = None,
    ) -> None:
        self._views = views
        self._default_session_id = str(default_session_id or "default")
        self._visual_frames_per_turn = max(1, int(visual_frames_per_turn))
        self._visual_frame_max_age_ms = max(1, int(visual_frame_max_age_ms))
        self._system_prompt_addendum = str(system_prompt_addendum or "").strip()
        self._functional_prompt = _system_prompt()
        if self._system_prompt_addendum:
            self._functional_prompt += "\n\n" + self._system_prompt_addendum
        self._media_loader = media_loader
        self._cache_config = context_cache or ContextCacheConfig()
        self._history_images = retained_history_frames
        self._cache_namespace = cache_namespace
        self._epochs = (EpochHistory(self._cache_config, hard_images=retained_history_frames)
                        if self._cache_config.policy == "epoch" else None)
        configure = getattr(views, "configure_history", None)
        if callable(configure):
            configure(policy=self._cache_config.policy, hard_images=retained_history_frames,
                      keep_images=self._cache_config.keep_images)

    async def close(self) -> None:
        if self._epochs is not None:
            await self._epochs.close()

    async def with_tool_results(
        self, context: InteractionContext,
        history: tuple[tuple[ToolCall, ToolResult], ...],
    ) -> InteractionContext:
        updated = context.with_tool_results(history)
        manifest = dict(updated.manifest)
        messages = list(updated.messages)
        if self._media_loader is not None:
            media_options = {}
            if self._epochs is not None:
                attached = sum(1 for m in messages if isinstance(m.content, (list, tuple)) for p in m.content
                               if isinstance(p, dict) and p.get("type") == "image_url")
                reserved = self._history_images + self._cache_config.request_image_reserve
                media_options["image_budget"] = max(0, reserved - attached)
            media, report = await self._media_loader.load(
                history, exclude_refs=manifest.get("historical_media_refs", ()),
                **media_options,
            )
            if media is not None:
                messages.append(media)
            manifest["historical_media_refs"] = [
                *manifest.get("historical_media_refs", ()), *report["loaded_refs"],
            ]
            manifest["historical_media"] = report["media"]
        subscriptions = getattr(self._views, "subscriptions", None)
        if subscriptions is not None:
            selected = await subscriptions.collect_configured(InvocationContext(
                scope="interaction", session_id=context.source.session_id if context.source else self._default_session_id))
            messages.extend(_subscription_messages(SimpleNamespace(subscribed_content=selected)))
        if self._epochs is not None:
            manifest.update(_request_stats(messages))
        return replace(updated, messages=tuple(messages), manifest=manifest)

    async def build(
        self,
        source: BrainInput | None,
        *,
        reason: str,
        memory_prefetch: Any | None = None,
    ) -> InteractionContext:
        view_started = time.perf_counter()
        view = await self._views.read("interaction", {
            **interaction_query(source, reason, default_session_id=self._default_session_id),
            "memory_prefetch": memory_prefetch,
        })
        record_span(
            "brain.context.view",
            (time.perf_counter() - view_started) * 1000,
            attributes={
                "memory_status": str(getattr(view.memory, "status", "") or ""),
                "memory_read_id": str(getattr(view.memory, "diagnostic_read_id", "") or ""),
                "input_id": source.input_id if source is not None else "",
                "memory_prefetched": memory_prefetch is not None,
            },
        )
        render_started = time.perf_counter()
        system_prompt = compose_system(self._functional_prompt, self._views.agent_prompt(
            "interaction", session_id=source.session_id if source else self._default_session_id))
        messages: list[LLMMessage] = [LLMMessage(
            role="system",
            content=system_prompt,
        )]
        current_frames = ()
        selected = getattr(self._views, "selected_content", None)
        frame_options = selected("interaction", "frames", session_id=source.session_id if source else self._default_session_id) if callable(selected) else {}
        is_review = bool(review_data(source))
        if is_review:
            source = replace(source, metadata={**source.metadata, "runtime_review": {
                **review_data(source), "anchor_timestamp_ms": int(time.time() * 1000),
            }})
        elif source is not None and source.trigger == "frame" and source.image is None:
            source = replace(source, metadata={**source.metadata,
                "visual_anchor_timestamp_ms": int(time.time() * 1000)})
        if (source is not None and (source.trigger == "frame" or is_review)
                and getattr(view.state, "visual_available", None) is not False and frame_options is not None):
            current_frames = await self._views.read("frames", {
                "anchor_timestamp_ms": int(
                    review_data(source).get("anchor_timestamp_ms")
                    or source.metadata.get("visual_anchor_timestamp_ms")
                    or source.metadata.get("received_timestamp_ms")
                    or source.metadata.get("anchor_timestamp_ms")
                    or source.timestamp_ms
                    or 0
                ),
                "count": self._visual_frames_per_turn,
                "max_age_ms": self._visual_frame_max_age_ms,
                **frame_options,
                "session_id": source.session_id,
            })
        if not current_frames and getattr(view.state, "visual_available", None) is not False:
            current_frames = _current_visual_frames(
                source,
                view.frames,
                count=self._visual_frames_per_turn,
                max_age_ms=self._visual_frame_max_age_ms,
            )
        if self._epochs is not None:
            canonical_source_ids, canonical_frame_refs = source_coverage([
                *(getattr(view.memory, "summaries", ()) or ()),
                *(dict(refs=item.refs) for item in view.summaries)])
            lifecycle = getattr(view.memory, "summary_state", {}) or {}
            canonical_source_ids.update(lifecycle.get("covered_event_ids", ()))
            canonical_frame_refs.update(lifecycle.get("covered_frame_refs", ()))
            event_ids, frame_refs = await self._views.read("summary_coverage", {
                "session_id": source.session_id if source else self._default_session_id})
            canonical_source_ids.update(event_ids)
            canonical_frame_refs.update(frame_refs)
            now_ms = int(self._epochs.clock() * 1000)
            camera_available = getattr(view.state, "visual_available", None) is not False
            current_frames = tuple(f for f in current_frames if camera_available and
                                   0 <= now_ms - visual_received_at_ms(f) <= self._visual_frame_max_age_ms)
            live_frames = tuple(f for f in view.frames if camera_available and
                                0 <= now_ms - visual_received_at_ms(f) <= self._visual_frame_max_age_ms)
        else:
            live_frames = view.frames
        # Runtime resolves the bound evidence, including after camera failure
        # or window eviction; Brain never waits for Face or substitutes pixels.
        current_frames = event_visual_batch(source, current_frames, count=self._visual_frames_per_turn)
        current_frame_refs = {
            str(item.image.id or "")
            for item in current_frames
            if item.image is not None
        }
        if is_review:
            source = replace(source, metadata={**source.metadata, "runtime_review": {
                **review_data(source), "frame_refs": [item.image.id for item in current_frames if item.image is not None],
            }})
        face_subjects = getattr(view.memory, "face_identity_map", None)
        eligible_history_frames = tuple(
            event for event in view.frame_events
            if str(event.ref or "") not in current_frame_refs
        )
        if self._epochs is None:
            history_events, history_frames = bounded_interaction_history(view.events, eligible_history_frames,
                max_events=self._cache_config.max_events, max_images=self._history_images)
        else:
            history_events, history_frames = view.events, eligible_history_frames
        await prepare_frame_images((
            *(_frame(item) for item in (*current_frames, *live_frames)),
            *(event.data.get("frame") for event in history_frames),
            _frame(source),
        ))
        people_labels = identity_labels(view.memory, (
            *(current_frames or live_frames),
            *(event.data.get("frame") for event in history_frames),
        ))
        current = current_input_message(
            source, people_labels=people_labels, face_subjects=face_subjects,
        )
        source_refs = _source_refs(source)
        covered_dialogue_events = {
            (event.session_id, event.id)
            for event in history_events
            if not (
                event.kind in _USER_EVENT_KINDS
                and event.ref in source_refs
                and current is None
            )
        }
        # A current input is rendered separately even when its historical row
        # fell outside the event budget. Match refs, never utterance text.
        if current is not None and source is not None:
            covered_dialogue_events.update(
                (event.session_id, event.id)
                for event in view.events
                if event.kind in _USER_EVENT_KINDS
                and event.session_id == source.session_id
                and event.ref in source_refs
            )
        namespace = self._cache_namespace() if callable(self._cache_namespace) else self._cache_namespace
        cache_key = fingerprint((namespace, source.session_id if source else self._default_session_id,
                                 system_prompt, messages[1:]))
        cache_manifest: dict[str, Any] = {"context_policy": "rolling"}
        if self._epochs is not None:
            summary_manifest: dict[str, Any] = {}
            canonical = _history_summaries(SimpleNamespace(
                summaries=getattr(view.memory, "summaries", ()), recent_dialogue=(),
                summary_state=getattr(view.memory, "summary_state", {})), view.summaries, people_labels,
                diagnostics=summary_manifest)
            historical, cache_manifest = self._epochs.prepare(cache_key, history_events, history_frames,
                source_refs=source_refs,
                render=lambda events: _timeline_conversation_messages(events, source=None, live_frames=(),
                    frame_events=tuple(e for e in events if e.kind == "frame"), people_labels=people_labels,
                    include_live_frame=False, face_subjects=face_subjects, stable_history=True),
                visual_available=getattr(view.state, "visual_available", None) is not False,
                reset=bool(source and source.metadata.get("scene_reset")),
                identity_bindings=getattr(view.memory, "face_identity_map", {}) or {},
                canonical=canonical, canonical_source_ids=canonical_source_ids,
                canonical_frame_refs=canonical_frame_refs)
            cache_manifest.update(summary_manifest)
            trim = cache_manifest.get("history_trim") or {}
            notify_trim = getattr(self._views, "history_trimmed", None)
            if trim.get("event_ids") and callable(notify_trim):
                notify_trim(source.session_id if source else self._default_session_id,
                            f"{cache_key}:{cache_manifest['context_epoch']}")
            state = self._epochs.state(cache_key)
            request_summary = getattr(self._views, "request_history_summary", None)
            if state.summary_request and callable(request_summary):
                cache_manifest["formal_summary_requested"] = bool(request_summary(
                    source.session_id if source else self._default_session_id, state.summary_request,
                    force=cache_manifest["rotation_reason"] in ("image_budget", "event_budget")))
            # Stable memory, pending formal summaries, then append-only raw history.
            # Build memory
            # after selecting the epoch key so memory updates do not reset history.
            messages.append(memory_message(view.memory, include_history=False,
                include_observations=False, people_labels=people_labels))
            messages.extend(historical)
            state = self._epochs.state(cache_key)
            covered_dialogue_events.update((source.session_id if source else self._default_session_id, event_id)
                                          for event_id in (*state.seen, *state.coverage))
            covered_dialogue_events.update(
                (str(turn.get("session_id") or (source.session_id if source else self._default_session_id)), event_id)
                for turn in getattr(view.memory, "recent_dialogue", ()) or ()
                if (event_id := str(turn.get("event_id") or "")) in canonical_source_ids)
            prune = getattr(self._views, "prune_history", None)
            if callable(prune):
                prune(source.session_id if source else self._default_session_id,
                      canonical_frame_refs, state.visual_cutoff_ms,
                      retained_events=(*view.frame_events, *(event for epoch in self._epochs.states.values()
                                           for unit in epoch.units for event in unit.events)))
        else:
            messages.append(memory_message(
                view.memory,
                view.summaries,
                people_labels=people_labels,
                covered_dialogue_events=covered_dialogue_events,
            ))
        if self._epochs is not None:
            observations = _person_observations(view.memory, people_labels)
            if observations:
                messages.append(_line_message("## 人物最近出现记录（历史观察，不证明当前在场）\n" + observations))
            recent_dialogue = _dialogue_text(getattr(view.memory, "recent_dialogue", ()) or (),
                people_labels, seen=set(covered_dialogue_events))
            if recent_dialogue:
                messages.append(_line_message("## 尚未归档的近期对话\n" + recent_dialogue))
        if self._epochs is None:
            messages.extend(_timeline_conversation_messages(
                history_events,
                source=source,
                live_frames=view.frames,
                frame_events=history_frames,
                people_labels=people_labels,
                include_live_frame=not current_frames and not is_review,
                face_subjects=face_subjects,
            ))
        elif not current_frames and not is_review:
            live = _latest_live_observation(live_frames)
            if live is not None and getattr(view.state, "visual_available", None) is not False:
                live_message = _live_frame_message(live, people_labels=people_labels, face_subjects=face_subjects)
                if live_message is not None:
                    messages.append(live_message)
        if current_frames:
            messages.append(_visual_clip_message(current_frames, people_labels, face_subjects=face_subjects))
        floorplan = _floorplan_message(str(getattr(view.state, "body_state", "") or ""))
        if floorplan is not None:
            messages.append(floorplan)
        messages.append(_window_people_message(
            current_frames if is_review else current_frames or live_frames,
            people_labels, face_subjects=face_subjects,
            presence=getattr(view, "person_presence", None),
        ))
        deliveries = getattr(view, "deliveries", ())
        if deliveries:
            labels = {"pending": "待播", "playing": "播中", "delivered": "已交付",
                      "interrupted": "已中断", "failed": "失败"}
            messages.append(_line_message(interaction_user("deliveries", items=[
                {**item, "status": labels.get(item["status"], item["status"])} for item in deliveries])))
        if view.deferred:
            messages.append(LLMMessage(role="user", content=[{
                "type": "text",
                "text": _deferred_text(view.deferred),
            }]))
        if current is not None:
            messages.append(current)
        if view.plans:
            published = [f"{plan.task_id}：{plan.text}" for plan in view.plans if getattr(plan, "text", "")]
            if published:
                messages.append(_line_message("Task Agent 已发布的可选计划：\n" + "\n".join(published)))
        visual_trigger = _visual_trigger_message(source)
        if visual_trigger is not None:
            messages.append(visual_trigger)
        if source is not None and source.metadata.get("timed_reminder"):
            timer = source.metadata["timed_reminder"]
            messages.append(_line_message("本轮高优定时委托（原用户委托，并非现场新发言）：\n"
                + f"原定时间：{_clock(timer['scheduled_at_ms'])}；事项：{timer['text']}\n"
                + "按当前情况受理、播报或安排执行；已受理不表示后续 Task 已完成。"))
        if is_review:
            turn_reason = _review_reason(source, view)
            turn_instruction = _review_instruction(source, view)
            turn_scope = _review_scope(view)
        else:
            plain_reason = _context_reason(source, reason)
            turn_reason = _reason_label(plain_reason, view.reminders)
            turn_instruction = _reason_instruction(plain_reason, view.reminders)
            turn_scope = ""
        if source is not None and source.metadata.get("timed_reminder"):
            turn_reason = "已登记的定时委托到期"
        messages.append(LLMMessage(role="user", content=[{
            "type": "text",
            "text": _final_text(
                view.tasks,
                view.plans,
                view.task_elapsed_ms,
                missions_text=_render_missions(
                    view.missions, _default_todo(view.tasks, view.task_created_ms),
                    tasks=view.tasks,
                    reminders=getattr(getattr(view, "reminders", None), "reminders", ()),
                    handling=getattr(getattr(view, "reminders", None), "handling", ()),
                ),
                reason=turn_reason,
                instruction=turn_instruction,
                scope=turn_scope,
                state=view.state,
                has_input=current is not None,
                body_state=str(getattr(view.state, "body_state", "") or ""),
                executions=view.executions or {},
                task_tools=view.task_tools or {},
                recent_completed=getattr(view, "recent_completed", ()),
                recent_failed=getattr(view, "recent_failed", ()),
                task_finished_ms=view.task_finished_ms or {},
                task_notes=getattr(view, "task_notes", {}),
            ),
        }]))
        messages.extend(_subscription_messages(view, source))
        visible_tasks = _visible_tasks(
            view.tasks, recent_completed=getattr(view, "recent_completed", ()),
            recent_failed=getattr(view, "recent_failed", ()),
        )
        if self._epochs is not None:
            cache_manifest.update(_request_stats(messages))
            cache_manifest.update(self._epochs.record_request(cache_key, tuple(messages)))
            state = self._epochs.state(cache_key)
            history_events = tuple(e for u in state.units for e in u.events)
            history_frames = tuple(e for u in state.units for e in u.frames)
        record_span(
            "brain.context.render",
            (time.perf_counter() - render_started) * 1000,
            attributes={
                "message_count": len(messages),
                **{key: cache_manifest[key] for key in (
                    "context_policy", "context_epoch", "rotation_reason",
                    "request_image_count", "request_text_chars",
                ) if key in cache_manifest},
            },
        )
        return InteractionContext(
            messages=tuple(messages),
            source=source,
            reason=reason,
            manifest={
                **cache_manifest,
                "runtime_review": dict(review_data(source)),
                "source_event_refs": [event.id for event in history_events],
                "frame_refs": [event.ref for event in history_frames if event.ref],
                "current_clip_frame_refs": [
                    item.image.id
                    for item in current_frames
                    if item.image is not None
                ],
                "current_clip_frame_count": len(current_frames),
                "current_clip_span_ms": (
                    int(current_frames[-1].timestamp_ms)
                    - int(current_frames[0].timestamp_ms)
                    if len(current_frames) > 1
                    else 0
                ),
                "summary_refs": cache_manifest.get("summary_refs", [item.segment_id for item in view.summaries]),
                "task_refs": [task.id for task in visible_tasks],
                "plan_refs": [plan.id for plan in view.plans],
                "mission_refs": [
                    item.id for item in getattr(view.missions, "missions", ())
                ],
                "memory_status": str(getattr(view.memory, "status", "") or ""),
                "memory_read_id": str(getattr(view.memory, "diagnostic_read_id", "") or ""),
            },
            current_frames=current_frames,
        )


def _request_stats(messages: Any) -> dict[str, int]:
    images = sum(1 for m in messages if isinstance(m.content, (list, tuple)) for p in m.content
                 if isinstance(p, dict) and p.get("type") == "image_url")
    # Diagnostics only. Provider usage is the source of actual input token counts.
    return {"request_image_count": images, "request_text_chars": text_chars(messages)}


def _render_missions(
    state: Any,
    default_todo: tuple[dict[str, str], ...] = (),
    *,
    tasks: tuple[Any, ...] = (),
    reminders: tuple[Any, ...] = (),
    handling: tuple[Any, ...] = (),
) -> str:
    if isinstance(state, MissionState):
        mission_text = render_mission_context(state, default_todo=default_todo, tasks=tasks)
    else:
        mission_text = render_mission_context(MissionState(), default_todo=default_todo, tasks=tasks)
    paused_ids = {row.id for row in getattr(state, "missions", ()) if row.status == "paused"}
    active = [row for row in reminders if getattr(row, "status", "") != "closed" and not getattr(row, "timed", False)
              and getattr(row, "mission_id", "") not in paused_ids]
    lines = [mission_text, "## 待关注提醒（Reminder）"]
    if not active:
        lines.append("- 无")
    for row in active:
        lines.append(f"- {row.id}（{row.status}）：{row.text}")
        records = [entry for entry in handling if entry.reminder_id == row.id]
        if not records:
            lines.append("  暂无新的匹配依据；读取规则本身不表示条件已成立。")
        for entry in records[-8:]:
            lines.append(f"  本次依据 {entry.source_ref}：{entry.outcome}；{entry.note}")
        lines.append("  同一次情况不重复兑现；未知或感知中断不表示条件解除。一次性要求兑现后须显式关闭。")
    return "\n".join(lines)


def _default_todo(
    tasks: tuple[Any, ...],
    created_ms: dict[str, int] | None = None,
) -> tuple[dict[str, str], ...]:
    """Orphan staged/queued rows for the Mission section's default partition.

    The staged/queued split is a scheduler mechanic, not an agenda category:
    both are "not yet running", so they merge into one FIFO backlog, each row
    stamped with its generation time when known.
    """

    created = created_ms or {}
    orphans = [
        task
        for task in tasks
        if not getattr(task, "mission_id", "") and task.state in {"staged", "queued"}
    ]
    rows: list[dict[str, str]] = []
    for task in orphans:
        row = {
            "id": task.id,
            "content": task.content,
            "state": "待提交" if task.state == "staged" else "排队中",
        }
        stamp = int(created.get(task.id, 0) or 0)
        if stamp:
            row["created"] = _clock(stamp)
        rows.append(row)
    return tuple(rows)


def _system_prompt() -> str:
    # The copy lives in main_agent/prompts/interaction_brain.yaml.
    return interaction_system()


_TIMELINE_HEADING = "## 事件时间线"
_TIMELINE_TEXT_LIMIT = 120
_MAX_TIMELINE_IMAGES = 25
_MAX_TIMELINE_EVENTS = 80
_MAX_RECOGNIZED_PEOPLE = 8

_USER_EVENT_KINDS = USER_EVENT_KINDS
_TRIGGER_TEXTS = {
    "speech_final": "现场语音",
    "text": "文本",
    "manual": "手动",
}
_GOAL_STATE_TEXTS = {
    "open": "进行中",
    "paused": "暂停",
    "completed": "已完成",
    "cancelled": "已取消",
}


def _bounded_history(
    events: tuple[RuntimeEvent, ...],
    frame_events: tuple[RuntimeEvent, ...],
) -> tuple[tuple[RuntimeEvent, ...], tuple[RuntimeEvent, ...]]:
    return bounded_interaction_history(
        events, frame_events,
        max_events=_MAX_TIMELINE_EVENTS, max_images=_MAX_TIMELINE_IMAGES,
    )


def _timeline_conversation_messages(
    events: tuple[RuntimeEvent, ...],
    *,
    source: BrainInput | None,
    live_frames: tuple[BrainInput, ...],
    frame_events: tuple[RuntimeEvent, ...] = (),
    people_labels: dict[str, str] | None = None,
    include_live_frame: bool = True,
    face_subjects: dict[str, str] | None = None,
    stable_history: bool = False,
) -> tuple[LLMMessage, ...]:
    """Compile the runtime event stream into the conversation itself.

    User input, historical action narratives, terminal results and visual frames
    interleave as user messages. Only current-turn continuation (elsewhere) uses
    the native assistant/tool protocol; historical records are not new commands.
    """

    messages: list[LLMMessage] = [] if stable_history else [LLMMessage(
        role="user",
        content=[{"type": "text", "text": _TIMELINE_HEADING}],
    )]
    people_labels = people_labels if people_labels is not None else {}
    source_refs = _source_refs(source)
    if stable_history:
        lane = frame_events
    else:
        events, lane = _bounded_history(events, frame_events)
    selected_frame_ids = {event.id for event in lane}
    latest_frame_event = lane[-1] if lane else None
    live = _latest_live_observation(live_frames)
    # Only one frame may claim to be the current view: the live window can hold
    # a newer non-decision frame that never entered the timeline.
    timeline_shows_current = not stable_history and include_live_frame and latest_frame_event is not None and (
        live is None or live.timestamp_ms <= latest_frame_event.timestamp_ms
    )

    task_states: dict[str, str] = {}
    task_contents: dict[str, str] = {}
    plan_signals: dict[str, tuple[int, int, bool]] = {}
    goal_statuses: dict[str, str] = {}
    mission_statuses: dict[str, str] = {}
    pending_tools: list[RuntimeEvent] = []

    if not events and not stable_history:
        messages.append(LLMMessage(role="user", content=[{"type": "text", "text": "- 无"}]))

    for event in events:
        kind = event.kind
        data = event.data if isinstance(event.data, dict) else {}
        if kind == "tool_completed" and data.get("tool_name") in {
            "memory_search", "take_note", "thinking",
        }:
            # These results drive the next turn, so retain their full payload
            # instead of the archival one-line history_text.
            if pending_tools and _turn_of(pending_tools[0]) != _turn_of(event):
                _flush_tool_round(messages, pending_tools)
            pending_tools.append(event)
            continue
        if data.get("history_text"):
            _flush_tool_round(messages, pending_tools)
            messages.append(_line_message(
                f'- [{_clock(event.timestamp_ms)}] {data["history_text"]}'
            ))
            continue
        if kind == "tool_completed":
            if pending_tools and _turn_of(pending_tools[0]) != _turn_of(event):
                _flush_tool_round(messages, pending_tools)
            pending_tools.append(event)
            continue
        _flush_tool_round(messages, pending_tools)
        if kind == "frame":
            if event.id not in selected_frame_ids:
                continue
            message = _frame_event_message(
                event,
                current=timeline_shows_current and event is latest_frame_event,
                people_labels=people_labels,
                face_subjects=face_subjects,
                historical_label=stable_history,
            )
            if message is not None:
                messages.append(message)
        elif kind in _USER_EVENT_KINDS:
            metadata = data.get("metadata")
            text = str(
                (
                    metadata.get("raw_transcript")
                    if isinstance(metadata, dict)
                    else ""
                )
                or data.get("text")
                or ""
            ).strip()
            if not text or (event.ref and event.ref in source_refs):
                continue
            note = "（待复检）" if isinstance(metadata, dict) and metadata.get("deferred") else ""
            # System-origin inputs (device faults) are not user speech: no
            # speaker attribution and no trigger parenthetical — the line
            # reads "- [time] 系统：<fault text>".
            system_origin = isinstance(metadata, dict) and bool(metadata.get("system_origin"))
            label = "系统" if system_origin else speaker_label(
                metadata, people_labels, face_subjects=face_subjects,
            )
            trigger_note = "" if system_origin else f"（{_TRIGGER_TEXTS.get(kind, kind)}）"
            messages.append(_line_message(
                f"- [{_clock(event.timestamp_ms)}] {label}{trigger_note}："
                f"{_truncate(text)}{note}"
            ))
        elif kind == "task_state":
            line = _task_state_line(event, task_states, task_contents)
            if line:
                messages.append(_line_message(line))
        elif kind == "plan_changed":
            line = _plan_line(event, plan_signals, task_contents)
            if line:
                messages.append(_line_message(f"- [{_clock(event.timestamp_ms)}] {line}"))
        # Retired Goal records remain readable in historical timelines.
        elif kind == "goal_state":
            lines = _goal_lines(event, goal_statuses)
            if lines:
                messages.append(_line_message("\n".join(lines)))
        elif kind == "mission_state":
            lines = _mission_lines(event, mission_statuses)
            if lines:
                messages.append(_line_message("\n".join(lines)))
    _flush_tool_round(messages, pending_tools)

    if include_live_frame and live is not None and (
        latest_frame_event is None or live.timestamp_ms > latest_frame_event.timestamp_ms
    ):
        message = _live_frame_message(
            live, people_labels=people_labels, face_subjects=face_subjects,
        )
        if message is not None:
            messages.append(message)
    return tuple(messages)


def _current_visual_frames(
    source: BrainInput | None,
    frames: tuple[BrainInput, ...],
    *,
    count: int,
    max_age_ms: int,
) -> tuple[BrainInput, ...]:
    if source is None or (source.trigger != "frame" and not review_data(source)):
        return ()
    anchor = int(
        review_data(source).get("anchor_timestamp_ms")
        or source.metadata.get("visual_anchor_timestamp_ms")
        or source.metadata.get("received_timestamp_ms")
        or source.metadata.get("anchor_timestamp_ms")
        or source.timestamp_ms
        or 0
    )
    oldest = anchor - max(1, int(max_age_ms)) if anchor else 0
    session_id = str(source.session_id or "default")
    selected = [
        item for item in frames
        if item.image is not None
        and str(item.session_id or "default") == session_id
        and (not anchor or visual_received_at_ms(item) <= anchor)
        and (not oldest or visual_received_at_ms(item) >= oldest)
    ]
    selected.sort(key=visual_received_at_ms)
    return tuple(selected[-max(1, int(count)):])


def _visual_clip_message(
    frames: tuple[BrainInput, ...],
    people_labels: dict[str, str] | None = None,
    *, face_subjects: dict[str, str] | None = None,
) -> LLMMessage:
    event_evidence = bool(frames[-1].metadata.get("event_frame_id"))
    span_ms = (
        int(frames[-1].timestamp_ms) - int(frames[0].timestamp_ms)
        if len(frames) > 1
        else 0
    )
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            "## 本轮视觉片段\n"
            f"以下 {len(frames)} 帧按拍摄时间从早到晚排列，时间跨度 {span_ms} ms。"
            + ("最后一帧是本次人物事件绑定的标注画面，证明事件发生时的情况，不代表此刻的最新相机画面。"
               if event_evidence else "它们属于同一次视觉触发，请作为一段短视频判断变化；最后一帧是当前状态。")
            + "这些帧只证明各自拍摄时刻的情况，不能替代历史或沿途时段的证据。"
        ),
    }]
    for index, observation in enumerate(frames, start=1):
        frame = _frame(observation)
        content.append({
            "type": "text",
            "text": (
                f"[{event_time_label(observation.timestamp_ms)}] "
                f"片段 {index}/{len(frames)}"
                + (("（本次人物事件的标注画面）" if event_evidence else "（当前最新画面）")
                   if index == len(frames) else "")
            ),
        })
        people = _recognized_people(frame, people_labels, face_subjects=face_subjects)
        if people:
            content.append({
                "type": "text",
                "text": f"识别人物：{'、'.join(people)}",
            })
        item = _image_item(frame, include_data=True)
        if item is not None:
            content.append(item)
    return LLMMessage(role="user", content=content)


def _line_message(line: str) -> LLMMessage:
    return LLMMessage(role="user", content=[{"type": "text", "text": line}])


def _turn_of(event: RuntimeEvent) -> str:
    data = event.data if isinstance(event.data, dict) else {}
    return str(data.get("turn_id") or "")


def _flush_tool_round(messages: list[LLMMessage], pending: list[RuntimeEvent]) -> None:
    """Emit one assistant tool_calls message plus its native tool results."""

    if not pending:
        return
    rounds = pending[:]
    pending.clear()
    tool_calls: list[dict[str, Any]] = []
    results: list[tuple[str, str]] = []
    for event in rounds:
        data = event.data if isinstance(event.data, dict) else {}
        call_id = str(event.ref or data.get("call_id") or event.id)
        name = str(data.get("tool_name") or "unknown")
        arguments = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
        tool_calls.append({
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(
                    to_jsonable(arguments),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            },
        })
        content = to_jsonable(data.get("content"))
        status = str(data.get("status") or "")
        rendered = (
            render_search_result(arguments, content)
            if name == "memory_search"
            else content if isinstance(content, str)
            else json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        )
        if status and status != "completed":
            rendered = f"[{status}] {rendered}".rstrip()
        results.append((call_id, rendered))
    messages.append(LLMMessage(role="assistant", content="", tool_calls=tool_calls))
    for call_id, rendered in results:
        messages.append(LLMMessage(role="tool", tool_call_id=call_id, content=rendered))


def _task_state_line(
    event: RuntimeEvent,
    task_states: dict[str, str],
    task_contents: dict[str, str],
) -> str:
    data = event.data if isinstance(event.data, dict) else {}
    task_id = str(data.get("id") or "")
    state = str(data.get("state") or "")
    content = str(data.get("content") or "").strip()
    if task_id and content:
        task_contents[task_id] = content
    if not task_id or state == task_states.get(task_id):
        return ""
    task_states[task_id] = state
    state_text = _TASK_STATE_TEXTS.get(state, state)
    label = _truncate(task_contents.get(task_id) or content, 60)
    body = f"任务「{label}」{state_text}" if label else f"任务{state_text}"
    message = str(data.get("message") or "").strip()
    if message and state in {"paused", "completed", "failed"}:
        body += f"（{_truncate(message, 60)}）"
    return f"- {_clock(event.timestamp_ms)} {body}"


def _plan_line(
    event: RuntimeEvent,
    plan_signals: dict[str, tuple[int, int, bool]],
    task_contents: dict[str, str],
) -> str:
    data = event.data if isinstance(event.data, dict) else {}
    task_id = str(data.get("task_id") or "")
    revision = int(data.get("revision") or 0)
    steps = data.get("steps") if isinstance(data.get("steps"), list) else []
    statuses = [
        str(step.get("status") or "")
        for step in steps
        if isinstance(step, dict)
    ]
    failed = sum(1 for status in statuses if status == "failed")
    done = sum(1 for status in statuses if status in {"done", "failed", "skipped"})
    all_terminal = bool(statuses) and all(
        status in {"done", "failed", "skipped"} for status in statuses
    )
    current = (revision, failed, all_terminal)
    previous = plan_signals.get(task_id)
    if previous == current:
        return ""
    plan_signals[task_id] = current
    if previous is None or previous[0] != revision:
        label = "已生成" if revision <= 1 else f"已修改（第 {revision} 版）"
        body = f"任务计划{label}（{len(statuses)} 步）"
    elif failed > previous[1]:
        position = next(
            index + 1
            for index, status in enumerate(statuses)
            if status == "failed"
        )
        body = f"任务计划第 {position} 步失败（{done}/{len(statuses)}）"
    else:
        body = f"任务计划完成（{done}/{len(statuses)}）"
    content = task_contents.get(task_id, "")
    prefix = f"任务「{_truncate(content, 40)}」的" if content else ""
    return prefix + body


def _goal_lines(
    event: RuntimeEvent,
    goal_statuses: dict[str, str],
) -> list[str]:
    data = event.data if isinstance(event.data, dict) else {}
    goals = data.get("goals") if isinstance(data.get("goals"), list) else []
    current: dict[str, str] = {}
    texts: dict[str, str] = {}
    for item in goals:
        if not isinstance(item, dict):
            continue
        goal_id = str(item.get("id") or "")
        if not goal_id:
            continue
        current[goal_id] = str(item.get("status") or "")
        texts[goal_id] = str(item.get("goal") or "").strip()
    lines: list[str] = []
    clock = _clock(event.timestamp_ms)
    for goal_id, status in current.items():
        previous = goal_statuses.get(goal_id)
        if previous == status:
            continue
        label = _truncate(texts.get(goal_id, ""), 60)
        if previous is None:
            lines.append(f"- {clock} 新增目标「{label}」")
        else:
            lines.append(
                f"- {clock} 目标「{label}」{_GOAL_STATE_TEXTS.get(status, status)}"
            )
    goal_statuses.clear()
    goal_statuses.update(current)
    return lines


def _mission_lines(
    event: RuntimeEvent,
    mission_statuses: dict[str, str],
) -> list[str]:
    data = event.data if isinstance(event.data, dict) else {}
    missions = data.get("missions") if isinstance(data.get("missions"), list) else []
    current: dict[str, str] = {}
    texts: dict[str, str] = {}
    for item in missions:
        if not isinstance(item, dict):
            continue
        mission_id = str(item.get("id") or "")
        if not mission_id:
            continue
        current[mission_id] = str(item.get("status") or "")
        texts[mission_id] = str(item.get("text") or "").strip()
    lines: list[str] = []
    clock = _clock(event.timestamp_ms)
    for mission_id, status in current.items():
        previous = mission_statuses.get(mission_id)
        if previous == status:
            continue
        label = _truncate(texts.get(mission_id, ""), 60)
        if previous is None:
            lines.append(f"- {clock} 新增跟踪事项「{label}」")
        else:
            lines.append(
                f"- {clock} 跟踪事项「{label}」{_MISSION_STATUS_TEXTS.get(status, status)}"
            )
    mission_statuses.clear()
    mission_statuses.update(current)
    return lines


def _frame_event_message(
    event: RuntimeEvent,
    *,
    current: bool,
    people_labels: dict[str, str] | None = None,
    face_subjects: dict[str, str] | None = None,
    historical_label: bool = False,
) -> LLMMessage | None:
    data = event.data if isinstance(event.data, dict) else {}
    frame = data.get("frame")
    item = _image_item(frame, include_data=current)
    if item is None:
        return None
    content: list[dict[str, Any]] = []
    if current:
        content.append({"type": "text", "text": (
            f"【当前最新画面】时间：{event_time_label(event.timestamp_ms)}；"
            "用于判断此拍摄时刻的现场；历史或沿途问题以对应时段的证据为准，当前没出现不代表此前没见过。"
        )})
    elif historical_label:
        content.append({"type": "text", "text": f"【历史画面】拍摄时间：{event_time_label(event.timestamp_ms)}；仅证明当时场景。"})
    people = _recognized_people(frame, people_labels, face_subjects=face_subjects)
    if people:
        content.append({"type": "text", "text": f"{'历史' if historical_label else '当前'}画面识别到人物：{'、'.join(people)}"})
    content.append(item)
    return LLMMessage(role="user", content=content)


def _live_frame_message(
    observation: BrainInput,
    *,
    people_labels: dict[str, str] | None = None,
    face_subjects: dict[str, str] | None = None,
) -> LLMMessage | None:
    frame = _frame(observation)
    item = _image_item(frame, include_data=True)
    if item is None:
        return None
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            f"【当前最新画面】时间：{event_time_label(observation.timestamp_ms)}；"
            "用于判断此拍摄时刻的现场；历史或沿途问题以对应时段的证据为准，当前没出现不代表此前没见过。"
        ),
    }]
    people = _recognized_people(frame, people_labels, face_subjects=face_subjects)
    if people:
        content.append({"type": "text", "text": f"当前画面识别到人物：{'、'.join(people)}"})
    content.append(item)
    return LLMMessage(role="user", content=content)


def _latest_live_observation(frames: tuple[BrainInput, ...]) -> BrainInput | None:
    for observation in reversed(frames):
        if _frame_url(observation):
            return observation
    return None


def _floorplan_message(body_state: str) -> LLMMessage | None:
    """Latest pose drawing for this turn. The JPEG is not written to disk."""

    frame = render_floorplan(body_state)
    if frame is None:
        return None
    url = frame.data_url()
    heading, _, pose_caption = frame.caption.partition("\n")
    # This live render uses server time, not the SLAM sample timestamp.
    pose_caption = pose_caption.replace("采集时间：", "平面图生成时间：", 1)
    return LLMMessage(role="user", content=[
        {"type": "text", "text": f"{heading}\n{floorplan_reference(include_routes=False)}\n{pose_caption}".strip()},
        {"type": "image_url", "kind": "floorplan", "image_url": {"url": url}},
    ])


def _window_people_message(
    frames: tuple[BrainInput, ...],
    people_labels: dict[str, str] | None = None,
    *, face_subjects: dict[str, str] | None = None,
    presence: dict[str, Any] | None = None,
) -> LLMMessage:
    if presence is not None:
        people = []
        for face in presence.get("faces", ()):
            name = str(face.get("display_name") or "").strip()
            status = str(face.get("identity_status") or "unknown")
            ref = str(face.get("encounter_id") or "")[:8]
            suffix = f"，人物 {ref}" if ref else ""
            age = int(face.get("last_seen_age_ms") or 0)
            if face.get("visibility") == "recent":
                seen = "刚刚看见" if age < 1000 else f"最近看见于{_duration_text(age)}前"
                suffix += f"，短暂未检出，{seen}"
            if name and face.get("person_id") and status in {"candidate", "confirmed"}:
                label = "候选身份，尚未确认" if status == "candidate" else "已确认"
                face_key = f"face:{face.get('identity_store_id') or ''}:{face['person_id']}"
                subject_id = (face_subjects or {}).get(face_key)
                subject = f"，{subject_id}" if subject_id else ""
                people.append(f"{name}（{label}{subject}{suffix}）")
            else:
                people.append(f"未识别人物（{suffix.lstrip('，')}）" if suffix else "未识别人物")
        text = interaction_user("window_people", people=people, stranger_count=0,
                                unavailable=not presence.get("available"))
        return LLMMessage(role="user", content=[{"type": "text", "text": text}])
    observation = _latest_live_observation(frames)
    frame = _frame(observation) if observation is not None else None
    text = interaction_user(
        "window_people",
        people=_recognized_people(frame, people_labels, face_subjects=face_subjects),
        stranger_count=_unknown_people_count(frame),
    )
    return LLMMessage(role="user", content=[{"type": "text", "text": text}])


def _image_item(
    frame: Any, *, include_data: bool,
) -> dict[str, Any] | None:
    """Build one image content item; history frames ride on their uuid only."""

    image = frame_image(frame, variant="annotated")
    url, uuid = image.url, image.uuid
    if not uuid and url:
        uuid = _media_uuid(url)
    if not uuid and not url:
        return None
    item: dict[str, Any] = {
        "type": "image_url",
        "image_url": {"url": url if include_data else None},
    }
    if url and not include_data:
        # Kept only until provider payload preparation. UUID-aware local
        # providers omit it; providers without that extension restore it.
        item["_fallback_image_url"] = url
    if uuid:
        item["uuid"] = uuid
    return item


def _media_uuid(data_url: str) -> str:
    value = str(data_url or "").strip()
    if not value:
        return ""
    return "media_" + sha1(value.encode("utf-8")).hexdigest()[:24]


def _recognized_people(
    frame: Any,
    people_labels: dict[str, str] | None = None,
    *, face_subjects: dict[str, str] | None = None,
) -> list[str]:
    return recognized_people_labels(
        frame, people_labels or {}, face_subjects=face_subjects,
        include_candidates=True,
    )[:_MAX_RECOGNIZED_PEOPLE]


def _unknown_people_count(frame: Any) -> int:
    track_ids: set[int] = set()
    untracked_visible = False
    for face in getattr(frame, "faces", None) or ():
        person_id = str(
            face.get("person_id") if isinstance(face, dict) else getattr(face, "person_id", "")
        ).strip()
        if person_id:
            continue
        track_id = face.get("track_id") if isinstance(face, dict) else getattr(face, "track_id", None)
        if track_id is None:
            untracked_visible = True
        else:
            track_ids.add(int(track_id))
    return len(track_ids) + int(untracked_visible)


def _visible_tasks(
    tasks: tuple[Any, ...], *, recent_completed: tuple[Any, ...] = (),
    recent_failed: tuple[Any, ...] = (),
) -> tuple[Any, ...]:
    return (
        *(task for task in tasks if task.state not in TERMINAL_TASK_STATES),
        *recent_completed,
        *recent_failed,
    )


# The timeline keeps the transcript; this panel only guards immediate repeats.
_AGENT_OUTPUT_WINDOW_MS = 600_000


def _final_text(
    tasks: tuple[Any, ...],
    plans: tuple[Any, ...],
    elapsed_ms: dict[str, int] | None,
    *,
    missions_text: str,
    reason: str,
    instruction: str = "",
    scope: str = "",
    state: Any,
    has_input: bool,
    body_state: str = "",
    executions: dict[str, tuple[str, ...]] | None = None,
    task_tools: dict[str, tuple[tuple[Any, Any], ...]] | None = None,
    recent_completed: tuple[Any, ...] = (),
    recent_failed: tuple[Any, ...] = (),
    task_finished_ms: dict[str, int] | None = None,
    task_notes: dict | None = None,
) -> str:
    """Render the final context message: task states, agenda, and turn state.

    The Runtime panel reports the tasks themselves — running and paused,
    regardless of Mission ownership. The agenda carries multi-step Missions,
    their live Task references, standalone reminders and orphan todos.
    Recent completed and failed tasks have separate, expiring result panels.
    Cancelled tasks remain historical facts in Runtime's timeline.
    """

    plans_by_task = {plan.task_id: plan for plan in plans}
    elapsed_ms = elapsed_ms or {}
    executions = executions or {}
    task_tools = task_tools or {}
    running: list[dict[str, Any]] = []
    paused: list[dict[str, Any]] = []
    for task in tasks:
        if task.mission_id and task.state not in {"running", "paused"}:
            continue  # staged/queued/terminal mission tasks live in the agenda
        if task.state == "running":
            duration = max(0, int(elapsed_ms.get(task.id, 0)))
            phase, execution_text, tool_name = _execution_fields(executions.get(task.id))
            running.append({
                "id": task.id,
                "content": task.content,
                "message": str(task.message or ""),
                "execution_phase": phase,
                "execution_text": execution_text,
                "duration": _duration_text(duration),
                "steps": _tool_steps(
                    task_tools.get(task.id, ()),
                    phase=phase,
                    tool_name=tool_name,
                    execution_text=execution_text,
                ),
            })
        elif task.state == "paused":
            duration = max(0, int(elapsed_ms.get(task.id, 0)))
            phase, execution_text, tool_name = _execution_fields(executions.get(task.id))
            parts = [
                part
                for part in (
                    f"上次进展：{_truncate(task.message, 60)}" if task.message else "",
                    f"累计运行：{_duration_text(duration)}" if duration else "",
                    _paused_plan_tail(plans_by_task.get(task.id)),
                )
                if part
            ]
            paused.append({
                "id": task.id,
                "content": task.content,
                "state_label": "执行受阻" if task.pause_reason == "blocked" else "用户暂停",
                "pause_reason": str(task.pause_reason or "user_requested"),
                "tail": "；".join(parts),
                "steps": _tool_steps(
                    task_tools.get(task.id, ()),
                    phase=phase,
                    tool_name=tool_name,
                    execution_text=execution_text,
                ),
            })
    now_ms = int(time.time() * 1000)
    return interaction_user(
        "final",
        task_note_items=[{"content": task.content, "notes": render_task_notes(task_notes[task.id])}
            for task in tasks if (task_notes or {}).get(task.id)
            and (task.state in {"running", "paused"} or task in (*recent_completed, *recent_failed))],
        running=running,
        paused=paused,
        completed=[{
            "id": task.id,
            "content": task.content,
            "message": _truncate(str(task.message or ""), 300),
            "finished_clock": _clock((task_finished_ms or {}).get(task.id, 0)),
        } for task in recent_completed],
        failed=[{
            "id": task.id,
            "content": task.content,
            "message": _truncate(str(task.message or ""), 300),
            "finished_clock": _clock((task_finished_ms or {}).get(task.id, 0)),
        } for task in recent_failed],
        missions_section=missions_text,
        clock=clock_text(),
        reason=_reason_label(reason),
        instruction=instruction,
        scope=scope,
        agent_speaking="是" if state.agent_speaking else "否",
        user_speaking="是" if getattr(state, "user_speaking", False) else "否",
        agent_output_status=str(getattr(state, "agent_output_status", "") or ""),
        current_agent_text=str(getattr(state, "current_agent_text", "") or ""),
        recent_agent_outputs=[{"text": item.text, "clock": _clock(item.timestamp_ms),
                              "status": {"finished": "已结束", "interrupted": "已中断", "failed": "失败"}.get(item.status, item.status)}
                             for item in getattr(state, "recent_agent_outputs", ())
                             if now_ms - int(getattr(item, "timestamp_ms", 0) or 0) <= _AGENT_OUTPUT_WINDOW_MS],
        output_sound="静音中" if getattr(state, "output_muted", False) else "可发声",
        visual_state=_visual_state_text(state),
        state_issues=[
            {
                "key": str(getattr(item, "key", "") or ""),
                "status": str(getattr(item, "status", "") or ""),
                "reason": str(getattr(item, "reason", "") or ""),
                "message": str(getattr(item, "message", "") or ""),
                "severity": str(getattr(item, "severity", "") or ""),
                "active": bool(getattr(item, "active", False)),
                "already_announced": bool(
                    getattr(item, "already_announced", False)
                ),
            }
            for item in getattr(state, "issues", ())
        ],
        has_input=has_input,
        body_state=body_state,
    )


def _execution_fields(value: Any) -> tuple[str, str, str]:
    if not isinstance(value, tuple):
        return "", "", ""
    phase = str(value[0] if len(value) > 0 else "")
    text = str(value[1] if len(value) > 1 else "")
    tool = str(value[2] if len(value) > 2 else "")
    return phase, text, tool


def _tool_steps(
    results: tuple[tuple[Any, Any], ...],
    *,
    phase: str,
    tool_name: str,
    execution_text: str = "",
) -> list[dict[str, str]]:
    """One line per task tool call and its result.

    The list exists only while the task is on the running or paused panel.
    A call still in flight is the last line and has no result yet.
    """

    rows = [
        {
            "index": str(index),
            "output": _tool_step_text(call, result),
        }
        for index, (call, result) in enumerate(results, start=1)
    ]
    if phase in {"dispatched", "running"} and tool_name:
        output = f"{tool_name} → 执行中"
        if execution_text:
            output += f"；{execution_text}"
        rows.append({
            "index": str(len(rows) + 1),
            "output": _truncate(output, 220),
        })
    return rows


def _tool_step_text(call: Any, result: Any) -> str:
    arguments = getattr(call, "arguments", {}) or {}
    args = ", ".join(
        f"{key}={text}"
        for key, value in arguments.items()
        if key not in {"reply", "image", "jpeg", "frame", "data"}
        and (text := _short_arg(value))
    )
    name = str(getattr(call, "name", "") or "tool")
    call_text = f"{name}({args})" if args else name
    outcome = _short_result(result)
    return _truncate(f"{call_text} → {outcome}" if outcome else call_text, 220)


def _short_arg(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
        if not text or text.startswith("data:image") or len(text) > 80:
            return ""
        return text
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return ""


def _short_result(result: Any) -> str:
    content = getattr(result, "content", "")
    status = str(getattr(result, "status", "") or "")
    if isinstance(content, dict):
        lead = str(
            content.get("reason") or content.get("message") or content.get("summary") or ""
        ).strip()
        scalars = []
        for key, value in content.items():
            if key in {"reason", "message", "summary", "bbox", "refine", "image", "jpeg", "frame", "data"}:
                continue
            text = _short_arg(value)
            if text:
                scalars.append(f"{key}={text}")
        body = "；".join(part for part in (lead, ", ".join(scalars[:4])) if part)
    elif isinstance(content, str):
        body = content.strip()
    else:
        body = ""
    if status and status != "completed":
        body = f"{status}：{body}".strip("：")
    return body


def _paused_plan_tail(plan: Any) -> str:
    if plan is None or plan.active_step is None:
        return ""
    return f"计划 {plan.done_count}/{len(plan.steps)}，停在：{plan.active_step.text}"


_TASK_STATE_TEXTS = {
    "staged": "进入待运行",
    "queued": "排队中",
    "running": "开始运行",
    "paused": "被暂停",
    "completed": "已完成",
    "failed": "失败",
    "cancelled": "被取消",
}

_MISSION_STATUS_TEXTS = {
    "active": "进行中",
    "blocked": "受阻",
    "completed": "已完成",
    "failed": "未达成",
    "cancelled": "已取消",
}

_ANOMALY_REASON_TEXTS = {
    "nav_stuck": "导航卡住",
    "unknown": "设备异常",
}


def _deferred_text(entries: Any) -> str:
    items = [
        {
            "text": str(getattr(entry, "text", "") or ""),
            "clock": _clock(getattr(entry, "ts", 0)),
        }
        for entry in entries
    ]
    return interaction_user("deferred", items=items)


def _review_reason(source: BrainInput, view: Any) -> str:
    """Facts that woke this turn, one label per cause, no instructions mixed in."""

    labels = list(review_reason_labels(review_data(source)))
    for cause in review_causes(source):
        if not cause.startswith("reminder_review:") or "提醒到期" not in labels:
            continue
        resolved = _reminder_context_reason(cause, view.reminders)
        if resolved != cause:
            labels[labels.index("提醒到期")] = resolved
    return "；".join(dict.fromkeys(labels))


def _review_instruction(source: BrainInput, view: Any) -> str:
    """What this turn is asked to do, most pressing cause first."""

    causes = sorted(review_causes(source), key=cause_priority, reverse=True)
    parts = list(dict.fromkeys(
        part for part in (_reason_instruction(cause, view.reminders) for cause in causes) if part
    ))
    if not review_data(source).get("frame_refs"):
        parts.append("本轮无新鲜帧，不用历史画面判断当前现场。")
    return "".join(parts)


def _review_scope(view: Any) -> str:
    scope = [f"任务 {task.id}（{_TASK_STATE_TEXTS.get(task.state, task.state)}）"
             for task in view.tasks if task.state not in TERMINAL_TASK_STATES]
    scope.extend(f"Mission {mission.id}" for mission in getattr(view.missions, "missions", ())
                 if getattr(mission, "status", "") not in {"completed", "failed", "cancelled", "closed", "done", "abandoned", "paused"})
    scope.extend(issue.message for issue in getattr(view.state, "issues", ()) if issue.active and issue.message)
    if view.deferred:
        scope.append("暂存现场语音")
    return "、".join(scope)


def _state_review_text(key: str, transition: str, message: str = "") -> str:
    instructions = {
        ("visual", "degraded"): "说明画面不可用及任务影响；不依据旧画面判断现场。",
        ("visual", "recovered"): "检查最新画面和任务能否继续；需要时说明下一步。",
        ("device_link", "disconnected"): "说明设备连接断开及处理安排。",
        ("device_link", "recovered"): "检查任务状态，决定是否继续。",
        ("motion", "stopped"): "说明异常停止原因及下一步；已有确认不重复。",
        ("runtime", "stopped"): "确认剩余任务已取消；停止请求尚未确认时 speak，已有确认不重复。",
    }
    return instructions.get((key, transition), (
        f"检查状态变化对任务的影响：{message or key + ' ' + transition}；说明必要的处理安排。"
    ))


def _task_review_text(task_id: str, cause: str) -> str:
    if cause.startswith(("state:", "terminal:")):
        state = cause.partition(":")[2]
        instructions = {
            "queued": "任务已排队，尚未开始执行；结合运行任务和执行记录说明等待状态，已告知则不重复。",
            "running": "任务已启动，实际动作以执行记录为准；尚未下发时只说明正在安排，本次事项已告知则不重复。",
            "completed": "用 speak 交付具体结果或待转达内容；已交付则不重复。",
            "failed": "用 speak 说明失败原因及下一步。",
            "cancelled": "用 speak 确认取消；已有停止确认则不重复。",
            "paused": "说明暂停原因和后续安排；user_requested 等用户明确要求继续，blocked 处理阻塞和中途交互，确认条件满足后恢复排队。",
        }
        instruction = instructions.get(state, "检查任务状态，处理尚未交付的事项。")
    elif cause.startswith("plan_step_failed:"):
        instruction = f"说明第 {cause.partition(':')[2]} 步的失败原因及下一步；单步失败不等于任务失败。"
    elif cause.startswith("plan_finished:"):
        instruction = "核对任务实际结果并交付；计划结束不等于任务成功。"
    else:
        instruction = {
            "progress": "说明新的进展、发现或阻塞。",
            "plan_created": "简短说明先做什么；整体计划不算后续每个动作已告知。",
            "plan_updated": "说明影响用户预期的调整及下一步。",
            "plan_step": "说明尚未告知的新步骤；同一步的重复状态不重复说。",
            "running_idle": "检查阻塞、待交付结果及尚未告知的动作。",
            "paused_idle": "检查恢复条件；能恢复则处理，需要协助则询问。",
            "delivery": "核对转达状态；原任务全部要求已达成则 task_manage complete，不重复已交付内容。",
        }.get(cause, "检查最新状态，处理尚未交付的事项。")
    return f"任务 {task_id}：{instruction}"


def _reason_parts(reason: str, reminders: Any = None) -> tuple[str, str]:
    """Split a trigger into the fact that woke this turn and what it asks for."""

    head, _, rest = str(reason or "").partition(":")
    if head == "reminder_review":
        label = _reminder_context_reason(reason, reminders)
        return (label if label != reason else f"提醒已到期（{rest}）"), (
            "按本轮定时委托优先处理，结合现场选择播报、创建或补充任务，也可说明调整安排。"
            "本次受理不表示后续执行完成。定时投递由 Runtime 确认，无须管理内部回执。不念内部编号。"
        )
    if head == "task_execution":
        return f"任务 {rest} 工具调用", (
            f"任务 {rest}：speak 简述当前动作；同一内容已告知或正在播报则 silent。"
        )
    if head == "memory_review":
        return "交互摘要更新", "检查新增摘要中的待办和承诺；有待处理事项就推进，不复述摘要。"
    if reason == "heartbeat":
        return "定时复检", "检查画面、任务、承诺；说明新动作、阻塞或结果，无新事项才 silent。"
    if reason == "review":
        return "状态复检", "检查画面、任务、承诺，处理尚未交付的事项。"
    if head == "task_review":
        task_id, _, cause = rest.partition(":")
        return f"任务 {task_id} 复检", _task_review_text(task_id, cause)
    if head == "state_review":
        key, _, transition = rest.partition(":")
        return "运行状态变化", _state_review_text(key, transition)
    if head in {"task_state", "task_completed"}:
        task_id, _, state = rest.partition(":")
        return f"任务 {task_id} 状态更新", _task_review_text(task_id, f"state:{state}")
    if head == "task_progress":
        return f"任务 {rest} 进展", _task_review_text(rest, "progress")
    if head == "plan_created":
        return f"任务 {rest} 计划已生成", _task_review_text(rest, "plan_created")
    if head == "plan_updated":
        return f"任务 {rest} 计划已更新", _task_review_text(rest, "plan_updated")
    if head == "plan_step_failed":
        task_id, _, step = rest.rpartition(":")
        return f"任务 {task_id} 计划步骤失败", _task_review_text(task_id, f"plan_step_failed:{step}")
    if head == "plan_finished":
        task_id, _, progress = rest.rpartition(":")
        return f"任务 {task_id} 计划结束", _task_review_text(task_id, f"plan_finished:{progress}")
    if head == "mission_review":
        return "Mission 更新", "检查承诺的变化、条件及下一步；推进待办并说明必要变化。"
    if head == "anomaly_help":
        return f"{_ANOMALY_REASON_TEXTS.get(rest, rest or '设备异常')}已安全停止", "本轮需要向现场人员求助。"
    if reason == "recall_review":
        return "暂存现场语音复检", "筛选暂存输入，只回应仍需处理、确实对你说的内容；忽略背景、重复和已处理输入。"
    if reason == "tool_results_ready":
        return "交互工具结果返回", "阅读刚返回的结果，完成尚未交付的回答或调度；已有结果不重复查询或受理。"
    if reason == "nav_stuck_review":
        return "导航受阻", "导航已因卡住停止。说明当前情况，根据有效画面决定重新派发还是请求协助，并告知下一步。"
    if head == "visual_frame":
        if rest.startswith("event:"):
            event = rest.partition(":")[2]
            if event == "face_appeared":
                return "出现新人物，身份未知", ""
            if event == "face_identity_candidate":
                return "人物身份候选", ""
            if event == "face_identity_confirmed":
                return "人物身份确认", ""
            if event.startswith("visual_event:"):
                event = event.partition(":")[2]
            return f"视觉事件：{event}", ""
        return ("定时画面刷新" if rest == "max_hold" else "画面变化"), ""
    if reason == "user_input":
        return "用户输入", ""
    if reason == "speech_final":
        return "收到一段现场语音", ""
    if reason == "text":
        return "用户发来文本", ""
    if reason == "manual":
        return "手动触发输入", ""
    return str(reason), ""


def _reason_label(reason: str, reminders: Any = None) -> str:
    return _reason_parts(reason, reminders)[0]


def _reason_instruction(reason: str, reminders: Any = None) -> str:
    return _reason_parts(reason, reminders)[1]


def _visual_state_text(state: Any) -> str:
    available = getattr(state, "visual_available", None)
    last_frame_ms = int(getattr(state, "last_visual_frame_at_ms", 0) or 0)
    if available is False:
        since_ms = int(getattr(state, "visual_unavailable_since_ms", 0) or 0)
        elapsed = max(0, int(time.time() * 1000) - since_ms) if since_ms else 0
        return (
            f"不可用：已连续{_duration_text(elapsed)}没有收到新画面；"
            "当前看不到现场，不得把历史画面当作当前证据"
        )
    if available is True:
        return f"正常；最近画面时间 {_clock(last_frame_ms)}"
    return "待确认；启动后尚未收到画面"


def _duration_text(duration_ms: int) -> str:
    total_seconds = max(0, duration_ms) // 1000
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return "".join(f"{value}{unit}" for value, unit in
                   ((hours, "时"), (minutes, "分"), (seconds, "秒")) if value) or "刚刚"


def _text(observation: BrainInput | None) -> str:
    return str(observation.text.value or "").strip() if observation and observation.text else ""


def interaction_query(
    source: BrainInput | None,
    reason: str,
    *,
    default_session_id: str = "default",
) -> dict[str, Any]:
    """The memory/view query for one arrival — shared by the gate-time
    prefetch and the turn's own context build so both stay identical."""

    return {
        "query": _text(source) or "当前环境、未完成承诺和今日事项",
        "prefer_cached": bool(source is not None and source.trigger == "frame"
                              and source.metadata.get("person_events") and not review_data(source)),
        "input_id": source.input_id if source is not None else "",
        "session_id": (
            source.session_id if source is not None else str(default_session_id or "default")
        ),
        "now_ms": source.timestamp_ms if source is not None else 0,
        "trigger": {
            "kind": source.trigger if source is not None else "manual",
            "reason": reason,
            "ts_ms": source.timestamp_ms if source is not None else 0,
        },
    }


def _source_refs(source: BrainInput | None) -> frozenset[str]:
    refs: set[str] = set()
    if source is None:
        return frozenset()
    if source.text is not None and source.text.id:
        refs.add(source.text.id)
    if source.input_id:
        refs.add(source.input_id)
    return frozenset(refs)


def _clock(timestamp_ms: Any) -> str:
    value = int(timestamp_ms or 0)
    if value <= 0:
        return "--:--:--"
    return frame_clock(value)


def _truncate(text: Any, limit: int = _TIMELINE_TEXT_LIMIT) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _frame(observation: BrainInput | None) -> VisualFrameInput | None:
    if observation is None or observation.image is None or not isinstance(observation.image.value, dict):
        return None
    try:
        return VisualFrameInput.model_validate(observation.image.value)
    except Exception:
        return None


def _frame_change_reason(observation: BrainInput | None) -> str:
    if observation is None:
        return ""
    value = observation.metadata.get("frame_change_reason")
    if not value and observation.image is not None:
        value = observation.image.metadata.get("frame_change_reason")
    return str(value or "").strip()


def _context_reason(source: BrainInput | None, reason: str) -> str:
    if (reason == "user_input" and source is not None and source.trigger == "speech_final"
            and source.metadata.get("scheduling_type") != "priority_speech"):
        return "speech_final"
    if reason != "visual_frame":
        return reason
    if _frame_change_reason(source) == "max_hold_elapsed":
        return "visual_frame:max_hold"
    return "visual_frame:change"


def _reminder_context_reason(reason: str, state: Any) -> str:
    if not reason.startswith("reminder_review:") or state is None:
        return reason
    occurrence_id = reason.partition(":")[2]
    occurrence = next((row for row in getattr(state, "occurrences", ()) if row.id == occurrence_id), None)
    if occurrence is None:
        return reason
    reminder = next((row for row in getattr(state, "reminders", ()) if row.id == occurrence.reminder_id), None)
    if reminder is None:
        return reason
    label = "事件触发" if getattr(occurrence, "source_event_id", "") else "提醒已到期"
    evidence = ""
    if getattr(occurrence, "source_event_id", ""):
        import json
        evidence = "\n来源事件：" + json.dumps({
            "name": occurrence.source_event_name, "id": occurrence.source_event_id,
            "ref": occurrence.source_ref, "timestamp_ms": occurrence.source_timestamp_ms,
        }, ensure_ascii=False, default=str) + "（完整载荷见本轮订阅上下文）"
    return f"{label}：{reminder.text}（提醒 {reminder.id}，触发记录 {occurrence.id}）{evidence}"


def _visual_trigger_message(source: BrainInput | None) -> LLMMessage | None:
    if source is None or source.trigger != "frame" or review_data(source):
        return None
    if source.metadata.get("visual_event_text"):
        return _line_message(f"本轮视觉事件：{source.metadata['visual_event_text']}")
    events = source.metadata.get("person_events") or ()
    if not events:
        return None  # Same common decision instruction as speech and review.
    latest = {event.get("encounter_id", event.get("id")): event for event in events}
    text = "本轮人物变化：\n" + "\n".join(
        f"- [{event_time_label(int(event.get('timestamp_ms') or source.timestamp_ms or 0), milliseconds=False)}] "
        f"{person_event_fact(event)}（人物 {str(event.get('encounter_id') or '')[:8]}）"
        for event in latest.values())
    return LLMMessage(role="user", content=[{"type": "text", "text": text}])


def _frame_url(observation: BrainInput | None) -> str:
    frame = _frame(observation)
    if frame is None:
        return ""
    return frame_image(frame, variant="raw").url
