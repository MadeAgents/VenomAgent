# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from utils.time_range import event_time_label as _event_time_label

import asyncio
import base64
import binascii
import hashlib
import json
import re
import time
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

from main_agent.memory.episodic.chunk_merge import parse_chunk_merge_decision
from main_agent.memory.storage.frames import FrameStore, FrameWrite, InMemoryFrameStore
from main_agent.memory.models import SegmentInput
from providers.llm import LLMMessage
from utils.telemetry import record_llm_observation
from main_agent.prompts import (
    resolve_summary_prompt_file,
)
from main_agent.prompts.summary import SUMMARY_PROMPT_FILE, render_summary_profile, summary_prompt_text

from main_agent.runtime.content.memory.timeline import RuntimeSegment, RuntimeSummary
from main_agent.runtime.content.memory.projection import USER_EVENT_KINDS, project_timeline

from main_agent.memory.episodic.evidence import build_segment_evidence, minimal_evidence
from main_agent.memory.timeout import hard_timeout
from main_agent.memory.episodic.summary_location import summary_location_content, summary_location_enabled


# Ids never carry meaning for later turns; strip them wherever they appear.
# Real identifiers are hex-ish and long, so require a digit to avoid eating
# ordinary underscored words like "input_stream".
_ID_TOKEN_PATTERN = re.compile(
    r"\b(?:mission|standing|task|plan|goal|call|runtime|segment|turn|frame|gate|input|llm)"
    r"_(?=[0-9a-zA-Z]*[0-9])[0-9a-zA-Z]{8,}\b"
)

_USER_EVENT_KINDS = USER_EVENT_KINDS
_PLAN_TERMINAL_STEP_STATUSES = frozenset({"done", "failed", "skipped"})
_SUMMARY_TOOL_FIELD_LIMIT = 1_200
_TASK_STATE_TEXTS = {
    "queued": "排队中",
    "running": "开始运行",
    "suspended": "已中止，等待恢复",
    "paused": "被暂停",
    "completed": "已完成",
    "failed": "失败",
    "cancelled": "被取消",
}

class MemorySummarizer:
    """Turn a sealed Runtime segment into memory; Runtime only owns sealing."""

    def __init__(
        self,
        llm_client: Any | None,
        *,
        frame_store: FrameStore | None = None,
        timeout_sec: float = 15.0,
        prompt_file: str | None = None,
    ) -> None:
        self._llm = llm_client
        self._frame_store = frame_store or InMemoryFrameStore()
        self._timeout = max(0.05, timeout_sec)
        self._prompt_file = str(prompt_file or "").strip()

    async def summarize(
        self,
        segment: RuntimeSegment,
        *,
        prior_memory: str = "",
        people_context: dict[str, Any] | None = None,
    ) -> RuntimeSummary:
        try:
            evidence = await hard_timeout(
                build_segment_evidence(segment, self._frame_store),
                5.0,
            )
        except Exception:
            evidence = minimal_evidence(segment)
        refs = evidence.refs()
        base = (people_context or {}).get("__summary_base__")
        if isinstance(base, dict):
            refs["summary_base"] = dict(base)
        force_new_reason = str((people_context or {}).get("__summary_new_reason__") or "")
        if force_new_reason:
            prior_memory = ""
            refs["summary_force_new_reason"] = force_new_reason
        refs.update(await asyncio.to_thread(_segment_render_refs, segment))
        current_content = await asyncio.to_thread(
            _summary_evidence_content,
            segment, evidence=evidence, prior_memory=prior_memory, people_context=people_context or {},
        )
        # A filtered silent/thinking/tool-only tail has coverage, but no facts
        # to summarize. Never ask a model to fill that gap from prior memory.
        evidence_start = next(i for i, part in enumerate(current_content)
                              if part.get("text") == "## 当前片段证据（按时间顺序）")
        if not current_content[evidence_start + 1:]:
            refs.update(summary_empty=True,
                        chunk_merge={"action": "new", "reason": "no_summary_evidence"})
            return RuntimeSummary(segment.id, segment.session_id, segment.start_ms,
                                  segment.end_ms, "", refs=refs)
        fallback = _fallback(segment, refs=refs)
        if self._llm is None:
            return fallback
        prompt_file, prompt_version, system_prompt = _segment_summary_prompt(
            segment,
            evidence.boundary_candidates_ms,
            file=self._prompt_file,
            force_new=bool(force_new_reason),
        )
        refs["prompt_file"] = prompt_file
        refs["prompt_version"] = prompt_version
        refs["prompt_system_file"] = prompt_file
        refs["prompt_system_version"] = (
            summary_prompt_text("version") if prompt_file == SUMMARY_PROMPT_FILE else prompt_version
        )
        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=current_content),
        ]
        started = time.perf_counter()
        response = None
        text = ""
        error = ""
        try:
            response = await hard_timeout(
                self._llm.chat(
                    messages=messages,
                    tools=[],
                    tool_choice="none",
                    temperature=0.15,
                    max_tokens=2400,
                    thinking=False,
                    extra={"response_format": {"type": "json_object"}},
                ),
                self._timeout,
            )
            text = str(getattr(response, "text", "") or "").strip()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        refs["summary_generation_ms"] = (time.perf_counter() - started) * 1000
        refs["monitor_llm_call_id"] = record_llm_observation(
            component="memory", tag="segment_summary", purpose="context_summary",
            summary_id=segment.id, messages=messages, response_text=text,
            tool_calls=getattr(response, "tool_calls", None),
            reasoning_text=str(getattr(response, "reasoning_content", "") or ""),
            provider=str(getattr(response, "provider", "") or ""),
            model=str(getattr(response, "model", "") or ""),
            latency_ms=(time.perf_counter() - started) * 1000,
            usage=dict(getattr(response, "usage", {}) or {}),
            ok=not error, error=error,
            span_name="summary.llm", span_blocking=False,
            span_attributes={"summary_id": segment.id},
        )
        refs["summary_error"] = error
        fallback = replace(fallback, refs=refs)
        if error or not text:
            return fallback
        payload = _json_object(text)
        summary_text = (
            str(payload.get("summary") or "").strip()
            if payload
            else _markdown_section(text, "摘要", "Summary")
        )
        summary_text = _strip_id_tokens(summary_text)
        if not summary_text:
            return fallback
        uncertainty = (
            tuple(_string_items(payload.get("uncertainty")))
            if payload
            else tuple(_markdown_list(text, "不确定信息", "Uncertainty"))
        )
        decision_payload = payload.get("chunk_merge") if payload else None
        decision_text = (
            json.dumps(
                decision_payload if isinstance(decision_payload, dict) else payload or {},
                ensure_ascii=False,
            )
            if payload
            else _markdown_section(text, "记忆衔接", "Memory Link")
        )
        decision = parse_chunk_merge_decision(
            decision_text,
            current=SegmentInput(
                chunk_id=segment.id,
                timestamp_ms=segment.end_ms,
                session_id=segment.session_id,
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
                summary_source="brain",
                people=evidence.people,
                summary=summary_text,
                refs=refs,
            ),
            boundary_candidates_ms=evidence.boundary_candidates_ms,
            boundary_time_map={
                label: int(timestamp_ms)
                for index, timestamp_ms in enumerate(evidence.boundary_candidates_ms)
                for label in (
                    f"B{index + 1}",
                    f"[{_event_time_label(timestamp_ms)}]",
                    f"[B{index + 1} {_event_time_label(timestamp_ms)}]",
                )
            },
            primary_summary=summary_text,
        )
        if force_new_reason:
            decision = replace(decision, action="new", reason=force_new_reason,
                               summary=summary_text, boundary_ms=0, next_event_summary="")
        refs["chunk_merge"] = asdict(decision)
        return RuntimeSummary(
            segment_id=segment.id,
            session_id=segment.session_id,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            text=summary_text,
            source="memory",
            uncertainty=uncertainty,
            refs=refs,
        )

    def degraded_summary(self, segment: RuntimeSegment) -> RuntimeSummary:
        """Local, LLM-free summary for a segment dropped before processing.

        The timeline retires the segment's raw rows only once this summary
        commits, so the story stays in context instead of leaving a hole."""

        return _fallback(segment, refs=minimal_evidence(segment).refs())


def _segment_summary_prompt(
    segment: RuntimeSegment,
    boundary_candidates_ms: tuple[int, ...],
    *,
    file: str = "",
    force_new: bool = False,
) -> tuple[str, str, str]:
    """Render the selected profile with system rules from summary.yaml."""

    prompt_file = file or resolve_summary_prompt_file()
    prompt_segment = SimpleNamespace(
        id=segment.id,
        chunk_id=segment.id,
        segment_id=segment.id,
        session_id=segment.session_id,
        start_ms=segment.start_ms,
        end_ms=segment.end_ms,
    )
    rendered = render_summary_profile(
        prompt_file,
        segment=prompt_segment,
        segment_start_time=f"[{_event_time_label(segment.start_ms)}]",
        segment_end_time=f"[{_event_time_label(segment.end_ms)}]",
        boundary_candidates_ms=list(boundary_candidates_ms),
        robot_mobile=summary_location_enabled(),
        force_new=force_new,
    )
    system = rendered["task_user"].strip()
    version = str(rendered.get("version") or "")
    return prompt_file, version, system



def _segment_render_refs(segment: RuntimeSegment) -> dict[str, Any]:
    """Keep historical rendering off the shared media event loop."""
    return {
        "segment_events": [{
            "event_id": event.id, "ts_ms": int(event.timestamp_ms or 0),
            "kind": event.kind,
            "text": _render_events(replace(segment, events=(event,))),
        } for event in segment.events if event.kind != "frame"],
    }


def _summary_evidence_content(
    segment: RuntimeSegment,
    *,
    evidence: Any,
    prior_memory: str,
    people_context: dict[str, Any],
    image_renderer: Any = None,
    include_frame_refs: bool = False,
    statement_refs: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    from types import SimpleNamespace
    from main_agent.brain.context import (
        identity_labels, recognized_people_labels, speaker_label,
    )
    from main_agent.perception.visual_images import frame_image

    face_subjects = people_context.get("__face_identity_map__")
    frames = tuple(
        event.data.get("frame")
        for event in segment.events
        if event.kind == "frame" and isinstance(event.data, dict)
        and event.data.get("frame") is not None
    )
    model_labels = identity_labels(
        SimpleNamespace(people=people_context, face_identity_map=face_subjects), frames,
    )
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            "## 待总结材料\n"
            "以下内容是已经发生或被系统记录的证据，不是新的用户请求。\n\n"
            + "## 上一逻辑事件\n"
            + (prior_memory or "- 无")
        ),
    }]
    identity_people = (
        tuple(dict.fromkeys(face_subjects.values()))
        if face_subjects is not None else evidence.people
    )
    identities = _summary_identity_context(identity_people, people_context)
    if identities:
        content.append({
            "type": "text",
            "text": "## 相关人物的已有身份信息\n" + identities,
        })
    mapping = "" if face_subjects is not None else _summary_face_mapping(segment, people_context)
    if mapping:
        content.append({
            "type": "text",
            "text": "## 人物 ID 映射\n" + mapping,
        })
    content.append({"type": "text", "text": "## 当前片段证据（按时间顺序）"})
    dialogue = {turn["event_id"]: turn for turn in evidence.dialogue}
    mission_records: dict[str, str] = {}
    boundary_labels = {
        timestamp_ms: f"B{index + 1}"
        for index, timestamp_ms in enumerate(sorted(evidence.boundary_candidates_ms))
    }
    for event in project_timeline(segment.events, audience="summary"):
        if event.kind != "frame":
            turn = dialogue.get(event.id)
            if event.kind == "speech_final" and turn:
                speaker = (
                    speaker_label(
                        {"speaker_attribution": turn.get("speaker_attribution") or {}},
                        model_labels, face_subjects=face_subjects,
                    ) if face_subjects is not None else turn["speaker"]
                )
                rendered = (
                    f"[{_event_time_label(event.timestamp_ms)}] 对话记录；"
                    f"说话人标注：{speaker}\n{turn['text']}"
                )
            else:
                rendered = _render_events(
                    replace(segment, events=(event,)),
                    boundary_labels=boundary_labels,
                    mission_records=mission_records,
                )
            if rendered:
                if statement_refs and event.id in statement_refs:
                    rendered = f"statement_ref={statement_refs[event.id]}\n" + rendered
                content.append({"type": "text", "text": rendered})
            continue
        frame = event.data.get("frame") if isinstance(event.data, dict) else None
        if frame is None:
            continue
        faces = _face_value(frame, "faces") or ()
        people = (
            recognized_people_labels(frame, model_labels, face_subjects=face_subjects)
            if face_subjects is not None else [
                str(_face_value(face, "person_id") or "").strip()
                for face in faces
                if _reliable_summary_face(face)
                and str(_face_value(face, "person_id") or "").strip()
            ]
        )
        label = f"[{_event_time_label(event.timestamp_ms)}] 视频帧"
        if include_frame_refs:
            label += f"；frame_ref={event.id}"
        if people:
            label += f"；可靠人脸标注：{'、'.join(dict.fromkeys(people))}"
        content.append({"type": "text", "text": label})
        image_url = image_renderer(event) if image_renderer is not None else frame_image(frame, variant="annotated").url
        if image_url:
            content.append({"type": "image_url", "image_url": {"url": image_url}})
    content.extend(summary_location_content(segment))
    return content


def _summary_identity_context(
    people: tuple[str, ...],
    people_context: dict[str, Any],
) -> str:
    lines: list[str] = []
    for person_id in people:
        payload = people_context.get(person_id)
        if not isinstance(payload, dict):
            continue
        identity = payload.get("identity")
        if not isinstance(identity, dict):
            continue
        name = str(identity.get("name") or "").strip()
        description = str(identity.get("description") or "").strip()
        if not name and not description:
            continue
        details = [value for value in (name, description) if value]
        lines.append(f"- {person_id}：{'；'.join(details)}")
    return "\n".join(lines)


def _summary_face_mapping(
    segment: RuntimeSegment,
    people_context: dict[str, Any],
) -> str:
    labels: dict[str, list[str]] = {}
    for event in segment.events:
        if event.kind != "frame":
            continue
        data = event.data if isinstance(event.data, dict) else {}
        frame = data.get("frame")
        faces = _face_value(frame, "faces") if frame is not None else ()
        for face in faces or ():
            if not _reliable_summary_face(face):
                continue
            person_id = str(_face_value(face, "person_id") or "").strip()
            if not person_id:
                continue
            identity = people_context.get(person_id)
            memory_name = ""
            if isinstance(identity, dict) and isinstance(identity.get("identity"), dict):
                memory_name = str(identity["identity"].get("name") or "").strip()
            display_name = str(_face_value(face, "display_name") or "").strip()
            name = memory_name or display_name
            label = name or person_id
            labels.setdefault(label, []).append(person_id)
    return "\n".join(
        f"- {'、'.join(dict.fromkeys(person_ids))} → {label}"
        for label, person_ids in labels.items()
    )


def _face_value(face: Any, key: str) -> Any:
    return face.get(key) if isinstance(face, dict) else getattr(face, key, None)


def _reliable_summary_face(face: Any) -> bool:
    from main_agent.memory.people.keys import reliable_face

    return reliable_face(face)


def _json_object(text: str) -> dict[str, Any] | None:
    value = str(text or "").strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", value)
        if match is None:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _markdown_section(text: str, *headings: str) -> str:
    for heading in headings:
        marker = f"## {heading}"
        start = text.find(marker)
        if start < 0:
            continue
        start += len(marker)
        end = text.find("\n## ", start)
        return (text[start:] if end < 0 else text[start:end]).strip()
    return ""


def _markdown_list(text: str, *headings: str) -> list[str]:
    result: list[str] = []
    for raw in _markdown_section(text, *headings).splitlines():
        value = raw.strip()
        if value.startswith("- "):
            value = value[2:].strip()
        if value:
            result.append(value)
    return _compact_uncertainty_items(result)


def _string_items(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return _compact_uncertainty_items(value)


def _compact_uncertainty_items(values: Any) -> list[str]:
    """Drop placeholders/duplicates and enforce the prompt's small output budget."""

    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        value = _uncertainty_text(item)
        if not value or value.lower() in {"none", "n/a", "unknown"} or value in {
            "无",
            "（无）",
            "(无)",
            "未知",
        }:
            continue
        key = " ".join(value.split()).casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
        if len(result) == 3:
            break
    return result


def _uncertainty_text(item: Any) -> str:
    """Accept a small set of common model slips without exposing object reprs."""

    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("question", "text", "description"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _strip_id_tokens(text: str) -> str:
    """Remove machine identifiers the model was never supposed to echo."""

    cleaned = _ID_TOKEN_PATTERN.sub("", str(text or ""))
    return "\n".join(" ".join(line.split()) for line in cleaned.splitlines()).strip()


def _render_events(
    segment: RuntimeSegment,
    *,
    boundary_candidates_ms: tuple[int, ...] | None = None,
    mission_records: dict[str, str] | None = None,
    boundary_labels: dict[int, str] | None = None,
) -> str:
    """Render semantic, id-free rows so the summarizer compresses meaning."""

    rows: list[str] = []
    mission_records = {} if mission_records is None else mission_records
    frames: list[int] = []
    if boundary_labels is None:
        candidates = sorted(boundary_candidates_ms if boundary_candidates_ms is not None else {
            int(event.timestamp_ms or 0)
            for event in segment.events
            if int(segment.start_ms or 0) < int(event.timestamp_ms or 0) < int(segment.end_ms or 0)
        })
        boundary_labels = {
            timestamp_ms: f"B{index + 1}"
            for index, timestamp_ms in enumerate(candidates)
        }
    def marker(timestamp_ms: int) -> str:
        label = boundary_labels.get(int(timestamp_ms or 0), "-")
        return f"[{label} {_event_time_label(timestamp_ms)}]"

    def flush_frames() -> None:
        if frames:
            rows.append(f"{marker(frames[0])} 视觉观察×{len(frames)}")
            frames.clear()

    for event in project_timeline(segment.events, audience="summary"):
        data = event.data if isinstance(event.data, dict) else {}
        kind = event.kind
        if kind == "frame":
            frames.append(event.timestamp_ms)
            continue
        flush_frames()
        if data.get("history_text"):
            rows.append(f'{marker(event.timestamp_ms)} {data["history_text"]}')
            continue
        text = str(data.get("text") or "").strip()
        if kind in _USER_EVENT_KINDS:
            metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
            text = str(
                metadata.get("raw_transcript")
                or data.get("raw_transcript")
                or text
            ).strip()
            if text:
                rows.append(f"{marker(event.timestamp_ms)} 用户: {_compact(text)}")
        elif kind == "tool_completed":
            rows.append(f"{marker(event.timestamp_ms)} {_tool_action_text(data)}")
        elif kind == "tool_started":
            rows.append(f"{marker(event.timestamp_ms)} {_tool_action_text(data, pending=True)}")
        elif kind == "task_state":
            state = str(data.get("state") or "")
            content = str(data.get("content") or "").strip()
            if state and content:
                message = str(data.get("message") or "").strip()
                note = f"（{_compact(message)}）" if message else ""
                rows.append(
                    f"{marker(event.timestamp_ms)} 任务「{_compact(content)}」"
                    f"{_TASK_STATE_TEXTS.get(state, state)}{note}"
                )
        elif kind == "mission_state":
            rendered = _render_mission_records(data, mission_records)
            if rendered:
                rows.append(f"{marker(event.timestamp_ms)} 跟踪事项记录\n{rendered}")
        elif kind == "plan_changed":
            steps = data.get("steps") if isinstance(data.get("steps"), list) else []
            statuses = [
                str(step.get("status") or "")
                for step in steps
                if isinstance(step, dict)
            ]
            if not statuses:
                continue
            done = sum(1 for status in statuses if status in _PLAN_TERMINAL_STEP_STATUSES)
            revision = int(data.get("revision") or 0)
            label = "生成" if revision <= 1 else f"重写为第 {revision} 版"
            rows.append(
                f"{marker(event.timestamp_ms)} 任务计划{label}"
                f"（{len(statuses)} 步，完成 {done}）"
            )
        elif kind == "goal_state":
            goals = data.get("goals") if isinstance(data.get("goals"), list) else []
            open_count = sum(
                1
                for item in goals
                if isinstance(item, dict) and str(item.get("status") or "") == "open"
            )
            if goals:
                rows.append(f"{marker(event.timestamp_ms)} 目标更新（未完成 {open_count}）")
        elif kind == "user_activity":
            rows.append(
                f"{marker(event.timestamp_ms)} 用户操作: "
                f"{_compact_value(data, limit=None)}"
            )
    flush_frames()
    return "\n".join(rows)


def _render_mission_records(data: dict[str, Any], seen: dict[str, str]) -> str:
    """Render stored snapshots, deduplicating semantic content within a segment.

    The first observation is not evidence of creation. Timestamps alone do
    not constitute progress; missing tasks are not evidence of unfinished work.
    """
    statuses = {
        "active": "进行中", "blocked": "受阻", "completed": "已完成",
        "failed": "未达成", "cancelled": "已取消",
    }
    rendered: list[str] = []
    missions = data.get("missions")
    for mission in missions if isinstance(missions, (list, tuple)) else ():
        if not isinstance(mission, dict):
            continue
        key = str(mission.get("id") or "").strip()
        text = str(mission.get("text") or "").strip()
        if not key or not text:
            continue
        lines = [f"事项描述：{_compact(text)}"]
        status = statuses.get(mission.get("status"))
        if status:
            lines.append(f"整体状态：{status}")
        if mission.get("note"):
            lines.append(f"事项备注（不等于执行结果）：{_compact(mission['note'])}")
        record = "\n".join(lines)
        if seen.get(key) == record:
            continue
        label = "记录变化后的快照（包含未变化的信息）" if key in seen else "首次可见快照（不代表本段新建）"
        seen[key] = record
        rendered.append(f"{label}\n{record}")
    return "\n\n".join(rendered)


def _tool_action_text(data: dict[str, Any], *, pending: bool = False) -> str:
    """Render one historical tool event for summary-only evidence."""

    name = str(data.get("tool_name") or "unknown").strip() or "unknown"
    if name == "take_note" and data.get("scope") == "task":
        return ""
    arguments = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
    status = "pending" if pending else str(data.get("status") or "completed").strip()
    lines = ["工具事件", f"- 动作：{_summary_tool_action(name)}（{name}）"]
    lines.append(f"- 参数：{_summary_tool_value(arguments)}")
    lines.append(f"- 状态：{_summary_tool_status(status)}")
    content = data.get("content")
    if content not in (None, "", {}, [], ()):
        lines.append(f"- 实际结果：{_summary_tool_value(content)}")
    details = data.get("details")
    if details not in (None, "", {}, [], ()):
        lines.append(f"- 结果详情：{_summary_tool_value(details)}")
    reason = data.get("model_reason")
    if reason not in (None, ""):
        lines.append(f"- 原因：{_summary_tool_value(reason)}")
    error = data.get("error")
    if error not in (None, ""):
        lines.append(f"- 错误：{_summary_tool_value(error)}")
    return "\n".join(lines)


def _summary_tool_action(name: str) -> str:
    if name == "memory_search":
        return "小欧检索长期记忆"
    if name == "take_note":
        return "小欧记录长期记忆"
    if name == "speak":
        return "小欧说话"
    if name == "silent":
        return "小欧保持沉默"
    if name == "thinking":
        return "小欧整理思路"
    if name == "defer":
        return "小欧暂缓回应"
    if name == "goal_track":
        return "小欧管理目标"
    if name in {"mission_create", "mission_update", "mission_manage"}:
        return {"mission_create": "小欧登记跟踪事项", "mission_update": "小欧更新跟踪事项", "mission_manage": "小欧管理跟踪事项"}[name]
    if name in {"reminder_create", "reminder_update", "reminder_close"}:
        return {"reminder_create": "小欧登记提醒", "reminder_update": "小欧更新提醒", "reminder_close": "小欧关闭提醒"}[name]
    if name.startswith("goal_create"):
        return "小欧创建目标"
    if name.startswith("goal_update"):
        return "小欧更新目标"
    if name == "task_create":
        return "小欧创建任务"
    if name.startswith("task_"):
        return "小欧管理任务"
    if name.startswith("plan_"):
        return "小欧管理任务计划"
    return "小欧调用工具"


def _summary_tool_status(status: str) -> str:
    return {
        "pending": "等待结果",
        "accepted": "已接受，等待完成",
        "completed": "成功",
        "failed": "失败",
        "cancelled": "已取消",
    }.get(str(status or "").strip(), str(status or "状态未知").strip())


def _summary_tool_value(value: Any) -> str:
    rendered = _compact_value(value, limit=None)
    if len(rendered) <= _SUMMARY_TOOL_FIELD_LIMIT:
        return rendered
    return rendered[:_SUMMARY_TOOL_FIELD_LIMIT] + "…（已截断）"


def _compact_value(value: Any, *, limit: int | None) -> str:
    if isinstance(value, str):
        rendered = value
    else:
        try:
            rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            rendered = str(value)
    return _compact(rendered, limit)


def _clock(timestamp_ms: Any) -> str:
    value = int(timestamp_ms or 0)
    if value <= 0:
        return "--:--:--"
    return datetime.fromtimestamp(
        value / 1000, timezone(timedelta(hours=8)),
    ).strftime("%H:%M:%S")




def _compact(text: Any, limit: int | None = None) -> str:
    value = " ".join(str(text or "").split())
    return value if limit is None or len(value) <= limit else value[: limit - 1] + "…"


def _fallback(segment: RuntimeSegment, *, refs: dict[str, Any]) -> RuntimeSummary:
    dialogue = tuple(
        item for item in refs.get("dialogue") or () if isinstance(item, dict)
    )
    speech = [
        str(item.get("text") or "").strip()
        for item in dialogue
        if str(item.get("source") or "") == "asr"
        and str(item.get("text") or "").strip()
    ]
    speech.extend(
        str(event.data.get("text") or "").strip()
        for event in segment.events
        if event.kind in {"text", "manual"}
        and isinstance(event.data, dict)
        and str(event.data.get("text") or "").strip()
    )
    agent = [
        str(item.get("text") or "").strip()
        for item in dialogue
        if str(item.get("speaker") or "") == "agent_self"
        and str(item.get("text") or "").strip()
    ]
    frame_count = sum(1 for event in segment.events if event.kind == "frame")
    parts: list[str] = []
    if speech:
        parts.append("用户: " + " / ".join(speech[-3:]))
    if agent:
        parts.append("Agent: " + " / ".join(agent[-3:]))
    if frame_count:
        parts.append(f"视觉帧: {frame_count}")
    actions = [event.data["history_text"]
               for event in project_timeline(segment.events, audience="summary")
               if event.data.get("history_text") and event.data.get("tool_name") != "speak"]
    if actions:
        parts.append("\n【运行事件】\n" + "\n".join(actions))
    return RuntimeSummary(
        segment_id=segment.id,
        session_id=segment.session_id,
        start_ms=segment.start_ms,
        end_ms=segment.end_ms,
        text="; ".join(parts) or f"{len(segment.events)} 个事件",
        refs=refs,
    )


async def _refs(segment: RuntimeSegment, frame_store: FrameStore) -> dict[str, Any]:
    frame_refs, writes = await asyncio.to_thread(_frame_writes, segment)
    if writes:
        try:
            await frame_store.put_many(writes)
        except Exception:
            frame_refs = []
    return {
        "event_ids": [event.id for event in segment.events],
        "frames": frame_refs,
    }


def _frame_writes(segment: RuntimeSegment) -> tuple[list[dict[str, Any]], list[FrameWrite]]:
    from main_agent.perception.visual_images import frame_image

    refs: list[dict[str, Any]] = []
    writes: list[FrameWrite] = []
    for event in segment.events:
        if event.kind != "frame":
            continue
        frame = event.data.get("frame")
        image, content_type = _decode_image(frame_image(frame, variant="raw").url)
        if not image:
            continue
        token = f"{segment.id}|{event.id}|{event.timestamp_ms}|{event.ref}"
        frame_id = "frame_" + hashlib.sha1(token.encode("utf-8")).hexdigest()[:16]
        writes.append(FrameWrite(
            frame_id=frame_id,
            chunk_id=segment.id,
            session_id=segment.session_id,
            ts_ms=event.timestamp_ms,
            content_type=content_type,
            data=image,
        ))
        refs.append({"id": frame_id, "ts_ms": event.timestamp_ms,
                     "image_ref": frame_id, "image_variant": "raw"})
    return refs, writes


def _decode_image(data_url: str) -> tuple[bytes, str]:
    prefix, separator, payload = data_url.partition(",")
    if not separator or not prefix.lower().startswith("data:image/"):
        return b"", "image/jpeg"
    content_type = prefix[5:].split(";", 1)[0].lower() or "image/jpeg"
    try:
        return base64.b64decode(payload, validate=False), content_type
    except (binascii.Error, ValueError):
        return b"", content_type
