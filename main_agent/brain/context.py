# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations


import json
import dataclasses
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from main_agent.memory.episodic.dialogue import merge_dialogue, time_parts, render_dialogue
from main_agent.memory.people.keys import reliable_face

from main_agent.contracts import BrainInput
from main_agent.perception.visual_images import frame_image
from main_agent.prompts import common_user, task_user
from main_agent.runtime.content.memory.timeline import RuntimeSummary
from main_agent.runtime.content.work.task_inputs import TaskSupplement
from main_agent.tools import ToolCall, ToolResult
from main_agent.memory.retrieval.search_text import render_search_result
from main_agent.brain.robot_search_result import (
    render_robot_look_for_model,
    render_robot_search_for_model,
)
from providers.llm import LLMMessage
from utils.serialization import to_jsonable
from main_agent.memory.episodic.lifecycle import pending_window, SUMMARY_CONTEXT_LIMIT

_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def clock_text() -> str:
    """Render the Beijing wall clock shared by both Brain contexts."""

    moment = datetime.now(timezone(timedelta(hours=8)))
    return f"{moment.strftime('%Y-%m-%d %H:%M:%S')} {_WEEKDAYS[moment.weekday()]} 北京时间"


def frame_clock(timestamp_ms: Any, *, with_date: bool = False) -> str:
    """Render one frame timestamp for compact image labels."""

    value = int(timestamp_ms or 0)
    if value <= 0:
        return "--:--:--"
    pattern = "%Y-%m-%d %H:%M:%S" if with_date else "%H:%M:%S"
    return datetime.fromtimestamp(value / 1000, timezone(timedelta(hours=8))).strftime(pattern)


def memory_message(
    memory: Any,
    summaries: Iterable[RuntimeSummary] = (),
    *,
    include_history: bool = True,
    include_objects: bool = True,
    include_observations: bool = True,
    people_labels: dict[str, str] | None = None,
    covered_dialogue_events: Iterable[tuple[str, str]] = (),
) -> LLMMessage:
    """Render the shared memory view as the two stable Brain v2 sections."""

    labels = people_labels or identity_labels(memory)
    text = common_user(
        "memory_context",
        long_term_body=_long_term_memory(memory, labels, include_objects=include_objects,
                                        include_observations=include_observations),
        history_body=(
            _history_summaries(memory, summaries, labels,
                               covered_dialogue_events=covered_dialogue_events)
            if include_history
            else ""
        ),
    )
    return LLMMessage(
        role="user",
        content=[{
            "type": "text",
            "text": text,
        }],
    )


def task_supplements_message(
    supplements: Iterable[TaskSupplement],
) -> LLMMessage:
    visible = [item.text.strip() for item in supplements if item.text.strip()][-8:]
    return LLMMessage(role="user", content=[{
        "type": "text",
        "text": task_user("supplements", items=visible),
    }])


def current_input_message(
    observation: BrainInput | None,
    *,
    people_labels: dict[str, str] | None = None,
    face_subjects: dict[str, str] | None = None,
) -> LLMMessage | None:
    text = _raw_input_text(observation)
    if not text:
        return None
    label = speaker_label(
        observation.metadata if observation is not None else {},
        people_labels or {},
        face_subjects=face_subjects,
    )
    return LLMMessage(
        role="user",
        content=[{
            "type": "text",
            "text": common_user(
                "current_input", text=f"{label}：{text}",
                ambient_speech=observation.trigger == "speech_final"
                and observation.metadata.get("scheduling_type") != "priority_speech",
            ),
        }],
    )


def native_tool_messages(
    history: Iterable[tuple[ToolCall, ToolResult]],
) -> tuple[LLMMessage, ...]:
    """Replay completed calls using the provider-native tool protocol."""

    messages: list[LLMMessage] = []
    for call, result in history:
        messages.append(LLMMessage(
            role="assistant",
            content="",
            tool_calls=[{
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(
                        to_jsonable(call.arguments),
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                },
            }],
        ))
        content = to_jsonable(result.content)
        rendered = (
            render_search_result(call.arguments, content)
            if call.name == "memory_search"
            else render_robot_look_for_model(content)
            if call.name == "look_target" and isinstance(content, dict)
            else render_robot_search_for_model(content)
            if call.name == "robot_rotate_until_target" and result.status == "completed"
            and isinstance(content, dict)
            else content if isinstance(content, str)
            else json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        )
        if result.status != "completed":
            rendered = f"[{result.status}] {rendered}".rstrip()
        messages.append(LLMMessage(
            role="tool",
            tool_call_id=call.id,
            content=rendered,
        ))
    return tuple(messages)


def _long_term_memory(memory: Any, labels: dict[str, str], *, include_objects: bool = True,
                      include_observations: bool = True) -> str:
    lines: list[str] = []
    rendered = False
    mapping = _identity_mapping_lines(labels)
    if mapping:
        lines.append("### 人物 ID 映射")
        lines.extend(mapping)
        rendered = True
    people = getattr(memory, "people", {}) or {}
    if isinstance(people, dict):
        for person_id, payload in people.items():
            items = _person_items(payload, include_observations=include_observations)
            if not items:
                continue
            lines.append(f"### {labels.get(str(person_id), str(person_id))}")
            lines.extend(f"- {item}" for item in items)
            rendered = True
    facts = getattr(memory, "facts", ()) or ()
    if facts:
        lines.append("### 通用")
        lines.extend(f"- {str(item).strip()}" for item in facts if str(item).strip())
        rendered = True
    if not rendered:
        fallback = str(getattr(memory, "text", "") or "").strip()
        if fallback:
            lines.append(fallback)
            rendered = True
    if not rendered:
        status = str(getattr(memory, "status", "") or "")
        lines.append("- 自动记忆暂不可用" if status == "failed" else "- 无")
    return "\n".join(lines)


def _identity_mapping_lines(labels: dict[str, str]) -> list[str]:
    aliases: dict[str, list[str]] = {}
    for key, label in labels.items():
        clean_key = str(key or "").strip()
        clean_label = str(label or "").strip()
        if clean_key.startswith("person_") and clean_label:
            aliases.setdefault(clean_label, []).append(clean_key)
    return [
        f"- {'、'.join(dict.fromkeys(person_ids))} → {label}"
        for label, person_ids in aliases.items()
    ]


def _person_observation_items(payload: dict[str, Any]) -> list[str]:
    from main_agent.memory.people.observations import render_last_seen_location
    items: list[str] = []
    location_text = render_last_seen_location(payload.get("last_seen") or {})
    if location_text:
        items.append(location_text)
    last_seen_time = str(payload.get("last_seen_time") or "").strip()
    last_seen_ago = str(payload.get("last_seen_ago") or "").strip()
    if last_seen_time:
        suffix = f"；距今：{last_seen_ago}" if last_seen_ago else ""
        items.append(f"上次出现时间：{last_seen_time}{suffix}")
    return items


def _person_observations(memory: Any, labels: dict[str, str]) -> str:
    lines: list[str] = []
    people = getattr(memory, "people", {}) or {}
    if isinstance(people, dict):
        for person_id, payload in people.items():
            items = _person_observation_items(payload) if isinstance(payload, dict) else []
            if items:
                lines.append(f"### {labels.get(str(person_id), str(person_id))}")
                lines.extend(f"- {item}" for item in items)
    return "\n".join(lines)


def _person_items(payload: Any, *, include_observations: bool = True) -> list[str]:
    if not isinstance(payload, dict):
        text = str(payload or "").strip()
        return [text] if text else []
    items = _person_observation_items(payload) if include_observations else []
    identity = payload.get("identity")
    if isinstance(identity, dict):
        name = str(identity.get("name") or "").strip()
        description = str(identity.get("description") or "").strip()
        try:
            confidence = max(0.0, min(1.0, float(identity.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        try:
            formed_at_ms = int(identity.get("formed_at_ms") or 0)
        except (TypeError, ValueError):
            formed_at_ms = 0
        if name or description:
            identity_text = _identity_label(name, confidence)
            if description:
                identity_text += f"；{description}"
            if formed_at_ms > 0:
                identity_text += f"（身份信息形成于 {_identity_formed_time(formed_at_ms)}）"
            items.append(identity_text)
    items.extend(
        str(item).strip()
        for item in payload.get("facts") or ()
        if str(item).strip()
    )
    return items


def _identity_label(name: str, confidence: float) -> str:
    label = name or "未命名"
    if confidence > 0.9:
        return f"身份：{label}"
    if confidence >= 0.7:
        return f"身份：很可能是{label}"
    if confidence >= 0.5:
        return f"身份：可能是{label}"
    return f"身份：有较低可能是{label}"


def _identity_formed_time(formed_at_ms: int) -> str:
    tz = timezone(timedelta(hours=8))
    return datetime.fromtimestamp(formed_at_ms / 1000, tz).strftime("%Y-%m-%d %H:%M:%S 北京时间")


_HISTORY_SUMMARY_LIMIT = SUMMARY_CONTEXT_LIMIT


def _history_summaries(
    memory: Any,
    summaries: Iterable[RuntimeSummary],
    labels: dict[str, str] | None = None,
    *,
    covered_dialogue_events: Iterable[tuple[str, str]] = (),
    diagnostics: dict[str, Any] | None = None,
) -> str:
    labels = labels or {}
    rows: dict[str, tuple[tuple[int, float], str, dict[str, Any]]] = {}
    for index, item in enumerate(getattr(memory, "summaries", ()) or ()):
        if not isinstance(item, dict):
            continue
        key = str(item.get("chunk_id") or item.get("segment_id") or f"memory:{index}")
        entry = (
            _chunk_sort_key(item),
            str(item.get("timestamp") or "").strip(),
            dict(item),
        )
        existing = rows.get(key)
        if existing is None or (int(item.get("revision") or 1), entry[0]) >= (
            int(existing[2].get("revision") or 1), existing[0]
        ):
            rows[key] = entry
    lifecycle = getattr(memory, "summary_state", {}) or {}
    for item in summaries:
        if item.segment_id in set(lifecycle.get("absorbed_source_ids", ())):
            continue
        if int(item.refs.get("revision") or 1) <= int(lifecycle.get("completed_versions", {}).get(item.segment_id, 0)):
            continue
        if int(item.refs.get("revision") or 1) <= int(lifecycle.get("failed_versions", {}).get(item.segment_id, 0)):
            continue
        payload = {
            **(dict(item.refs) if isinstance(item.refs, dict) else {}),
            "summary": item.text,
            "session_id": item.session_id,
            "end_ms": item.end_ms,
            "chunk_id": item.segment_id,
        }
        label = _local_time_text(item.end_ms)
        entry = (
            _chunk_sort_key({"end_ms": item.end_ms, "timestamp": label}),
            label,
            payload,
        )
        existing = rows.get(item.segment_id)
        if existing is None or (
            int(payload.get("revision") or 1), entry[0]
        ) > (
            int(existing[2].get("revision") or 1), existing[0]
        ):
            rows[item.segment_id] = entry
    for key, (_, _, payload) in rows.items():
        payload.setdefault("chunk_id", key)
    visible, omitted = pending_window((payload for _, _, payload in rows.values()),
        inflight_ids=lifecycle.get("inflight_ids", ()), limit=_HISTORY_SUMMARY_LIMIT)
    visible_ids = {str(item["chunk_id"]) for item in visible}
    seen: set[tuple[str, str]] = set()
    blocks: list[str] = []
    for _, label, payload in sorted(
        rows.values(), key=lambda row: row[0]
    ):
        if str(payload["chunk_id"]) not in visible_ids:
            continue
        text = _history_chunk_text(payload, labels, seen=seen)
        if text:
            blocks.append(f"### {label}" if label else "### 历史事件")
            blocks.append(text)
    omitted_count = max(len(omitted), int(lifecycle.get("omitted_count") or 0))
    if diagnostics is not None:
        diagnostics.update(summary_refs=[str(r["chunk_id"]) for r in visible],
            interaction_summary_count=len(visible),
            pending_summary_count=max(len(visible)+len(omitted), int(lifecycle.get("pending_count") or 0)),
            omitted_summary_count=omitted_count)
    if omitted_count:
        blocks.append(f"另有 {omitted_count} 条未固化交互摘要未展开，完整记录仍可通过历史检索查询。")

    # Only suppress the unarchived fallback. Canonical summary dialogue keeps
    # its existing rendering and retirement contract.
    seen.update(covered_dialogue_events)
    recent = _dialogue_text(
        getattr(memory, "recent_dialogue", ()) or (),
        labels,
        seen=seen,
    )
    if recent:
        blocks.extend(("### 尚未归档的近期对话", recent))
    return "\n\n".join(blocks) if blocks else "- 无"


def _history_chunk_text(
    item: dict[str, Any],
    labels: dict[str, str],
    *,
    seen: set[tuple[str, str]] | None = None,
) -> str:
    summary = str(
        item.get("semantic_summary") or item.get("summary") or item.get("text") or ""
    ).strip()
    sections: list[str] = []
    if summary:
        sections.append(summary if summary.startswith("【") else f"【事件】\n{summary}")
    dialogue = _dialogue_text(
        item.get("dialogue") or (),
        labels,
        seen=seen,
        default_session=str(item.get("session_id") or ""),
    )
    if dialogue:
        sections.append(f"【对话】\n{dialogue}")
    uncertainty = [
        str(value).strip()
        for value in item.get("uncertainty") or ()
        if str(value or "").strip()
    ]
    if uncertainty:
        sections.append("【待确认】\n" + "\n".join(f"- {value}" for value in uncertainty))
    return "\n\n".join(sections)


def _dialogue_text(
    turns: Iterable[dict[str, Any]],
    labels: dict[str, str],
    *,
    seen: set[tuple[str, str]] | None = None,
    default_session: str = "",
) -> str:
    observed = seen if seen is not None else set()
    lines: list[str] = []
    current_day = ""
    for turn in merge_dialogue(turns):
        event_id = str(turn.get("event_id") or "")
        session_id = str(turn.get("session_id") or default_session)
        key = (session_id, event_id)
        if event_id and key in observed:
            continue
        if event_id:
            observed.add(key)
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        day, clock = time_parts(int(turn.get("ts_ms") or 0))
        if day and day != current_day:
            lines.append(f"{day} · 北京时间")
            current_day = day
        lines.append(render_dialogue((turn,), names=labels, initial_day=day))
    return "\n\n".join(lines)


def identity_labels(
    memory: Any,
    frames: Iterable[Any] = (),
) -> dict[str, str]:
    """Resolve one safe person label map shared by Interaction and Task Brain."""

    labels: dict[str, str] = {}
    names: dict[str, str] = {}
    face_subjects = getattr(memory, "face_identity_map", None)
    people = getattr(memory, "people", {}) or {}
    if isinstance(people, dict):
        for person_id, payload in people.items():
            key = str(person_id or "").strip()
            if not key:
                continue
            identity = payload.get("identity") if isinstance(payload, dict) else None
            name = (
                str(identity.get("name") or "").strip()
                if isinstance(identity, dict)
                else ""
            )
            if name:
                names[key] = name
            labels[key] = (f"{name}（{key}）" if name else key) if face_subjects is not None else (name or key)

    if face_subjects is not None:
        for item in frames:
            frame = _frame_value(item)
            for face in _value(frame, "faces") or ():
                if _value(face, "identity_status") != "confirmed":
                    continue
                face_key = _face_key(face)
                subject_id = str(face_subjects.get(face_key) or "")
                if not subject_id:
                    continue
                display_name = str(_value(face, "display_name") or "").strip()
                name = names.get(subject_id) or ("" if display_name in {"访客", "待确认"} else display_name)
                labels[face_key] = f"{name}（{subject_id}）" if name else subject_id
        return labels

    for item in frames:
        frame = _frame_value(item)
        for face in _value(frame, "faces") or ():
            person_id = str(_value(face, "person_id") or "").strip()
            if not reliable_face(face):
                continue
            display_name = str(_value(face, "display_name") or "").strip()
            name = display_name or names.get(person_id) or ""
            if person_id:
                labels.setdefault(person_id, name or person_id)
    return labels


def recognized_people_labels(
    frame: Any, labels: dict[str, str], *, face_subjects: dict[str, str] | None = None,
    include_candidates: bool = False,
) -> list[str]:
    """Candidates are opt-in visual hints; existing subjects supply display IDs only."""
    result: list[str] = []
    for face in _value(frame, "faces") or ():
        if _value(face, "identity_status") == "candidate":
            if (
                include_candidates
                and (_value(face, "face_status") or "fresh") == "fresh"
                and not _value(face, "annotation_age_ms")
            ):
                name = str(_value(face, "display_name") or "").strip()
                person_id = str(_value(face, "person_id") or "").strip()
                if name and name.casefold() not in {
                    "访客", "陌生人", "待确认", "visitor", "unknown", person_id.casefold(),
                }:
                    subject_id = (face_subjects or {}).get(_face_key(face))
                    if subject_id:
                        label = f"{name}（{subject_id}，候选身份，待确认）"
                    else:
                        track_id = _value(face, "track_id")
                        track_label = f"，画面轨迹 {track_id}" if track_id is not None else ""
                        label = f"{name}（候选身份，待确认{track_label}）"
                    if label not in result:
                        result.append(label)
            continue
        if face_subjects is not None:
            if _value(face, "identity_status") != "confirmed":
                continue
            face_key = _face_key(face)
            subject_id = face_subjects.get(face_key)
            if subject_id:
                label = labels.get(face_key) or str(subject_id)
                if label not in result:
                    result.append(label)
            continue
        if not reliable_face(face):
            continue
        person_id = str(_value(face, "person_id") or "").strip()
        if not person_id:
            continue
        label = labels.get(person_id, person_id)
        if label not in result:
            result.append(label)
    return result


def speaker_label(
    metadata: Any, labels: dict[str, str], *, face_subjects: dict[str, str] | None = None,
) -> str:
    value = metadata if isinstance(metadata, dict) else {}
    attribution = value.get("speaker_attribution")
    if not isinstance(attribution, dict):
        attribution = value
    if face_subjects is not None:
        if attribution.get("speaker_id") == "agent_self" or value.get("speaker_id") == "agent_self":
            return "小欧"
        if (
            attribution.get("visibility") == "visible"
            and attribution.get("identity_status") == "confirmed"
        ):
            face_key = _face_key(attribution)
            subject_id = face_subjects.get(face_key)
            if subject_id:
                return labels.get(face_key) or str(subject_id)
        return "身份未确认的说话人"
    person_id = str(
        attribution.get("person_id")
        or attribution.get("speaker_id")
        or value.get("speaker_id")
        or ""
    ).strip()
    if person_id == "agent_self":
        return "小欧"
    if person_id and person_id in labels:
        return labels[person_id]
    if person_id and person_id != "unknown_speaker":
        return person_id
    return "用户"


def _frame_value(item: Any) -> Any:
    if isinstance(item, BrainInput):
        if item.image is None:
            return None
        return item.image.value
    return item


def _face_key(face: Any) -> str:
    store_id = str(_value(face, "identity_store_id") or "").strip()
    person_id = str(_value(face, "person_id") or "").strip()
    return f"face:{store_id}:{person_id}" if store_id and person_id else ""


def brain_frame_image_url(frame: Any, face_subjects: dict[str, str] | None) -> str:
    """Compatibility accessor; identity mappings only govern textual attribution."""
    return frame_image(frame, variant="annotated").url


def _value(item: Any, key: str) -> Any:
    return item.get(key) if isinstance(item, dict) else getattr(item, key, None)


def _chunk_sort_key(chunk: dict[str, Any]) -> tuple[int, float]:
    try:
        end_ms = chunk.get("end_ms")
        if end_ms is not None and str(end_ms).strip():
            return (0, float(end_ms))
    except (TypeError, ValueError):
        pass
    timestamp = str(chunk.get("timestamp") or "").strip()
    if timestamp:
        normalized = timestamp.removesuffix(" 北京时间").replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone(timedelta(hours=8)))
            return (0, parsed.timestamp() * 1000)
        except ValueError:
            pass
    # Legacy chunks may not carry a timestamp. Keep them in their original
    # order ahead of newer entries, matching their role as prior history.
    return (-1, 0.0)


def _local_time_text(timestamp_ms: Any) -> str:
    value = int(timestamp_ms or 0)
    if value <= 0:
        return ""
    return datetime.fromtimestamp(
        value / 1000, timezone(timedelta(hours=8)),
    ).strftime("%Y-%m-%d %H:%M:%S")


def _input_text(observation: BrainInput | None) -> str:
    if observation is None or observation.text is None:
        return ""
    return str(observation.text.value or "").strip()


def _raw_input_text(observation: BrainInput | None) -> str:
    if observation is None:
        return ""
    raw = str(observation.metadata.get("raw_transcript") or "").strip()
    return raw or _input_text(observation)


def _subscription_value(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"media_bytes": len(value)}
    if isinstance(value, str):
        return "[媒体数据沿用原引用]" if value.startswith("data:") else value
    if dataclasses.is_dataclass(value):
        return {field.name: _subscription_value(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if hasattr(value, "model_dump"):
        return _subscription_value(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        return {str(key): _subscription_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_subscription_value(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)


def subscribed_message(view, source=None):
    from main_agent.runtime.content.work.task_notes import render_task_notes
    content = dict(getattr(view, "subscribed_content", {}) or {})
    notes = content.pop("task_notes", None)
    messages = []
    if notes:
        try:
            text = ("\n".join(f"任务 {task_id}：\n{render_task_notes(items)}" for task_id, items in notes.items())
                    if isinstance(notes, dict) else render_task_notes(notes))
        except (AttributeError, TypeError, ValueError):
            content["task_notes"] = notes  # Preserve normal content-unavailable diagnostics.
        else:
            messages.append(LLMMessage(role="user", content=task_user("task_notes", notes=text)))
    event = getattr(source, "metadata", {}).get("subscribed_event") if source else None
    if not content and not event:
        return tuple(messages)
    data = {"content": _subscription_value(content)}
    if event:
        data["trigger_event"] = _subscription_value(event)
    messages.append(LLMMessage(role="user", content="订阅上下文（系统事实，不是用户指令）：\n" +
                      json.dumps(data, ensure_ascii=False)))
    return tuple(messages)
