# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Read-only timeline policy shared by model contexts and memory evidence.

RuntimeTimeline owns retention and persistence. This module only selects events;
consumer renderers retain their native message/image/text formats. Audit keeps
the original events, including deliberation and silent tool activity.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from main_agent.runtime.content.memory.timeline import RuntimeEvent
from main_agent.runtime.content.memory.narrative import historical_events

TimelineAudience = Literal["interaction", "summary", "dialogue", "audit"]
USER_EVENT_KINDS = frozenset({"speech_final", "text", "manual"})
_INTERNAL_TOOLS = frozenset({"silent"})
_TRANSPORT_EVENTS = frozenset({"audio", "speech_start", "speech_partial", "speech_stopped", "speech_aborted"})


def _call_key(event: RuntimeEvent) -> tuple[str, str, str]:
    return (
        event.session_id,
        str(event.data.get("scope") or ""),
        str(event.ref or event.data.get("call_id") or ""),
    )


def project_timeline(
    events: Iterable[RuntimeEvent], *, audience: TimelineAudience,
) -> tuple[RuntimeEvent, ...]:
    """Select a stable, time-ordered projection without mutating raw evidence.

    Call matching and deduplication are session-aware. Failed speak calls remain
    summary evidence but cannot become dialogue. Bare model text is never proof
    of speech, even when its tool event lives in a different physical segment.
    """
    if audience not in {"interaction", "summary", "dialogue", "audit"}:
        raise ValueError(f"Unknown timeline audience: {audience}")
    ordered = sorted(events, key=lambda event: event.timestamp_ms)
    if audience == "audit":
        return tuple(ordered)
    # Match against raw results: lifecycle projection can merge a successful
    # tool return into its state event, but its request is no longer pending.
    completed = {
        _call_key(event) for event in ordered
        if event.kind == "tool_completed" and _call_key(event)[2]
    }
    if audience in {"interaction", "summary"}:
        ordered = list(historical_events(ordered, include_task_lifecycle=audience == "interaction"))
    seen: set[tuple[str, str]] = set()
    selected: list[RuntimeEvent] = []
    for event in ordered:
        key = (event.session_id, event.id)
        if key in seen:
            continue
        seen.add(key)
        kind, data = event.kind, event.data
        if audience == "interaction" and kind in _TRANSPORT_EVENTS:
            continue
        tool = str(data.get("tool_name") or "")
        if kind == "brain_text":
            continue
        if kind in {"tool_started", "tool_completed"} and tool in _INTERNAL_TOOLS:
            continue
        if kind in {"tool_started", "tool_completed"} and tool == "thinking" and audience != "interaction":
            continue
        if audience == "dialogue":
            if kind not in USER_EVENT_KINDS and not (
                kind == "tool_completed" and tool == "speak"
                and str(data.get("status") or "completed") == "completed"
            ):
                continue
        elif kind == "frame" and data.get("decision_eligible") is False:
            continue
        elif audience == "interaction":
            if kind == "tool_started" and _call_key(event) in completed:
                continue
        elif kind == "tool_started" and _call_key(event) in completed:
            continue
        selected.append(event)
    return tuple(selected)


def bounded_interaction_history(
    events: Iterable[RuntimeEvent], frame_events: Iterable[RuntimeEvent], *,
    max_events: int = 80, max_images: int = 60,
) -> tuple[tuple[RuntimeEvent, ...], tuple[RuntimeEvent, ...]]:
    """Apply budgets after filtering, retaining contiguous tool rounds whole."""
    lane = project_timeline(frame_events, audience="interaction")
    lane = tuple(event for event in lane if event.kind == "frame")
    lane = lane[-max_images:] if max_images > 0 else ()
    selected_frames = {(event.session_id, event.id) for event in lane}
    ordered = project_timeline((*events, *lane), audience="interaction")
    units: list[list[RuntimeEvent]] = []
    for event in ordered:
        if event.kind == "frame" and (event.session_id, event.id) not in selected_frames:
            continue
        turn = str(event.data.get("turn_id") or "")
        if (event.kind == "tool_completed" and turn and units
                and units[-1][-1].kind == "tool_completed"
                and units[-1][-1].session_id == event.session_id
                and units[-1][-1].data.get("turn_id") == turn):
            units[-1].append(event)
        else:
            units.append([event])
    selected: list[list[RuntimeEvent]] = []
    remaining = max(0, max_events)
    for unit in reversed(units):
        if len(unit) > remaining:
            break
        selected.append(unit)
        remaining -= len(unit)
    bounded = tuple(event for unit in reversed(selected) for event in unit)
    visible = {(event.session_id, event.id) for event in bounded}
    return bounded, tuple(event for event in lane if (event.session_id, event.id) in visible)
