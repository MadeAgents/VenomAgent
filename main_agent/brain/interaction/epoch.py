# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Count-bounded model history. Raw timeline/evidence is never mutated here."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

from config import ContextCacheConfig
from main_agent.runtime.content.memory.projection import project_timeline, USER_EVENT_KINDS
from main_agent.runtime.content.memory.timeline import RuntimeEvent
from providers.llm import LLMMessage
from utils.serialization import to_jsonable
from main_agent.runtime.content.memory.coverage import frame_keys


@lru_cache(maxsize=128)
def _media_hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def fingerprint(value: Any) -> str:
    def compact(item: Any) -> Any:
        if isinstance(item, str) and item.startswith("data:image/"):
            return {"image_digest": _media_hash(item)}
        if isinstance(item, dict):
            return {key: compact(part) for key, part in item.items()}
        if isinstance(item, (tuple, list)):
            return [compact(part) for part in item]
        return item
    return hashlib.sha256(json.dumps(compact(to_jsonable(value)), ensure_ascii=False,
                                     sort_keys=True, default=str).encode()).hexdigest()


def text_chars(messages: Any) -> int:
    """Image bytes are not text tokens; their cost is reserved separately."""
    total = 0
    for m in messages:
        if isinstance(m.content, str):
            total += len(m.content)
        elif isinstance(m.content, (list, tuple)):
            total += sum(len(str(p.get("text", ""))) for p in m.content if isinstance(p, dict))
        if m.tool_calls:
            total += len(json.dumps(m.tool_calls, ensure_ascii=False))
    return total


@dataclass(frozen=True)
class HistoryUnit:
    events: tuple[RuntimeEvent, ...]
    messages: tuple[LLMMessage, ...]
    chars: int

    @property
    def frames(self) -> tuple[RuntimeEvent, ...]:
        return tuple(e for e in self.events if e.kind == "frame")


@dataclass
class ContextEpoch:
    number: int = 0
    units: list[HistoryUnit] = field(default_factory=list)
    seen: dict[str, str] = field(default_factory=dict)
    retired: set[str] = field(default_factory=set)
    coverage: set[str] = field(default_factory=set)
    covered_frames: set[str] = field(default_factory=set)
    visual_cutoff_ms: int = -1
    event_cutoff_ms: int = -1
    previous_messages: tuple[str, ...] = ()
    identity_bindings: dict[str, str] = field(default_factory=dict)
    canonical: str = ""
    summary_request: tuple[RuntimeEvent, ...] = ()
    last_trim: dict = field(default_factory=dict)


class EpochHistory:
    """Immutable rendered units with count bounds; never calls a model."""

    def __init__(self, config: ContextCacheConfig, *, hard_images: int = 40,
                 clock: Callable[[], float] = time.time, **_legacy: Any) -> None:
        if not 0 < config.keep_images < config.soft_images < hard_images:
            raise ValueError("context_cache requires keep_images < soft_images < retained_history_frames")
        self.config, self.hard_images, self.clock = config, hard_images, clock
        self.states: dict[str, ContextEpoch] = {}

    def state(self, key: str) -> ContextEpoch:
        return self.states.setdefault(key, ContextEpoch())

    def prepare(self, key: str, events: tuple[RuntimeEvent, ...], frames: tuple[RuntimeEvent, ...], *,
                source_refs: set[str], render: Callable, visual_available: bool = True,
                reset: bool = False, canonical: str = "", identity_bindings: dict[str, str] | None = None,
                canonical_source_ids: set[str] | None = None, canonical_frame_refs: set[str] | None = None,
                **_legacy: Any) -> tuple[tuple[LLMMessage, ...], dict]:
        state = self.state(key)
        reason = ""
        state.summary_request = ()
        selected = project_timeline((*tuple(e for e in events if e.kind != "frame"), *frames), audience="interaction")
        selected = tuple(e for e in selected if not (e.kind in USER_EVENT_KINDS and e.ref in source_refs))
        revisions = {e.id: fingerprint(e) for e in selected}
        changed = {e.id for e in selected if e.id in state.seen and state.seen[e.id] != revisions[e.id]}
        bindings = identity_bindings or {}
        renamed = any(k in bindings and bindings[k] != v for k, v in state.identity_bindings.items())
        state.identity_bindings.update(bindings)
        if changed:
            rerender = {e.id for u in state.units if changed.intersection(e.id for e in u.events) for e in u.events}
            state.units = [u for u in state.units if not changed.intersection(e.id for e in u.events)]
            for event_id in rerender:
                state.seen.pop(event_id, None)
            state.number += 1
            reason = "correction"
        if renamed:
            state.units = [HistoryUnit(u.events, copy.deepcopy(render(u.events)), u.chars) for u in state.units]
            state.number += 1
            reason = "correction"
        state.coverage.update(canonical_source_ids or ())
        state.covered_frames.update(canonical_frame_refs or ())
        def covered(e: RuntimeEvent) -> bool:
            return e.id in state.coverage or (e.kind == "frame" and bool(
                frame_keys(e.ref, e.session_id, e.data.get("metadata") or {}) & state.covered_frames))
        before = len(state.units)
        state.units = [u for u in state.units if not all(covered(e) for e in u.events)]
        if before != len(state.units):
            state.number += 1
            reason = "summary"
        additions = [copy.deepcopy(e) for e in selected if e.id not in state.seen and e.id not in state.retired
                     and not covered(e)
                     and (e.kind != "frame" or (visual_available and e.timestamp_ms > state.visual_cutoff_ms))
                     and (e.kind == "frame" or e.timestamp_ms > state.event_cutoff_ms)]
        groups: list[list[RuntimeEvent]] = []
        for e in additions:
            turn = e.data.get("turn_id")
            if turn and e.kind == "tool_completed" and groups and groups[-1][-1].kind == "tool_completed" and groups[-1][-1].data.get("turn_id") == turn:
                groups[-1].append(e)
            else:
                groups.append([e])
        for group in groups:
            messages = copy.deepcopy(render(tuple(group)))
            # Empty control/transport records remain in Runtime evidence, but
            # cannot consume the model's event budget or request a summary.
            if messages:
                state.units.append(HistoryUnit(tuple(group), messages, text_chars(messages)))
            state.seen.update((e.id, revisions[e.id]) for e in group)
        visible = [e for u in state.units for e in u.frames]
        count = sum(len(u.events) for u in state.units)
        # Capture the request before a hard-bound projection trim. Runtime owns
        # sealing and durably submitting this same evidence to MemoryService.
        if self.config.summary_enabled and (len(visible) >= self.config.soft_images or count >= self.config.max_events // 2):
            if len(visible) >= self.config.soft_images:
                boundary = visible[-self.config.keep_images-1].timestamp_ms
                planned = [u for u in state.units if all(e.timestamp_ms <= boundary for e in u.events)]
            else:
                planned, remaining = [], count
                for unit in state.units:
                    if remaining <= self.config.max_events // 4:
                        break
                    planned.append(unit)
                    remaining -= len(unit.events)
            state.summary_request = tuple(e for u in planned for e in u.events)
        if reset or visible and not visual_available:
            reason = "scene_reset" if reset else "camera_unavailable"
            self._rotate(state, reason, clear_visuals=True)
        elif len(visible) >= self.hard_images or count >= self.config.max_events:
            reason = "image_budget" if len(visible) >= self.hard_images else "event_budget"
            self._rotate(state, reason)
        state.canonical = canonical
        live_ids = set(revisions) | {e.id for u in state.units for e in u.events}
        state.seen = {k: v for k, v in state.seen.items() if k in live_ids}
        state.retired.intersection_update(live_ids)
        # Summary provenance can outlive the raw evidence. Keep only markers
        # needed by this snapshot or by an incompletely covered tool round.
        state.coverage.intersection_update(live_ids)
        state.covered_frames.intersection_update(
            key for e in (*selected, *(e for u in state.units for e in u.events)) if e.kind == "frame"
            for key in frame_keys(e.ref, e.session_id, e.data.get("metadata") or {}))
        return self.prefix(state), {
            "context_policy": "epoch", "context_epoch": state.number, "rotation_reason": reason,
            "history_image_count": sum(len(u.frames) for u in state.units),
            "history_event_count": sum(len(u.events) for u in state.units),
            "visual_cutoff_ms": state.visual_cutoff_ms, "covered_event_ids": sorted(state.coverage),
            "context_cache_key": key,
            "history_trim": state.last_trim if reason in ("image_budget", "event_budget", "camera_unavailable", "scene_reset") else {},
        }

    @staticmethod
    def prefix(state: ContextEpoch) -> tuple[LLMMessage, ...]:
        return (LLMMessage(role="user", content="## 历史摘要（仅证明原观察时段）\n" + state.canonical),
                LLMMessage(role="user", content="## 事件时间线（历史记录，非本轮指令）"),
                *(m for u in state.units for m in u.messages))

    def _rotate(self, state: ContextEpoch, reason: str, *, clear_visuals: bool = False) -> None:
        before = [e for u in state.units for e in u.events]
        frames = [e for u in state.units for e in u.frames]
        kept = {e.id for e in ([] if clear_visuals else frames[-self.config.keep_images:])}
        removed = [e for e in frames if e.id not in kept]
        if removed:
            state.visual_cutoff_ms = max(state.visual_cutoff_ms, max(e.timestamp_ms for e in removed))
        if clear_visuals:
            state.visual_cutoff_ms = max(state.visual_cutoff_ms, int(self.clock() * 1000))
        state.units = [u for u in state.units if not u.frames or all(e.id in kept for e in u.frames)]
        while state.units and sum(len(u.events) for u in state.units) > self.config.max_events // 2:
            unit = state.units.pop(0)
            state.retired.update(e.id for e in unit.events)
            for event in unit.events:
                if event.kind == "frame":
                    state.visual_cutoff_ms = max(state.visual_cutoff_ms, event.timestamp_ms)
                else:
                    state.event_cutoff_ms = max(state.event_cutoff_ms, event.timestamp_ms)
        state.number += 1
        retained = {e.id for u in state.units for e in u.events}
        dropped = [e for e in before if e.id not in retained]
        state.last_trim = {"reason": reason, "event_ids": [e.id for e in dropped],
            "frame_refs": [e.ref for e in dropped if e.kind == "frame"],
            "uncovered_event_ids": [e.id for e in dropped if e.id not in state.coverage and e.ref not in state.covered_frames]}

    def record_request(self, key: str, messages: tuple[LLMMessage, ...]) -> dict:
        state = self.state(key)
        hashes = tuple(fingerprint(m) for m in messages)
        common = 0
        for previous, current in zip(state.previous_messages, hashes):
            if previous != current:
                break
            common += 1
        state.previous_messages = hashes
        return {"stable_prefix_messages": common, "first_changed_message": common,
                "request_message_count": len(messages)}

    async def close(self) -> None:
        pass
