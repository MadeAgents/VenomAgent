# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Visual owner: shared content reads, purposeful event subscriptions and fact output."""
from __future__ import annotations

import asyncio
import time
from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import Any
from uuid import uuid4

from main_agent.contracts import BrainInput
from main_agent.perception.person_events import PERSON_EVENT_TYPES, person_event_fact
from main_agent.runtime.content.perception.observations import visual_received_at_ms
from .context import VisualContextBuilder
from .decision import VisualDecisionEngine


@dataclass(frozen=True)
class _VisualEvent:
    id: str
    session_id: str
    source_id: str
    text: str
    recorded_at: float
    focus_key: str = ""


@dataclass(frozen=True)
class _HistoryFrame:
    sample: BrainInput
    recorded_at: float
    size: int
    anchor: bool = False


def _frame_bytes(sample: BrainInput) -> int:
    # Count retained media conservatively without encoding/copying it.
    def size(value):
        if isinstance(value, (str, bytes, bytearray)):
            return len(value.encode("utf-8")) if isinstance(value, str) else len(value)
        if isinstance(value, dict):
            return sum(size(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return sum(size(item) for item in value)
        return int(getattr(value, "nbytes", 0))
    return size(sample.image.value) if sample.image is not None else 0


class VisualBrain:
    def __init__(self, client: Any, read: Any, emit: Any, observability: Any, *,
                 subscribe: Any, selected_content: Any, agent_prompt: Any = None,
                 visual_frames_per_turn: int = 3, visual_frame_max_age_ms: int = 3000,
                 event_history_limit: int = 8, event_history_ttl_sec: float = 60,
                 interval_sec: float = 1.0, focused_interval_sec: float = 0.5,
                 image_max_side: int = 384, focused_image_max_side: int = 768,
                 history_frames_per_source: int = 6, history_frames_total: int = 24,
                 history_max_bytes: int = 16777216, history_max_age_sec: float = 120) -> None:
        self.client, self._read = client, read
        self.context = VisualContextBuilder(read, selected_content, agent_prompt)
        self.decision = VisualDecisionEngine(client)
        self._emit, self._observability = emit, observability
        self._task: asyncio.Task | None = None
        self._events: deque[_VisualEvent] = deque(maxlen=max(1, int(event_history_limit)))
        self._history: list[_HistoryFrame] = []
        self._history_per_source = max(1, int(history_frames_per_source))
        self._history_total = max(1, int(history_frames_total))
        self._history_max_bytes = max(1, int(history_max_bytes))
        self._history_max_age = max(0.001, float(history_max_age_sec))
        self._counts = Counter()
        self._last_status = "idle"
        self._event_ttl = max(0.001, float(event_history_ttl_sec))
        self._frame_count = min(2, max(1, int(visual_frames_per_turn)))
        self._frame_max_age_ms = max(1, int(visual_frame_max_age_ms))
        self._next_at = 0.0
        self._closed = False
        self._interval_sec = max(0.1, float(interval_sec))
        self._focused_interval_sec = max(0.1, float(focused_interval_sec))
        self._image_max_side = max(64, int(image_max_side))
        self._focused_image_max_side = max(64, int(focused_image_max_side))
        self.event_allowed = lambda name, event: True
        self._subscriptions = [subscribe("visual.*", callback=self._visual_event)]

    def offer(self, sample: BrainInput) -> None:
        # No queue: overload must not turn into stale serial inference.
        now = time.monotonic()
        skip = ("disabled" if self._closed or self.client is None else
                "busy" if self._task and not self._task.done() else
                "rate" if now + 0.02 < self._next_at else "")
        if skip:
            self._counts["skipped_" + skip] += 1
            return
        self._next_at = now + self._interval_sec
        self._task = asyncio.create_task(self._observe(sample), name="visual-brain")

    def _visual_event(self, event) -> None:
        metadata = event.data.get("metadata") or {}
        if not self._closed and metadata.get("decision_eligible") is not False and self.event_allowed(event.kind, event):
            self._remember(event.session_id, event.ref, metadata)

    def _prune_events(self) -> None:
        now = time.monotonic()
        while self._events and now - self._events[0].recorded_at >= self._event_ttl:
            self._events.popleft()

    def _remember(self, session_id, input_id, metadata) -> None:
        self._prune_events()
        source_id = str(metadata.get("capture_source_id") or "")
        facts = [(str(event.get("id") or f"{input_id}:{index}"),
                  str(event.get("source_id") or source_id), f"人物：{person_event_fact(event)}")
                 for index, event in enumerate(metadata.get("person_events") or ())
                 if isinstance(event, dict) and event.get("type") in PERSON_EVENT_TYPES]
        if text := metadata.get("visual_event_text"):
            facts.append((str(metadata.get("visual_event_id") or input_id), source_id, f"视觉：{text}"))
        known = {(event.session_id, event.id) for event in self._events}
        for event_id, camera, text in facts:
            if (session_id, event_id) not in known:
                self._events.append(_VisualEvent(event_id, session_id, camera, text[:120],
                                                 time.monotonic(), str(metadata.get("visual_focus_key") or "")))
                known.add((session_id, event_id))

    def recent_events(self, source: BrainInput, focus_key: str | None = None) -> tuple[_VisualEvent, ...]:
        self._prune_events()
        camera = str(source.metadata.get("capture_source_id") or "")
        return tuple(event for event in self._events if event.session_id == source.session_id
                     and (not camera or not event.source_id or event.source_id == camera)
                     )

    @staticmethod
    def _source(sample):
        return sample.session_id, str(sample.metadata.get("capture_source_id") or "")

    def _prune_history(self):
        now = time.monotonic()
        self._history = [item for item in self._history if now - item.recorded_at < self._history_max_age]
        while (len(self._history) > self._history_total
               or sum(item.size for item in self._history) > self._history_max_bytes):
            self._history.pop(0)

    def _historical_frames(self, frames):
        self._prune_history()
        current = {frame.image.id for frame in frames}
        rows = [row for row in self._history if self._source(row.sample) == self._source(frames[-1])
                and row.sample.image.id not in current and row.sample.timestamp_ms <= frames[0].timestamp_ms]
        if not rows:
            return ()
        # Always compare the preceding valid observation, even if it was silent.
        # The other slot preserves a recent change boundary or a static baseline.
        previous = rows[-1]
        anchors = [row for row in rows[:-1] if row.anchor]
        baseline = anchors[-1] if anchors else rows[0]
        selected = [baseline, previous] if baseline is not previous else [previous]
        return tuple(row.sample for row in sorted(selected, key=lambda row: row.sample.timestamp_ms))

    def _remember_frames(self, frames, *, changed):
        key = self._source(frames[-1])
        known = {(self._source(row.sample), row.sample.image.id) for row in self._history}
        if changed:
            anchors = {sample.image.id for sample in frames}
            self._history = [replace(row, anchor=True)
                if self._source(row.sample) == key and row.sample.image.id in anchors else row
                for row in self._history]
        for sample in frames:
            if (key, sample.image.id) not in known:
                self._history.append(_HistoryFrame(sample, time.monotonic(), _frame_bytes(sample), changed))
                known.add((key, sample.image.id))
        rows = [row for row in self._history if self._source(row.sample) == key]
        # Silence keeps a baseline and the latest observations, rather than an
        # ever-growing run of identical images. Changes retain denser boundaries.
        limit = self._history_per_source if changed else min(self._history_per_source, 4)
        keep = rows[-limit:]
        if not changed and len(rows) > limit and limit > 1:
            anchors = [row for row in rows[:-limit + 1] if row.anchor]
            keep = [(anchors[-1] if anchors else rows[0]), *rows[-(limit - 1):]]
        keep_ids = {id(row) for row in keep}
        self._history = [row for row in self._history if self._source(row.sample) != key or id(row) in keep_ids]
        self._prune_history()

    def snapshot(self):
        self._prune_history()
        return {"enabled": self.client is not None and not self._closed, "status": self._last_status,
                "inflight": bool(self._task and not self._task.done()), "counts": dict(self._counts),
                "history_frames": len(self._history), "history_bytes": sum(row.size for row in self._history)}

    _image = staticmethod(VisualDecisionEngine.image)

    async def _observe(self, sample: BrainInput) -> None:
        started = time.perf_counter()
        status, result = "error", {}
        try:
            focus = await self.context.build(sample)
            interval = self._focused_interval_sec if focus.focused else self._interval_sec
            max_side = self._focused_image_max_side if focus.focused else self._image_max_side
            self._next_at = time.monotonic() + interval
            options = self.context.options("frames", sample.session_id)
            if options is None:
                status = "unsubscribed"
                return
            frames = await self._read("frames", {
                "max_age_ms": self._frame_max_age_ms, **options, "count": self._frame_count,
                "anchor_timestamp_ms": visual_received_at_ms(sample), "session_id": sample.session_id,
                "source_id": str(sample.metadata.get("capture_source_id") or ""),
            })
            if not frames:
                status = "stale"
                return
            frames = tuple(sorted({frame.image.id: frame for frame in frames}.values(),
                                  key=lambda frame: frame.timestamp_ms))[-2:]
            sample = frames[-1]
            history = self.recent_events(sample, focus.key)
            result["context_prep_ms"] = round((time.perf_counter() - started) * 1000, 2)
            result.update(await self.decision.recognize(frames, focus.text, history, image=self._image,
                max_side=max_side, historical=self._historical_frames(frames),
                record=self._observability.visual_finished, on_record=result.update, agent_prompt=focus.agent_prompt))
            result.update(focus_key=focus.key, task_id=focus.task_id, focused=focus.focused,
                          interval_sec=interval, image_max_side=max_side,
                          frame_refs=[frame.image.id for frame in frames],
                          source_id=self._source(sample)[1])
            if result["outcome"] in {"event", "silent"}:
                self._remember_frames(frames, changed=result["outcome"] == "event")
            current = await self.context.build(sample)
            if (current.key != focus.key or self.context.options("frames", sample.session_id) != options
                    or self.recent_events(sample, focus.key) != history):
                status = "stale"
                return
            text = result["text"]
            if not text:
                status = result["outcome"]
                return
            event_id = f"visual:{uuid4().hex}"
            result["visual_event_id"] = event_id
            # Same immutable evidence and semantic lane as person events.
            event = replace(sample, input_id=event_id, metadata={
                **sample.metadata, "decision_eligible": True, "visual_event_id": event_id,
                "visual_event_text": text, "event_frame_id": sample.image.id,
                "visual_event_name": result.get("event_name", "visual.scene_event"),
                "visual_frame_refs": [frame.image.id for frame in frames],
                "frame_change_reason": f"visual_event:{text}",
                "visual_inference_ms": round(result["latency_ms"], 2),
                "visual_focus_key": focus.key, "visual_task_id": focus.task_id,
                "visual_call_id": result.get("call_id", ""),
                "visual_history_frame_refs": result.get("history_frame_refs", []),
            })
            publish_started = time.perf_counter()
            await self._emit(event)
            result["publish_ms"] = round((time.perf_counter() - publish_started) * 1000, 2)
            status = "event"
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        finally:
            self._last_status = status
            self._counts[status] += 1
            self._observability.emit("visual_inference", session_id=sample.session_id, data={
                **result, "status": status, "model": getattr(self.client, "model", ""),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "counts": dict(self._counts),
            })

    async def close(self) -> None:
        self._closed = True
        for subscription in self._subscriptions:
            subscription.close()
        self._subscriptions.clear()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._events.clear()
        self._history.clear()
