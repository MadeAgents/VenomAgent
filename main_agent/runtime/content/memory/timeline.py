# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import uuid4
from main_agent.runtime.content.memory.coverage import source_coverage, frame_keys

from main_agent.runtime.content.memory.navigation import NavigationHistory


@dataclass(frozen=True)
class RuntimeEvent:
    kind: str
    timestamp_ms: int
    session_id: str = "default"
    ref: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: f"runtime_{uuid4().hex[:12]}")


@dataclass(frozen=True)
class RuntimeSegment:
    id: str
    session_id: str
    start_ms: int
    end_ms: int
    events: tuple[RuntimeEvent, ...]


@dataclass(frozen=True)
class RuntimeSummary:
    segment_id: str
    session_id: str
    start_ms: int
    end_ms: int
    text: str
    source: str = "fallback"
    uncertainty: tuple[str, ...] = ()
    refs: dict[str, Any] = field(default_factory=dict)


class RuntimeTimeline:
    """Order events, seal segments, and retain Memory summary references.

    Sealed evidence remains visible until Memory confirms durable persistence.
    A committed or reconciled canonical summary then atomically replaces the
    source events, preventing a failed asynchronous write from creating a
    silent hole in the short-term context.
    """

    def __init__(
        self,
        max_events: int = 2_000,
        *,
        max_active_events: int = 25,
        max_segment_ms: int = 30_000,
        max_summaries: int = 24,
        max_frame_events: int = 60,
    ) -> None:
        # Size/time arguments do not trigger sealing. Normal segment boundaries
        # are requested by the model-visible context capacity policy.
        self._active: dict[str, list[RuntimeEvent]] = {}
        self._pending: dict[str, str] = {}
        self._summaries: deque[RuntimeSummary] = deque(maxlen=max(1, max_summaries))
        self._summary_coverage: dict[str, tuple[set[str], set[str]]] = {}
        self._sealed: OrderedDict[str, RuntimeSegment] = OrderedDict()
        # Summary compaction removes raw tool events; retain a small projection
        # so an immediate "on the way here" question still has precise times.
        self._navigation = NavigationHistory()

    def append(self, event: RuntimeEvent) -> RuntimeSegment | None:
        self._navigation.observe(event)
        active = self._active.setdefault(event.session_id, [])
        active.append(event)
        return None

    def navigation_snapshot(self, *, session_id: str, now_ms: int = 0) -> tuple[dict[str, Any], ...]:
        return self._navigation.snapshot(session_id=session_id, now_ms=now_ms)

    def capture_event(self, *, session_id: str, source_id: str, capture_id: str) -> RuntimeEvent | None:
        if not capture_id:
            return None
        for event in reversed(self.snapshot(session_id=session_id)):
            metadata = event.data.get("metadata") or {}
            if (event.kind == "frame" and event.session_id == session_id
                    and metadata.get("capture_id") == capture_id
                    and str(metadata.get("capture_source_id") or "") == source_id):
                return event
        return None

    def annotate_active_frame(self, original: RuntimeEvent, frame: Any) -> bool:
        """Replace unsealed evidence only; submitted segments stay immutable."""
        events = self._active.get(original.session_id) or []
        for index, event in enumerate(events):
            if event.id == original.id:
                events[index] = replace(event, data={**event.data, "frame": frame})
                return True
        return False

    def seal(self) -> RuntimeSegment | None:
        # Shutdown flushes every session, including a final active tail while
        # an earlier segment is still pending; the Memory queue preserves order.
        candidates = [(min(e.timestamp_ms for e in events), session_id)
                      for session_id, events in self._active.items() if events]
        return self._seal_active(min(candidates)[1]) if candidates else None

    def seal_ready(self, session_id: str) -> RuntimeSegment | None:
        """The next context build decides whether another segment is needed."""
        return None

    def begin_persistence(self, segment_id: str) -> None:
        """Release the summary slot, retaining sealed evidence until commit."""
        self._pending = {
            session: pending for session, pending in self._pending.items()
            if pending != segment_id
        }

    def commit_summary(self, summary: RuntimeSummary) -> None:
        self._record_summary_coverage(summary)
        retained = [
            item for item in self._summaries
            if item.segment_id != summary.segment_id
        ]
        retained.append(summary)
        retained.sort(key=lambda item: (int(item.end_ms or 0), item.segment_id))
        self._summaries.clear()
        self._summaries.extend(retained)
        self.complete_segment(summary.segment_id)

    def reconcile_summaries(
        self,
        summaries: tuple[RuntimeSummary, ...],
        *,
        remove_segment_ids: set[str] | frozenset[str] | tuple[str, ...] = (),
        completed_segment_id: str = "",
    ) -> None:
        replacements = tuple(summaries)
        for summary in replacements:
            self._record_summary_coverage(summary)
        remove_ids = {str(item) for item in remove_segment_ids if str(item)}
        remove_ids.update(item.segment_id for item in replacements)
        retained = [
            item for item in self._summaries
            if item.segment_id not in remove_ids
        ]
        retained.extend(replacements)
        retained.sort(key=lambda item: (int(item.end_ms or 0), item.segment_id))
        self._summaries.clear()
        self._summaries.extend(retained)
        if completed_segment_id:
            self.complete_segment(completed_segment_id)

    def complete_segment(self, segment_id: str) -> None:
        self.begin_persistence(segment_id)
        self._sealed.pop(str(segment_id or ""), None)

    def discard_segment(self, segment_id: str) -> str:
        """Remove explicitly rejected evidence and release its summary slot."""
        segment = self._sealed.get(segment_id)
        self.complete_segment(segment_id)
        return segment.session_id if segment is not None else ""

    def snapshot(
        self,
        *,
        limit: int | None = None,
        session_id: str = "",
    ) -> tuple[RuntimeEvent, ...]:
        retained = [event for segment in self._sealed.values() for event in segment.events]
        retained.extend(event for active in self._active.values() for event in active)
        events = tuple(
            event
            for event in sorted(retained, key=lambda item: item.timestamp_ms)
            if _session_visible(event.session_id, session_id)
        )
        return events[-limit:] if limit is not None else events

    def recent_frames(
        self,
        *,
        limit: int = 60,
        session_id: str = "",
    ) -> tuple[RuntimeEvent, ...]:
        """Select recent frames without discarding uncommitted evidence."""

        frames = tuple(
            event
            for event in self.snapshot()
            if event.kind == "frame"
            and event.data.get("decision_eligible") is not False
            and _session_visible(event.session_id, session_id, include_runtime=False)
        )
        return frames[-limit:] if limit > 0 else ()

    def active_snapshot(self) -> tuple[RuntimeEvent, ...]:
        return tuple(sorted(
            (event for events in self._active.values() for event in events),
            key=lambda event: event.timestamp_ms,
        ))

    def summaries(
        self,
        *,
        limit: int | None = None,
        session_id: str = "",
    ) -> tuple[RuntimeSummary, ...]:
        summaries = tuple(
            summary
            for summary in self._summaries
            if _session_visible(summary.session_id, session_id)
        )
        return summaries[-limit:] if limit is not None else summaries

    def summary_coverage(self, session_id: str) -> tuple[set[str], set[str]]:
        events, frames = self._summary_coverage.get(session_id, (set(), set()))
        return set(events), set(frames)

    def prune_summary_coverage(self, session_id: str, retained_events: tuple[RuntimeEvent, ...] = ()) -> None:
        """Keep tombstones only while raw or turn-retained evidence can return."""
        coverage = self._summary_coverage.get(session_id)
        if coverage is None:
            return
        live = (*self.snapshot(session_id=session_id),
                *(event for event in retained_events if event.session_id == session_id))
        events, frames = coverage
        events.intersection_update(event.id for event in live)
        frames.intersection_update(key for event in live if event.kind == "frame"
                                   for key in frame_keys(event.ref, event.session_id, event.data.get("metadata") or {}))
        if not events and not frames:
            self._summary_coverage.pop(session_id)

    def _record_summary_coverage(self, summary: RuntimeSummary) -> None:
        events, frames = self._summary_coverage.setdefault(summary.session_id, (set(), set()))
        covered_events, covered_frames = source_coverage([dict(refs=summary.refs)])
        events.update(covered_events)
        frames.update(covered_frames)

    def request_history_summary(self, session_id: str, requested: tuple[RuntimeEvent, ...], *, force: bool = False) -> RuntimeSegment | None:
        if not requested:
            return None
        covered_ids, covered_refs = self.summary_coverage(session_id)
        known = self.snapshot(session_id=session_id)
        def keys(event: RuntimeEvent) -> set[str]:
            return frame_keys(event.ref, event.session_id, event.data.get("metadata") or {})
        known_refs = {key for e in known if e.kind == "frame" for key in keys(e)}
        active = self._active.setdefault(session_id, [])
        # Turn-retained frames must join the same durable evidence stream.
        for event in requested:
            if event.kind == "frame" and not keys(event) & (known_refs | covered_refs) and event.id not in covered_ids:
                active.append(event)
                known_refs.update(keys(event))
        wanted_ids = {e.id for e in requested}
        wanted_refs = {key for e in requested if e.kind == "frame" for key in keys(e)}
        pending = any(s.session_id == session_id and any(e.id in wanted_ids or e.kind == "frame" and keys(e) & wanted_refs
                      for e in s.events) for s in self._sealed.values())
        if pending and not force:
            return None
        if not any(e.id in wanted_ids or e.kind == "frame" and keys(e) & wanted_refs for e in active):
            return None
        return self._seal_active(session_id, through_ms=max(e.timestamp_ms for e in requested))

    def _seal_active(self, session_id: str, *, through_ms: int | None = None) -> RuntimeSegment:
        events = tuple(e for e in self._active[session_id] if through_ms is None or e.timestamp_ms <= through_ms)
        self._active[session_id] = [e for e in self._active[session_id] if through_ms is not None and e.timestamp_ms > through_ms]
        segment = RuntimeSegment(
            id=f"segment_{uuid4().hex[:12]}",
            session_id=events[-1].session_id,
            start_ms=min(event.timestamp_ms for event in events),
            end_ms=max(event.timestamp_ms for event in events),
            events=events,
        )
        self._sealed[segment.id] = segment
        self._pending[session_id] = segment.id
        return segment


def _session_visible(
    value: str,
    expected: str,
    *,
    include_runtime: bool = True,
) -> bool:
    target = str(expected or "").strip()
    if not target:
        return True
    actual = str(value or "default")
    return actual == target or (include_runtime and actual == "runtime")
