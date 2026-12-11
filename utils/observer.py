# Copyright 2026 OPPO

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import hashlib
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Protocol

from .serialization import to_jsonable

_DEFAULT_LOCK = Lock()
_default_observer: Any | None = None
_scoped_observer: ContextVar[Any | None] = ContextVar("scoped_observer", default=None)


@contextmanager
def observer_context(observer: Any):
    """Inherit a runtime observer into its tasks without replacing global state."""
    token = _scoped_observer.set(observer)
    try:
        yield
    finally:
        _scoped_observer.reset(token)


def set_default_observer(observer: Any | None) -> None:
    global _default_observer
    with _DEFAULT_LOCK:
        _default_observer = observer


def get_default_observer() -> Any | None:
    scoped = _scoped_observer.get()
    if scoped is not None:
        return scoped
    with _DEFAULT_LOCK:
        return _default_observer


def canonical_event_payload(
    component: str,
    event_type: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the common event fields shared by Observer and Monitor."""
    normalized = dict(to_jsonable(payload or {}))
    normalized["component"] = component
    normalized["local_event_type"] = event_type
    normalized["qualified_event_type"] = f"{component}.{event_type}"
    normalized.setdefault("timestamp_ms", int(time.time() * 1000))
    try:
        from .telemetry import _interaction_id, _interaction_source, _session_id, _session_instance_id

        if _interaction_id.get():
            normalized.setdefault("interaction_id", _interaction_id.get())
        if _interaction_source.get():
            normalized.setdefault("source", _interaction_source.get())
        if _session_id.get():
            normalized.setdefault("session_id", _session_id.get())
        if _session_instance_id.get():
            normalized.setdefault("session_instance_id", _session_instance_id.get())
    except Exception:
        pass
    return normalized


def _record_monitor_event(
    component: str,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    try:
        from .telemetry import record_error, record_event

        if component == "runtime" and event_type == "error":
            record_error(payload)
        else:
            record_event(f"{component}.{event_type}", payload)
    except Exception:
        pass


def emit_event(
    component: str,
    event_type: str,
    payload: dict[str, Any] | None = None,
    *,
    observer: Any | None = None,
) -> None:
    """Unified event entrance: normalize once, then fan out to both consumers."""
    canonical = canonical_event_payload(component, event_type, payload)
    target = observer if observer is not None else get_default_observer()
    if target is not None:
        try:
            target.emit(component, event_type, canonical)
        except Exception:
            pass
    if target is None or not bool(getattr(target, "mirrors_monitor", False)):
        clean = _sanitise_monitor_payload(event_type, canonical)
        _record_monitor_event(component, event_type, clean)


@dataclass(frozen=True)
class TraceEvent:
    component: str
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    created_ts: int = field(default_factory=lambda: int(time.time() * 1000))
    seq: int = 0  # assigned by observer on emit


class TraceObserver(Protocol):
    def emit(self, component: str, event_type: str, payload: dict[str, Any] | None = None) -> None:
        ...


class NoOpTraceObserver:
    def emit(self, component: str, event_type: str, payload: dict[str, Any] | None = None) -> None:
        return None


class InMemoryTraceObserver:
    def __init__(self, max_events: int = 1000) -> None:
        self._events: deque[TraceEvent] = deque(maxlen=max_events)
        self._lock = Lock()
        self._seq = 0

    def emit(self, component: str, event_type: str, payload: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._events.append(
                TraceEvent(
                    component=component,
                    event_type=event_type,
                    payload=to_jsonable(payload or {}),
                    seq=seq,
                )
            )

    def events(self, *, component: str | None = None, event_type: str | None = None) -> list[TraceEvent]:
        with self._lock:
            events = list(self._events)
        if component is not None:
            events = [event for event in events if event.component == component]
        if event_type is not None:
            events = [event for event in events if event.event_type == event_type]
        return events

    def discard_session(self, session_id: str) -> None:
        """Drop completed ephemeral session payloads without resetting cursors."""
        with self._lock:
            self._events = deque((event for event in self._events
                                  if event.payload.get("session_id") != session_id),
                                 maxlen=self._events.maxlen)

    def snapshot(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            events = list(self._events)[-limit:]
        return [event_to_dict(event) for event in events]

    def snapshot_after(self, after_seq: int, limit: int = 1000) -> list[dict[str, Any]]:
        """Return only events newer than a live consumer cursor."""
        cursor = max(0, int(after_seq))
        bounded_limit = max(1, int(limit))
        selected: list[TraceEvent] = []
        with self._lock:
            for event in reversed(self._events):
                if event.seq <= cursor:
                    break
                selected.append(event)
                if len(selected) >= bounded_limit:
                    break
        selected.reverse()
        return [event_to_dict(event) for event in selected]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


class UnifiedObserver:
    """Single event entrance with live and durable telemetry consumer paths."""

    mirrors_monitor = True

    def __init__(self, live_observer: Any) -> None:
        self.live_observer = live_observer

    def emit(self, component: str, event_type: str, payload: dict[str, Any] | None = None) -> None:
        from .telemetry import (
            _interaction_id,
            get_monitor,
            record_span,
        )

        canonical = canonical_event_payload(component, event_type, payload)
        self.live_observer.emit(component, event_type, canonical)
        clean = _sanitise_monitor_payload(event_type, canonical)
        _record_monitor_event(component, event_type, clean)
        if component in {"brain", "output"} and event_type == "audio_chunk":
            interaction_id = str(clean.get("interaction_id") or "") if clean else ""
            if not interaction_id:
                interaction_id = _interaction_id.get()
            get_monitor().note_first_audio(
                interaction_id,
                int((clean or {}).get("timestamp_ms") or time.time() * 1000),
            )
            if int((clean or {}).get("index") or 0) == 0:
                record_span(
                    "tts.first_chunk",
                    float(
                        (clean or {}).get("tts_start_to_audio_emit_ms")
                        or (clean or {}).get("tts_latency_ms")
                        or 0
                    ),
                    attributes={
                        "task_id": (clean or {}).get("task_id", ""),
                        "text_hash": (clean or {}).get("text_hash", ""),
                    },
                )

    def snapshot(self, limit: int = 200) -> list[dict[str, Any]]:
        return self.live_observer.snapshot(limit=limit)

    def snapshot_after(self, after_seq: int, limit: int = 1000) -> list[dict[str, Any]]:
        snapshot_after = getattr(self.live_observer, "snapshot_after", None)
        if callable(snapshot_after):
            return snapshot_after(after_seq=after_seq, limit=limit)
        return [
            event
            for event in self.live_observer.snapshot(limit=limit)
            if int(event.get("seq") or 0) > int(after_seq)
        ]

    def events(self, **kwargs: Any) -> Any:
        return self.live_observer.events(**kwargs)

    def clear(self) -> None:
        self.live_observer.clear()

    def discard_session(self, session_id: str) -> None:
        self.live_observer.discard_session(session_id)


# Compatibility name retained for existing integrations.
CompositeObserver = UnifiedObserver


def _sanitise_monitor_payload(
    event_type: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in payload.items():
        if key in {
            "audio_b64",
            "audio_base64",
            "image",
            "image_data_url",
            "annotated_image_data_url",
        }:
            if isinstance(value, str):
                clean[f"{key}_length"] = len(value)
                clean[f"{key}_hash"] = hashlib.sha1(
                    value.encode("utf-8", errors="ignore")
                ).hexdigest()[:12]
            continue
        clean[key] = value
    return clean


def event_to_dict(event: TraceEvent) -> dict[str, Any]:
    return {
        "created_ts": event.created_ts,
        "component": event.component,
        "event_type": event.event_type,
        "payload": event.payload,
        "seq": event.seq,
    }
