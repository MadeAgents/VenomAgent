# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Canonical transient runtime state; durable commitments live alongside it."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from main_agent.contracts import BrainInput
from main_agent.runtime.content.state.deliveries import OutputDeliveries


@dataclass(frozen=True)
class RuntimeStateIssue:
    key: str
    status: str
    reason: str = ""
    message: str = ""
    severity: str = "warning"
    active: bool = True
    already_announced: bool = False
    revision: int = 1
    changed_at_ms: int = 0


@dataclass(frozen=True)
class AgentSpeechRecord:
    text: str
    status: str
    timestamp_ms: int


@dataclass(frozen=True)
class RuntimeStateSnapshot:
    user_speaking: bool = False
    agent_speaking: bool = False
    output_muted: bool = False
    last_agent_text: str = ""
    current_agent_text: str = ""
    agent_output_status: str = ""
    recent_agent_outputs: tuple[AgentSpeechRecord, ...] = ()
    emotion: dict[str, Any] = field(default_factory=dict)
    body_state: str = ""
    visual_available: bool | None = None
    last_visual_frame_at_ms: int = 0
    visual_unavailable_since_ms: int = 0
    issues: tuple[RuntimeStateIssue, ...] = ()

    def select(self, included=None) -> RuntimeStateSnapshot:
        """Project current facts without creating another state owner."""
        if included is None:
            return self
        defaults = RuntimeStateSnapshot()
        groups = {
            "body": ("body_state",),
            "availability": ("visual_available", "last_visual_frame_at_ms", "visual_unavailable_since_ms"),
            "issues": ("issues",), "listening": ("user_speaking",), "emotion": ("emotion",),
            "output": ("agent_speaking", "output_muted", "last_agent_text", "current_agent_text",
                       "agent_output_status", "recent_agent_outputs"),
        }
        return replace(self, **{name: getattr(defaults, name) for part, names in groups.items()
                                if part not in included for name in names})


class RuntimeState:
    """Small shared state projection; it contains no decision policy."""

    def __init__(
        self, task_board: Any | None = None, *,
        on_body_state_change: Callable[[], None] | None = None,
    ) -> None:
        self._snapshot = RuntimeStateSnapshot()
        self.deliveries = OutputDeliveries()
        self._listeners: list[Callable[[RuntimeStateSnapshot], None]] = []
        self._task_board = task_board
        self._on_body_state_change = on_body_state_change

    def subscribe(self, listener: Callable[[RuntimeStateSnapshot], None]) -> Callable[[], None]:
        self._listeners.append(listener)
        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)
        return unsubscribe

    def _set_snapshot(self, snapshot: RuntimeStateSnapshot) -> None:
        previous = self._snapshot
        self._snapshot = snapshot
        if previous == snapshot:
            return
        for listener in tuple(self._listeners):
            try:
                listener(snapshot)
            except Exception:
                logging.getLogger(__name__).exception("Runtime state listener failed")

    def snapshot(self) -> RuntimeStateSnapshot:
        return self._snapshot

    def output_snapshot(self, *, session_id="default") -> dict:
        snapshot = self._snapshot
        return {
            "current": {"text": snapshot.current_agent_text, "status": snapshot.agent_output_status,
                        "speaking": snapshot.agent_speaking},
            "recent": snapshot.recent_agent_outputs,
            "deliveries": self.deliveries.snapshot(session_id=session_id),
            "control": {"muted": snapshot.output_muted},
        }

    def observe_input(self, observation: BrainInput) -> None:
        changes: dict[str, Any] = {}
        if observation.trigger == "speech_start":
            changes["user_speaking"] = True
        elif observation.trigger in {"speech_stopped", "speech_aborted", "speech_final"}:
            changes["user_speaking"] = False
        # The embodiment body-state rides every BrainInput from Perception;
        # keep the latest non-empty one so both brains see the current body.
        body_state = str(observation.state or "").strip()
        body_state_changed = bool(body_state) and body_state != self._snapshot.body_state
        if body_state:
            changes["body_state"] = body_state
        if changes:
            self._set_snapshot(replace(self._snapshot, **changes))
        if body_state_changed and self._on_body_state_change is not None:
            self._on_body_state_change()
        self._note_execution_body(observation, body_state)

    def _note_execution_body(self, observation: BrainInput, body_state: str) -> None:
        board = self._task_board
        if board is None:
            return
        stuck = str((observation.metadata or {}).get("anomaly_reason") or "") == "nav_stuck"
        if not body_state and not stuck:
            return
        board.note_body(body_state, stuck=stuck)

    def set_agent_speaking(self, speaking: bool, *, text: str = "") -> None:
        changes: dict[str, Any] = {"agent_speaking": bool(speaking)}
        if text:
            changes["last_agent_text"] = str(text).strip()
        self._set_snapshot(replace(self._snapshot, **changes))

    def note_agent_output(self, *, text: str, status: str, speaking: bool | None = None) -> None:
        changes = {"current_agent_text": text, "agent_output_status": status}
        if text:
            changes["last_agent_text"] = text
        if speaking is not None:
            changes["agent_speaking"] = speaking
        self._set_snapshot(replace(self._snapshot, **changes))

    def finish_agent_output(self, status: str, timestamp_ms: int) -> None:
        previous = self._snapshot
        recent = previous.recent_agent_outputs
        if previous.current_agent_text:
            recent = (*recent, AgentSpeechRecord(previous.current_agent_text, status, timestamp_ms))[-5:]
        self._set_snapshot(replace(previous, current_agent_text="", agent_output_status=status,
                                 agent_speaking=False, recent_agent_outputs=recent))

    def set_output_muted(self, muted: bool) -> None:
        self._set_snapshot(replace(self._snapshot, output_muted=bool(muted)))

    def set_emotion(self, emotion: dict[str, Any]) -> None:
        self._set_snapshot(replace(self._snapshot, emotion=dict(emotion or {})))

    def note_visual_frame(self, received_at_ms: int) -> bool:
        """Mark vision live; return True only when recovering from an outage."""

        recovered = self._snapshot.visual_available is False
        self._set_snapshot(replace(
            self._snapshot,
            visual_available=True,
            last_visual_frame_at_ms=max(0, int(received_at_ms or 0)),
            visual_unavailable_since_ms=0,
        ))
        return recovered

    def mark_visual_unavailable(self, detected_at_ms: int) -> bool:
        """Mark a frame timeout once; repeated watchdog ticks are no-ops."""

        if self._snapshot.visual_available is False:
            return False
        self._set_snapshot(replace(
            self._snapshot,
            visual_available=False,
            visual_unavailable_since_ms=max(0, int(detected_at_ms or 0)),
        ))
        return True

    def report_issue(
        self,
        *,
        key: str,
        status: str,
        reason: str = "",
        message: str = "",
        severity: str = "warning",
        active: bool = True,
        already_announced: bool = False,
        changed_at_ms: int = 0,
    ) -> RuntimeStateIssue:
        """Upsert one current operational state, revisioned by semantic change."""

        normalized_key = str(key or "runtime").strip() or "runtime"
        current = next(
            (item for item in self._snapshot.issues if item.key == normalized_key),
            None,
        )
        candidate = {
            "status": str(status or "unknown").strip() or "unknown",
            "reason": str(reason or "").strip(),
            "message": str(message or "").strip(),
            "severity": str(severity or "warning").strip() or "warning",
            "active": bool(active),
            "already_announced": bool(already_announced),
        }
        unchanged = current is not None and all(
            getattr(current, name) == value for name, value in candidate.items()
        )
        if unchanged:
            return current
        issue = RuntimeStateIssue(
            key=normalized_key,
            **candidate,
            revision=(current.revision + 1 if current is not None else 1),
            changed_at_ms=max(0, int(changed_at_ms or 0)),
        )
        retained = tuple(
            item for item in self._snapshot.issues if item.key != normalized_key
        )
        self._set_snapshot(replace(self._snapshot, issues=(*retained, issue)))
        return issue
