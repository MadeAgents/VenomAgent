# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


TaskState = Literal[
    "staged",
    "queued",
    "running",
    "paused",
    "completed",
    "failed",
    "cancelled",
]

# Who dispatched the task: a direct user instruction (default) or a Mission's
# progress-driven dispatch. "standing" remains for historical task records;
# new standing instructions are Reminders, not Mission kinds.
TaskOrigin = Literal["user", "mission", "standing"]
TaskPurpose = Literal["general", "reply_turn"]
TaskPauseReason = Literal["user_requested", "blocked"]

# Legacy task projections may still carry the former priority value. Runtime
# keeps it readable for compatibility, but scheduling and public tools ignore
# it: executable tasks are selected in creation order.
TASK_PRIORITY_LABELS: tuple[str, ...] = (
    "不紧急不重要",
    "重要不紧急",
    "紧急不重要",
    "重要且紧急",
)
_TASK_PRIORITY_VALUES: dict[str, int] = {
    "不紧急不重要": -50,
    "重要不紧急": 0,
    "紧急不重要": 50,
    "重要且紧急": 100,
}
DEFAULT_TASK_PRIORITY = _TASK_PRIORITY_VALUES["紧急不重要"]


def task_priority_from_label(value: object) -> int | None:
    """Accept a quadrant label (or a legacy integer); None when unrecognized."""

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return max(-100, min(100, value))
    if isinstance(value, str):
        priority = _TASK_PRIORITY_VALUES.get(value.strip())
        if priority is not None:
            return priority
        try:
            return max(-100, min(100, int(value.strip())))
        except ValueError:
            return None
    return None


def task_priority_label(priority: int) -> str:
    """Reverse lookup for rendering; snaps legacy integers to the nearest quadrant."""

    value = int(priority)
    if value <= -25:
        return "不紧急不重要"
    if value < 25:
        return "重要不紧急"
    if value < 75:
        return "紧急不重要"
    return "重要且紧急"


class Task(BaseModel):
    """The deliberately small task projection shared by both brains."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=80)
    content: str = Field(min_length=1, max_length=4_000)
    state: TaskState = "queued"
    pause_reason: TaskPauseReason | None = None
    priority: int = Field(default=DEFAULT_TASK_PRIORITY, ge=-100, le=100)
    message: str = Field(default="", max_length=4_000)
    origin: TaskOrigin = "user"
    purpose: TaskPurpose = "general"
    mission_id: str = Field(default="", max_length=80)
    session_id: str = Field(default="default", min_length=1, max_length=200)
    source_timestamp_ms: int = Field(default=0, ge=0)
    memory_refs: tuple[str, ...] = ()
    memory_revision: int = Field(default=0, ge=0)


    @classmethod
    def create(
        cls,
        content: str,
        *,
        priority: int = DEFAULT_TASK_PRIORITY,
        state: TaskState = "queued",
        origin: TaskOrigin = "user",
        purpose: TaskPurpose = "general",
        mission_id: str = "",
        session_id: str = "default",
        source_timestamp_ms: int = 0,
        memory_refs: tuple[str, ...] = (),
        memory_revision: int = 0,
    ) -> "Task":
        return cls(
            id=f"task_{uuid4().hex[:12]}",
            content=str(content or "").strip(),
            state=state,
            priority=priority,
            origin=origin,
            purpose=purpose,
            mission_id=str(mission_id or "").strip(),
            session_id=str(session_id or "default"),
            source_timestamp_ms=max(0, int(source_timestamp_ms or 0)),
            memory_refs=memory_refs,
            memory_revision=memory_revision,
        )


TERMINAL_TASK_STATES = frozenset({"completed", "failed", "cancelled"})
