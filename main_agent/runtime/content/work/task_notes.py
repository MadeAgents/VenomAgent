# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded execution notes retained with their task, outside long-term memory."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field


MAX_TASK_NOTES = 24
MAX_TASK_NOTE_CHARS = 500
MAX_TASK_NOTES_CHARS = 6_000
_LOCAL_TIMEZONE = timezone(timedelta(hours=8))


class TaskNote(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=MAX_TASK_NOTE_CHARS)
    created_at_ms: int = Field(ge=0)


def render_task_notes(notes: Iterable[TaskNote]) -> str:
    lines = []
    for note in notes:
        clock = datetime.fromtimestamp(note.created_at_ms / 1000, _LOCAL_TIMEZONE).strftime("%Y-%m-%d %H:%M:%S")
        lines.append(f"- [记录于 {clock}] {note.text}")
    return "\n".join(lines)
