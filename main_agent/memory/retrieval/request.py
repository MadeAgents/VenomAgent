# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Strict Beijing-time windows for structured memory searches."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any


BEIJING = timezone(timedelta(hours=8))
_PARTS = {
    "all": (0, 24), "night": (0, 6), "morning": (6, 12),
    "afternoon": (12, 18), "evening": (18, 24),
}


def normalize_search_request(value: dict[str, Any]) -> dict[str, Any]:
    """Validate the model-facing optional filters and chunk pagination."""
    if set(value) - {"person", "time", "cursor", "limit"}:
        raise ValueError("memory_search accepts only person, time, cursor and limit")
    person = value.get("person")
    cursor = value.get("cursor")
    if person is not None and not isinstance(person, str):
        raise ValueError("person must be a name or subject_id string")
    if cursor is not None and not isinstance(cursor, str):
        raise ValueError("cursor must be a string")
    limit = value.get("limit", 10)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 30:
        raise ValueError("limit must be an integer between 1 and 30")
    window = value.get("time")
    if window is not None:
        parse_time_window(window)
    return {"person": (person or "").strip(), "time": window,
            "cursor": cursor or "", "limit": limit}


def parse_time_window(value: Any, *, now: datetime | None = None) -> tuple[int, int, str, str]:
    if not isinstance(value, dict):
        raise ValueError("time must contain a Beijing date or an explicit start and end")
    now = (now or datetime.now(BEIJING)).astimezone(BEIJING)
    if "start" in value or "end" in value:
        if not value.get("start") or not value.get("end") or set(value) != {"start", "end"}:
            raise ValueError("time requires both start and end")
        try:
            start = datetime.fromisoformat(str(value["start"]))
            end = datetime.fromisoformat(str(value["end"]))
        except ValueError as exc:
            raise ValueError("time must use ISO 8601 with an explicit timezone") from exc
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("time must include a timezone offset")
        start, end = start.astimezone(BEIJING), end.astimezone(BEIJING)
    else:
        relative = str(value.get("relative") or "")
        if relative not in {"today", "yesterday", ""}:
            raise ValueError("unsupported relative time")
        if relative and value.get("date"):
            raise ValueError("choose date or relative time")
        if not relative and not value.get("date"):
            raise ValueError("time requires a date or relative time")
        try:
            day = (now.date() - timedelta(days=relative == "yesterday")
                   if relative else date.fromisoformat(str(value["date"])))
        except ValueError as exc:
            raise ValueError("date must be YYYY-MM-DD") from exc
        part = str(value.get("part") or "all")
        if part not in _PARTS or set(value) - {"relative", "date", "part"}:
            raise ValueError("unsupported time part")
        first, last = _PARTS[part]
        start = datetime.combine(day, time.min, BEIJING) + timedelta(hours=first)
        end = datetime.combine(day, time.min, BEIJING) + timedelta(hours=last)
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("time end must be later than start")
    return start_ms, end_ms, start.isoformat(), end.isoformat()
