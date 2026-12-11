# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Wall-clock deadlines with bounded, monotonic waits (also after restart)."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def daily_due(daily: dict, after_ms: int) -> int:
    """Next local calendar time, strictly after the anchor; never add 86400s.

    Round-tripping rejects nonexistent DST times. An ambiguous local time fires
    once (the earlier occurrence), rather than twice on the same calendar day.
    """
    zone = ZoneInfo(daily["timezone"])
    hour, minute = map(int, daily["time"].split(":"))
    day = datetime.fromtimestamp(after_ms / 1000, timezone.utc).astimezone(zone).date()
    for offset in range(370):
        local = datetime.combine(day + timedelta(days=offset), datetime.min.time()).replace(
            hour=hour, minute=minute, tzinfo=zone)
        stamp = int(local.timestamp() * 1000)
        restored = datetime.fromtimestamp(stamp / 1000, zone)
        if restored.replace(tzinfo=None) == local.replace(tzinfo=None) and stamp > after_ms:
            return stamp
    raise ValueError("daily schedule has no valid occurrence")


def wait_seconds(due_ms: int | None, *, limit: float = 1.0) -> float:
    # asyncio's timeout uses a monotonic clock. Re-read wall time at least once
    # a second so clock corrections and resume cannot leave an obsolete wait.
    return limit if due_ms is None else max(0.0, min(limit, (due_ms - now_ms()) / 1000))


def daily_previous(daily: dict, before_ms: int) -> int:
    """Most recent valid local slot, including the supplied instant."""
    zone = ZoneInfo(daily["timezone"])
    hour, minute = map(int, daily["time"].split(":"))
    day = datetime.fromtimestamp(before_ms / 1000, timezone.utc).astimezone(zone).date()
    for offset in range(370):
        local = datetime.combine(day - timedelta(days=offset), datetime.min.time()).replace(
            hour=hour, minute=minute, tzinfo=zone)
        stamp = int(local.timestamp() * 1000)
        restored = datetime.fromtimestamp(stamp / 1000, zone)
        if stamp <= before_ms and restored.replace(tzinfo=None) == local.replace(tzinfo=None):
            return stamp
    raise ValueError("daily schedule has no valid occurrence")
