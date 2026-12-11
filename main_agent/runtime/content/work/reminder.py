# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Runtime-owned durable reminders and reliable delivery occurrences."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
import re
from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator
from zoneinfo import ZoneInfo
from main_agent.runtime.content.work.clock import daily_due, daily_previous, now_ms


class ReminderError(ValueError):
    pass


class ReminderRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    text: str = Field(min_length=1, max_length=300)
    # For interval reminders this is the next due time, not a user-supplied at.
    at_ms: int | None = Field(default=None, ge=1)
    interval_sec: int | None = Field(default=None, ge=1)
    daily: dict[str, str] | None = None
    status: Literal["active", "paused", "closed"] = "active"
    mission_id: str = ""
    session_id: str = "default"

    @model_validator(mode="after")
    def valid_trigger(self):
        if self.daily is not None:
            if set(self.daily) != {"time", "timezone"} or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", self.daily["time"]):
                raise ValueError("daily requires HH:MM time and an IANA timezone")
            ZoneInfo(self.daily["timezone"])
            if self.interval_sec is not None:
                raise ValueError("daily and interval_sec are mutually exclusive")
        return self

    @property
    def timed(self) -> bool:
        return self.at_ms is not None or self.interval_sec is not None or self.daily is not None


class ReminderHandling(BaseModel):
    """A condition's current evidence and disposition; no separate identity."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    reminder_id: str
    source_ref: str = Field(min_length=1, max_length=300)
    note: str = Field(min_length=1, max_length=1000)
    outcome: Literal["pending", "handled", "deferred", "dismissed", "cleared"]
    timestamp_ms: int


class ReminderOccurrence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    reminder_id: str
    fired_at_ms: int
    state: Literal["pending", "delivered", "dismissed"] = "pending"
    source_event_id: str = ""
    source_event_name: str = ""
    source_session_id: str = "default"
    source_ref: str = ""
    source_timestamp_ms: int = 0
    source_data: dict[str, Any] = Field(default_factory=dict)


class ReminderState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[4] = 4
    reminders: tuple[ReminderRecord, ...] = ()
    occurrences: tuple[ReminderOccurrence, ...] = ()
    event_receipts: tuple[str, ...] = ()
    handling: tuple[ReminderHandling, ...] = ()


_UNSET = object()


class ReminderStore:
    """Durable timer handoffs and optional condition board for one agent."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._state, self.load_error = self._load()
        self._lock = asyncio.Lock()
        self.changed = asyncio.Event()
        self._listeners: set[Callable[[ReminderState], object]] = set()

    def snapshot(self) -> ReminderState:
        return self._state

    def active(self) -> tuple[ReminderRecord, ...]:
        return tuple(row for row in self._state.reminders if row.status == "active")

    def get(self, reminder_id: str) -> ReminderRecord | None:
        return next((row for row in self._state.reminders if row.id == reminder_id), None)

    def pending(self) -> tuple[ReminderOccurrence, ...]:
        return tuple(row for row in self._state.occurrences if row.state == "pending")

    def next_due_ms(self) -> int | None:
        pending = {row.reminder_id for row in self.pending()}
        times = [row.at_ms for row in self.active() if row.at_ms is not None and row.id not in pending]
        return min(times) if times else None

    def board(self, session_id: str = "default") -> ReminderState:
        """Only live conditions enter persistent brain/board context."""
        rows = tuple(row for row in self._state.reminders
                     if not row.timed and row.status != "closed" and row.session_id == session_id)
        ids = {row.id for row in rows}
        return ReminderState(reminders=rows, handling=tuple(
            row for row in self._state.handling if row.reminder_id in ids))

    async def record_condition(self, reminder_id: str, source_ref: str, note: str,
                               outcome: str = "handled") -> dict:
        async with self._lock:
            reminder = self.get(reminder_id)
            if reminder is None or reminder.timed or reminder.status != "active":
                raise ReminderError("condition handling requires an active condition reminder")
            entry = ReminderHandling(reminder_id=reminder_id, source_ref=source_ref,
                note=note, outcome=outcome, timestamp_ms=now_ms())
            previous = next((row for row in self._state.handling
                if row.reminder_id == reminder_id and row.source_ref == source_ref), None)
            if previous is not None and previous.outcome in {"pending", "handled", "dismissed"} and outcome != "cleared":
                return {**previous.model_dump(), "recorded": False}
            rows = tuple(row for row in self._state.handling
                         if (row.reminder_id, row.source_ref) != (reminder_id, source_ref))
            await self._write(self._state.model_copy(update={"handling": (*rows, entry)}))
            return {**entry.model_dump(), "recorded": True}

    async def settle_conditions(self, entries, *, delivered: bool) -> None:
        async with self._lock:
            keys = {(entry["reminder_id"], entry["source_ref"], entry.get("timestamp_ms")) for entry in entries}
            await self._write(self._state.model_copy(update={"handling": tuple(
                row.model_copy(update={"outcome": "handled" if delivered else "deferred"})
                if ((row.reminder_id, row.source_ref, row.timestamp_ms) in keys
                    or (row.reminder_id, row.source_ref, None) in keys) and row.outcome == "pending" else row
                for row in self._state.handling)}))

    def subscribe(self, listener: Callable[[ReminderState], object]) -> Callable[[], None]:
        self._listeners.add(listener)
        return lambda: self._listeners.discard(listener)

    async def create(
        self, text: str, *, at_ms: int | None = None,
        interval_sec: int | None = None, mission_id: str = "",
        after_sec: int | None = None, daily: dict | None = None,
        session_id: str = "default", source_timestamp_ms: int = 0,
    ) -> ReminderRecord:
        if sum(value is not None for value in (at_ms, after_sec, interval_sec, daily)) > 1:
            raise ReminderError("at, after_sec, daily and interval_sec are mutually exclusive")
        now = now_ms()
        anchor = source_timestamp_ms or now
        for value in (after_sec, interval_sec):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ReminderError("time interval must be a positive integer")
        if after_sec is not None:
            at_ms = anchor + after_sec * 1000
        if interval_sec is not None:
            at_ms = anchor + interval_sec * 1000
        elif daily is not None:
            try:
                ReminderRecord(id="validate", text="validate", daily=daily)
                at_ms = daily_due(daily, anchor)
            except (ValueError, KeyError) as exc:
                raise ReminderError(str(exc)) from exc
        elif after_sec is None and at_ms is not None and at_ms <= now:
            raise ReminderError("reminder time must be in the future")
        row = ReminderRecord(
            id=f"reminder_{uuid4().hex[:12]}",
            text=str(text or "").strip(),
            at_ms=at_ms,
            interval_sec=interval_sec,
            mission_id=str(mission_id or "").strip(),
            session_id=str(session_id or "default"), daily=daily,
        )
        await self._commit(lambda state: state.model_copy(update={
            "reminders": (*state.reminders, row),
        }))
        return row

    async def update(
        self,
        reminder_id: str,
        *,
        text: str | None = None,
        at_ms: int | None | object = _UNSET,
        interval_sec: int | None | object = _UNSET,
        after_sec: int | None | object = _UNSET,
        daily: dict | None | object = _UNSET,
        source_timestamp_ms: int = 0,
    ) -> ReminderRecord:
        if text is None and all(value is _UNSET for value in (at_ms, interval_sec, after_sec, daily)):
            raise ReminderError("update requires text or trigger changes")
        if sum(value is not _UNSET for value in (at_ms, interval_sec, after_sec, daily)) > 1:
            raise ReminderError("at, after_sec, daily and interval_sec are mutually exclusive")
        if interval_sec is not _UNSET and interval_sec is not None:
            if isinstance(interval_sec, bool) or not isinstance(interval_sec, int) or interval_sec < 1:
                raise ReminderError("interval_sec must be a positive integer")
        async with self._lock:
            current = self.get(reminder_id)
            if current is None or current.status == "closed":
                raise ReminderError(f"unknown active reminder: {reminder_id}")
            now = int(time.time() * 1000)
            if at_ms is not _UNSET and at_ms is not None and at_ms <= now:
                raise ReminderError("reminder time must be in the future")
            changes = {}
            if text is not None:
                changes["text"] = str(text).strip()
            rescheduled = any(value is not _UNSET for value in (at_ms, interval_sec, after_sec, daily))
            if rescheduled:
                changes.update(at_ms=None, interval_sec=None, daily=None)
                anchor = source_timestamp_ms or now
                if at_ms is not _UNSET:
                    changes["at_ms"] = at_ms
                elif interval_sec is not _UNSET and interval_sec is not None:
                    changes.update(interval_sec=interval_sec, at_ms=anchor + interval_sec * 1000)
                elif after_sec is not _UNSET and after_sec is not None:
                    if isinstance(after_sec, bool) or not isinstance(after_sec, int) or after_sec < 1:
                        raise ReminderError("after_sec must be a positive integer")
                    changes["at_ms"] = anchor + after_sec * 1000
                elif daily is not _UNSET and daily is not None:
                    ReminderRecord(id="validate", text="validate", daily=daily)
                    changes.update(daily=daily, at_ms=daily_due(daily, anchor))
            updated = ReminderRecord.model_validate(current.model_copy(update=changes).model_dump())
            occurrences = (
                _compact_occurrences(tuple(
                    row.model_copy(update={"state": "dismissed"})
                    if row.reminder_id == reminder_id and row.state == "pending" else row
                    for row in self._state.occurrences
                ))
                if rescheduled else self._state.occurrences
            )
            if updated == current and occurrences == self._state.occurrences:
                return current
            await self._write(self._state.model_copy(update={
                "reminders": tuple(updated if row.id == reminder_id else row for row in self._state.reminders),
                "occurrences": occurrences,
            }))
            return updated

    async def close(self, reminder_id: str) -> ReminderRecord:
        return await self.manage(reminder_id, "close")

    async def manage(self, reminder_id: str, action: str) -> ReminderRecord:
        async with self._lock:
            current = self.get(reminder_id)
            if current is None:
                raise ReminderError(f"unknown reminder: {reminder_id}")
            target = {"pause": "paused", "resume": "active", "close": "closed"}.get(action)
            if target is None:
                raise ReminderError("action must be pause, resume or close")
            if current.status == target:
                return current
            if current.status == "closed":
                raise ReminderError("closed reminders cannot resume")
            updated = current.model_copy(update={"status": target})
            await self._write(self._state.model_copy(update={
                "reminders": tuple(updated if row.id == reminder_id else row for row in self._state.reminders),
                "occurrences": _compact_occurrences(tuple(
                    row.model_copy(update={"state": "dismissed"})
                    if target == "closed" and row.reminder_id == reminder_id and row.state == "pending" else row
                    for row in self._state.occurrences
                )),
            }))
            return updated

    async def claim_due(self, now_ms: int | None = None) -> tuple[ReminderOccurrence, ...]:
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        async with self._lock:
            pending = {row.reminder_id for row in self.pending()}
            due = [row for row in self.active() if row.at_ms is not None and row.at_ms <= now and row.id not in pending]
            if not due:
                return ()
            existing = {row.reminder_id for row in self._state.occurrences if row.state == "pending"}
            created = tuple(
                ReminderOccurrence(id=f"occ_{uuid4().hex[:12]}", reminder_id=row.id,
                    fired_at_ms=now, source_timestamp_ms=(daily_previous(row.daily, now) if row.daily else
                        row.at_ms + (now - row.at_ms) // (row.interval_sec * 1000) * row.interval_sec * 1000
                        if row.interval_sec else row.at_ms))
                for row in due if row.id not in existing
            )
            # Advance even while an older occurrence is pending. Missed slots
            # coalesce instead of forming a backlog or spinning on a past due.
            next_times = {
                row.id: (
                    row.at_ms + ((now - row.at_ms) // (row.interval_sec * 1000) + 1) * row.interval_sec * 1000
                    if row.interval_sec is not None else daily_due(row.daily, now)
                    if row.daily is not None else row.at_ms
                )
                for row in due
            }
            state = self._state.model_copy(update={
                "reminders": tuple(
                    row.model_copy(update={"at_ms": next_times[row.id]}) if row.id in next_times else row
                    for row in self._state.reminders
                ),
                "occurrences": (*self._state.occurrences, *created),
            })
            await self._write(state)
            return created

    async def delivered(self, occurrence_id: str) -> None:
        await self.resolve(occurrence_id, "delivered")

    async def resolve(self, occurrence_id: str, state: Literal["delivered", "dismissed"]) -> None:
        if state not in {"delivered", "dismissed"}:
            raise ReminderError("occurrence outcome must be delivered or dismissed")
        async with self._lock:
            occurrence = next((row for row in self._state.occurrences if row.id == occurrence_id), None)
            if occurrence is None or occurrence.state != "pending":
                return
            reminder = self.get(occurrence.reminder_id)
            closes = state == "delivered" and reminder is not None and reminder.timed and reminder.interval_sec is None and reminder.daily is None
            await self._write(self._state.model_copy(update={
                "occurrences": _compact_occurrences(tuple(
                    row.model_copy(update={"state": state}) if row.id == occurrence_id else
                    row.model_copy(update={"state": "dismissed"})
                    if closes and row.reminder_id == occurrence.reminder_id and row.state == "pending" else row
                    for row in self._state.occurrences
                )),
                "reminders": tuple(
                    row.model_copy(update={"status": "closed"})
                    if row.id == occurrence.reminder_id and closes else
                    row.model_copy(update={"at_ms": daily_due(row.daily, max(now_ms(), row.at_ms - 1))})
                    if row.id == occurrence.reminder_id and row.daily is not None else
                    row.model_copy(update={"at_ms": row.at_ms + max(0, (now_ms() - row.at_ms) // (row.interval_sec * 1000) + 1) * row.interval_sec * 1000})
                    if row.id == occurrence.reminder_id and row.interval_sec is not None else row
                    for row in self._state.reminders
                ),
            }))

    async def _commit(self, build: Callable[[ReminderState], ReminderState]) -> None:
        async with self._lock:
            await self._write(build(self._state))

    async def _write(self, state: ReminderState) -> None:
        if self.load_error:
            raise ReminderError(f"ReminderStore is write-blocked: {self.load_error}")
        write = asyncio.create_task(asyncio.to_thread(_atomic_write, self.path, state))
        cancelled = False
        while not write.done():
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:
                cancelled = True
        write.result()
        self._state = state
        self.changed.set()
        for listener in tuple(self._listeners):
            try:
                listener(state)
            except Exception:
                pass
        if cancelled:
            raise asyncio.CancelledError()

    def _load(self) -> tuple[ReminderState, str]:
        try:
            if self.path.exists():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                version = int(raw.get("schema_version") or 1)
                if version in {1, 2, 3}:
                    migrated = {**raw, "schema_version": 4}
                    rows = []
                    for original in raw.get("reminders", ()):
                        row = dict(original)
                        event, repeat = row.pop("event", None), row.pop("repeat", False)
                        if event:
                            row["text"] = (row["text"] + "（原事件关注：" + str(event["name"])
                                + "；条件 " + json.dumps(event.get("filters", {}), ensure_ascii=False)
                                + ("；持续关注" if repeat else "；一次兑现后请关闭") + "）")[:300]
                        # An already-claimed one-shot used to clear at_ms.
                        if row.get("at_ms") is None and not event:
                            pending = next((entry for entry in raw.get("occurrences", ())
                                if entry["reminder_id"] == row["id"] and entry["state"] == "pending"), None)
                            if pending:
                                row["at_ms"] = pending["fired_at_ms"]
                        rows.append(row)
                    migrated["reminders"] = rows
                    migrated["occurrences"] = [dict(entry, state="dismissed")
                        if entry.get("source_event_id") and entry["state"] == "pending" else entry
                        for entry in raw.get("occurrences", ())]
                    state = ReminderState.model_validate(migrated)
                    backup = self.path.with_name(f"{self.path.name}.v{version}.bak")
                    if not backup.exists():
                        shutil.copy2(self.path, backup)
                    _atomic_write(self.path, state)
                elif version == 4:
                    state = ReminderState.model_validate(raw)
                else:
                    raise ValueError(f"unsupported Reminder schema {version}")
            else:
                state = ReminderState()
            # Import old standing Missions before MissionStore upgrades its
            # document. Stable IDs make a restart of this migration idempotent.
            legacy_path = self.path.with_name("mission_state.json")
            if legacy_path.exists():
                legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
                if int(legacy.get("schema_version") or 1) < 4:
                    known = {row.id for row in state.reminders}
                    additions = []
                    for row in legacy.get("missions") or ():
                        if (not isinstance(row, dict) or row.get("kind") != "standing"
                                or row.get("status") in {"closed", "done", "abandoned"}):
                            continue
                        source_id = str(row.get("id") or "").strip()
                        reminder_id = f"reminder_legacy_{source_id}"
                        content = str(row.get("text") or "").strip()
                        if source_id and content and reminder_id not in known:
                            additions.append(ReminderRecord(id=reminder_id, text=content[:300]))
                    if additions:
                        state = state.model_copy(update={"reminders": (*state.reminders, *additions)})
                        _atomic_write(self.path, state)
            old_standings = self.path.with_name("standing_state.json")
            if old_standings.exists():
                raw = json.loads(old_standings.read_text(encoding="utf-8"))
                known = {row.id for row in state.reminders}
                additions = []
                for row in raw.get("standings") or ():
                    if not isinstance(row, dict):
                        continue
                    source_id = str(row.get("id") or "").strip()
                    reminder_id = f"reminder_legacy_{source_id}"
                    trigger = str(row.get("trigger") or "").strip()
                    action = str(row.get("action") or "").strip()
                    if source_id and trigger and action and reminder_id not in known:
                        additions.append(ReminderRecord(id=reminder_id, text=f"当{trigger}时，{action}"[:300]))
                if additions:
                    state = state.model_copy(update={"reminders": (*state.reminders, *additions)})
                    _atomic_write(self.path, state)
            # A crash cannot prove that a pending voice was delivered. Preserve
            # the evidence and turn it into a retryable condition record.
            recovered = state.model_copy(update={"handling": tuple(
                row.model_copy(update={"outcome": "deferred"}) if row.outcome == "pending" else row
                for row in state.handling)})
            if recovered != state:
                _atomic_write(self.path, recovered)
            return recovered, ""
        except Exception as exc:
            return ReminderState(), str(exc)


def _atomic_write(path: Path, state: ReminderState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(state.model_dump(mode="json"), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(5):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                # Windows scanners can briefly hold the destination open.
                time.sleep(0.02 * (attempt + 1))
    finally:
        if temp.exists():
            temp.unlink()


def _compact_occurrences(rows: tuple[ReminderOccurrence, ...]) -> tuple[ReminderOccurrence, ...]:
    """Keep pending handoffs plus a bounded recent settled history."""
    settled_ids = {row.id for row in [row for row in rows if row.state != "pending"][-64:]}
    return tuple(row for row in rows if row.state == "pending" or row.id in settled_ids)
