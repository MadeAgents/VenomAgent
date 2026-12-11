# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Runtime-owned durable commitments, managed by Interaction business tools."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path
from typing import Callable, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


MissionStatus = Literal["active", "blocked", "paused", "completed", "failed", "cancelled", "closed"]
_TERMINAL = {"completed", "failed", "cancelled", "closed"}


class MissionStateError(ValueError):
    pass


class MissionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=300)
    status: MissionStatus = "active"
    note: str = Field(default="", max_length=2000)


class MissionState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[5] = 5
    missions: tuple[MissionRecord, ...] = ()

    @model_validator(mode="after")
    def unique_ids(self) -> "MissionState":
        if len({row.id for row in self.missions}) != len(self.missions):
            raise ValueError("Mission ids must be unique")
        return self


def render_mission_context(
    state: MissionState,
    *,
    default_todo: tuple[dict[str, str], ...] = (),
    tasks: tuple[object, ...] = (),
) -> str:
    """Render the commitment and live children without storing child mirrors."""

    lines = ["## 跟踪事项（Mission）"]
    visible = [item for item in state.missions if item.status not in _TERMINAL]
    for mission in visible:
        label = {"blocked": "受阻", "paused": "暂停（未经恢复不得推进）"}.get(mission.status, "进行中")
        lines.append(f"- {mission.id}（{label}）：{mission.text}")
        if mission.note:
            lines.append(f"  备注：{mission.note}")
        for task in tasks:
            if getattr(task, "mission_id", "") == mission.id:
                lines.append(
                    f"  - {getattr(task, 'id', '')}：{getattr(task, 'content', '')}"
                    f"（{getattr(task, 'state', '')}）"
                )
    if default_todo:
        lines.append("- 默认分区（散件待办，未归入跟踪事项）：")
        for row in default_todo:
            detail = "；".join(part for part in (
                row.get("state", ""), row.get("priority", ""),
                f"生成于 {row['created']}" if row.get("created") else "",
            ) if part)
            lines.append(f"  - {row.get('id', '')}：{row.get('content', '')}（{detail}）")
    if not visible and not default_todo:
        lines.append("- 当前没有跨步骤跟踪事项。")
    return "\n".join(lines)


class MissionStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._state, self.load_error = self._load()
        self._lock = asyncio.Lock()
        self._listeners: set[Callable[[MissionState], object]] = set()

    def snapshot(self) -> MissionState:
        return self._state

    def unfinished(self) -> tuple[MissionRecord, ...]:
        return tuple(row for row in self._state.missions if row.status not in _TERMINAL)

    def actionable(self) -> tuple[MissionRecord, ...]:
        """Commitments eligible for review; paused ones remain readable."""
        return tuple(row for row in self.unfinished() if row.status != "paused")

    def subscribe(self, listener: Callable[[MissionState], object]) -> Callable[[], None]:
        self._listeners.add(listener)
        return lambda: self._listeners.discard(listener)

    async def create_mission(self, text: str, *, created_by: str = "interaction") -> MissionState:
        del created_by
        row = MissionRecord(id=f"mission_{uuid4().hex[:8]}", text=str(text or "").strip())
        def build(state: MissionState) -> MissionState:
            if sum(item.status not in _TERMINAL for item in state.missions) >= 8:
                raise MissionStateError("At most 8 unfinished Missions are allowed")
            return state.model_copy(update={"missions": (*state.missions, row)})
        return await self._commit(build)

    async def update_mission(
        self,
        mission_id: str,
        *,
        text: str | None = None,
        note: str | None = None,
    ) -> MissionState:
        if text is None and note is None:
            raise MissionStateError("update requires text or note")
        changes: dict[str, str] = {}
        if text is not None:
            changes["text"] = str(text).strip()
        if note is not None:
            changes["note"] = str(note).strip()
        def build(state: MissionState) -> MissionState:
            row = self._require_active(mission_id)
            updated = MissionRecord.model_validate(row.model_copy(update=changes).model_dump())
            return self._replaced(state, row.id, updated)
        return await self._commit(build)

    async def manage_mission(
        self,
        mission_id: str,
        action: Literal["block", "pause", "resume", "complete", "fail", "cancel"],
        *,
        note: str = "",
    ) -> MissionState:
        targets: dict[str, MissionStatus] = {
            "block": "blocked", "pause": "paused", "resume": "active", "complete": "completed",
            "fail": "failed", "cancel": "cancelled",
        }
        if action not in targets:
            raise MissionStateError(f"unknown Mission action: {action}")
        if action == "fail" and not str(note or "").strip():
            raise MissionStateError("failure requires a reason in note")
        def build(state: MissionState) -> MissionState:
            row = self._require_active(mission_id)
            if action == "resume" and row.status not in {"blocked", "paused"}:
                raise MissionStateError("only a blocked or paused Mission can resume")
            if row.status == "paused" and action == "block":
                raise MissionStateError("resume a paused Mission before advancing it")
            updated = MissionRecord.model_validate({**row.model_dump(),
                "status": targets[action], "note": str(note).strip() or row.note})
            return self._replaced(state, row.id, updated)
        return await self._commit(build)

    def _require_active(self, mission_id: str) -> MissionRecord:
        row = next((item for item in self._state.missions if item.id == mission_id), None)
        if row is None or row.status in _TERMINAL:
            raise MissionStateError(f"unknown active Mission: {mission_id}")
        return row

    @staticmethod
    def _replaced(state: MissionState, mission_id: str, updated: MissionRecord) -> MissionState:
        return state.model_copy(update={
            "missions": tuple(updated if row.id == mission_id else row for row in state.missions),
        })

    async def _commit(self, build: Callable[[MissionState], MissionState]) -> MissionState:
        if self.load_error:
            raise MissionStateError(f"MissionStore is write-blocked: {self.load_error}")
        async with self._lock:
            state = build(self._state)
            # Cancelling the caller cannot stop a filesystem write in a worker.
            # Finish the commit and notification before propagating cancellation.
            write = asyncio.create_task(asyncio.to_thread(_atomic_write, self.path, state))
            cancelled = False
            while not write.done():
                try:
                    await asyncio.shield(write)
                except asyncio.CancelledError:
                    cancelled = True
            write.result()
            self._state = state
        for listener in tuple(self._listeners):
            try:
                result = listener(state)
                if asyncio.iscoroutine(result):
                    asyncio.create_task(result)
            except Exception:
                pass
        if cancelled:
            raise asyncio.CancelledError()
        return state

    async def close(self) -> None:
        self._listeners.clear()

    def _load(self) -> tuple[MissionState, str]:
        state = MissionState()
        try:
            state = self._load_missions()
            # Import once at the application-owned store boundary. The runtime
            # and Memory need no knowledge of the retired Goal entity.
            from main_agent.runtime.content.work.mission_migration import import_legacy_goals
            state = import_legacy_goals(self.path, state, _atomic_write)
            return state, ""
        except Exception as exc:
            # A failed archive rename can follow a successful Mission commit.
            # Expose that durable state while blocking further writes.
            try:
                state = MissionState.model_validate(json.loads(self.path.read_text(encoding="utf-8")))
            except Exception:
                pass
            return state, str(exc)

    def _load_missions(self) -> MissionState:
        if not self.path.exists():
            return MissionState()
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        version = int(raw.get("schema_version") or 1)
        if version > 5:
            raise ValueError(f"unsupported Mission schema {version}")
        if version == 5:
            return MissionState.model_validate(raw)
        if version == 4:
            state = MissionState.model_validate({**raw, "schema_version": 5})
            backup = self.path.with_name(f"{self.path.name}.v4.bak")
            if not backup.exists():
                shutil.copy2(self.path, backup)
            _atomic_write(self.path, state)
            return state
        rows: list[MissionRecord] = []
        for old in raw.get("missions") or ():
            if not isinstance(old, dict) or old.get("kind") == "standing":
                continue
            text = str(old.get("text") or "").strip()
            if not text:
                continue
            criteria = str(old.get("done_criteria") or "").strip()
            if criteria:
                text = f"{text}（完成判据：{criteria}）"[:300]
            status = {
                "planned": "active", "needs_attention": "blocked",
                "done": "completed", "abandoned": "cancelled",
                "closed": "closed",
            }.get(str(old.get("status") or "active"), str(old.get("status") or "active"))
            if status not in MissionStatus.__args__:
                status = "active"
            note = str(old.get("note") or "").strip()
            pending = [str(item).strip() for item in old.get("pending_queue") or () if str(item).strip()]
            if pending:
                note = "；".join(part for part in (note, f"旧版待下发：{'；'.join(pending)}") if part)
            rows.append(MissionRecord(
                id=str(old.get("id") or f"mission_{uuid4().hex[:8]}"),
                text=text,
                status=status,
                note=note[:500],
            ))
        state = MissionState(missions=tuple(rows))
        backup = self.path.with_name(f"{self.path.name}.v{version}.bak")
        if not backup.exists():
            shutil.copy2(self.path, backup)
        _atomic_write(self.path, state)
        return state


def _atomic_write(path: Path, state: MissionState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(state.model_dump(mode="json"), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
