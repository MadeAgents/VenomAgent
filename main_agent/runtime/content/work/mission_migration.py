# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""One-time, lossless-on-disk import at the Runtime Mission owner boundary."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

from main_agent.runtime.content.work.mission import MissionRecord, MissionState


def import_legacy_goals(
    mission_path: Path,
    state: MissionState,
    persist: Callable[[Path, MissionState], None],
) -> MissionState:
    path = mission_path.with_name("goal_state.json")
    if not path.exists():
        return state
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or int(raw.get("schema_version") or 1) not in {1, 2, 3}:
        raise ValueError("unsupported legacy Goal data; original file preserved")
    goals = raw.get("goals")
    if not isinstance(goals, list):
        raise ValueError("legacy Goal data must contain a goals list")
    imported: list[MissionRecord] = []
    seen: set[str] = set()
    statuses = {"open": "active", "active": "active", "paused": "paused",
                "completed": "completed", "cancelled": "cancelled"}
    for old in goals:
        if not isinstance(old, dict) or old.get("status", "open") not in statuses:
            raise ValueError("invalid legacy Goal record; original file preserved")
        note = "\n".join(part for part in (
            str(old.get("checkpoint") or "").strip(),
            "完成判据：" + str(old["success_criteria"]).strip() if old.get("success_criteria") else "",
            "下一步：" + str(old["next_action"]).strip() if old.get("next_action") else "",
        ) if part)
        row = MissionRecord(id=old.get("id", ""), text=old.get("goal", ""),
                            status=statuses[old.get("status", "open")], note=note)
        if row.id in seen:
            raise ValueError(f"duplicate legacy Goal id: {row.id}")
        seen.add(row.id)
        imported.append(row)
    by_id = {row.id: row for row in state.missions}
    for row in imported:
        if row.id in by_id and by_id[row.id] != row:
            raise ValueError(f"Goal/Mission id collision: {row.id}; original files preserved")
        by_id[row.id] = row
    merged = MissionState(missions=tuple(by_id.values()))
    archive = path.with_name(path.name + ".migrated.bak")
    if archive.exists() and archive.read_bytes() != path.read_bytes():
        raise ValueError("legacy Goal archive differs; original files preserved")
    # The source stays intact during the commit; its archive preserves every
    # original field, including provenance with no live Mission counterpart.
    persist(mission_path, merged)
    if archive.exists():
        path.unlink()
    else:
        os.replace(path, archive)
    return merged
