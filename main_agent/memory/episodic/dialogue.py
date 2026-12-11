# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Lossless dialogue evidence and a shared, presentation-only renderer."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def merge_dialogue(*groups) -> list[dict[str, Any]]:
    result = []
    seen = set()
    for group in groups:
        for item in group or ():
            if not isinstance(item, dict) or not str(item.get("text") or "").strip():
                continue
            key = (str(item.get("session_id") or ""), str(item.get("event_id") or ""))
            if key[1]:
                if key in seen:
                    continue
                seen.add(key)
            result.append(dict(item))
    return sorted(result, key=lambda item: int(item.get("ts_ms") or 0))


class DialogueStore:
    """Independent evidence journal; neither embedding nor LLM calls are required."""

    def __init__(self, path: Path):
        self.path = path

    def _connect(self):
        db = sqlite3.connect(self.path)
        db.execute("CREATE TABLE IF NOT EXISTS dialogue (session TEXT, event TEXT, chunk TEXT, ts INTEGER, payload TEXT, PRIMARY KEY(session, event))")
        db.execute("CREATE INDEX IF NOT EXISTS dialogue_time ON dialogue(session, ts)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS dialogue_coverage ("
            "session TEXT NOT NULL, chunk TEXT NOT NULL, covered_at INTEGER NOT NULL, "
            "PRIMARY KEY(session, chunk))"
        )
        return db

    def append(self, session_id: str, chunk_id: str, turns) -> None:
        with closing(self._connect()) as db, db:
            for turn in merge_dialogue(turns):
                event_id = str(turn.get("event_id") or "")
                if not event_id:
                    continue  # Legacy evidence remains in its original chunk.
                payload = {**turn, "session_id": session_id, "chunk_id": chunk_id}
                db.execute("INSERT OR IGNORE INTO dialogue VALUES (?, ?, ?, ?, ?)", (
                    session_id, event_id, chunk_id, int(turn.get("ts_ms") or 0),
                    json.dumps(payload, ensure_ascii=False),
                ))

    def read(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with closing(self._connect()) as db, db:
            rows = db.execute(
                "SELECT payload FROM dialogue WHERE session=? ORDER BY ts DESC, rowid DESC LIMIT ?",
                (session_id, max(1, limit)),
            ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def read_uncovered(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Read journal turns whose physical chunk has no durable summary."""
        with closing(self._connect()) as db, db:
            rows = db.execute(
                """
                SELECT dialogue.payload
                FROM dialogue
                LEFT JOIN dialogue_coverage
                  ON dialogue_coverage.session = dialogue.session
                 AND dialogue_coverage.chunk = dialogue.chunk
                WHERE dialogue.session=? AND dialogue_coverage.chunk IS NULL
                ORDER BY dialogue.ts DESC, dialogue.rowid DESC
                LIMIT ?
                """,
                (session_id, max(1, limit)),
            ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def mark_covered(self, session_id: str, chunk_ids) -> None:
        clean_ids = sorted({str(chunk_id).strip() for chunk_id in chunk_ids if str(chunk_id).strip()})
        if not clean_ids:
            return
        covered_at = int(time.time() * 1000)
        with closing(self._connect()) as db, db:
            db.executemany(
                "INSERT OR REPLACE INTO dialogue_coverage(session, chunk, covered_at) VALUES (?, ?, ?)",
                [(session_id, chunk_id, covered_at) for chunk_id in clean_ids],
            )


def time_parts(ts_ms: int) -> tuple[str, str]:
    if ts_ms < 946_684_800_000:
        return "", f"t+{ts_ms}ms"
    dt = datetime.fromtimestamp(ts_ms / 1000, timezone(timedelta(hours=8)))
    return dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M:%S")


def render_dialogue(turns, *, names=None, seen=None, exclude_ids=(), initial_day=None) -> str:
    names = names or {}
    seen = seen if seen is not None else set()
    lines = []
    day = initial_day
    for turn in merge_dialogue(turns):
        event_id = str(turn.get("event_id") or "")
        key = (str(turn.get("session_id") or ""), event_id)
        if event_id and (event_id in exclude_ids or key in seen):
            continue
        if event_id:
            seen.add(key)
        speaker = str(turn.get("speaker") or "unknown_speaker")
        label = _dialogue_speaker_label(turn, speaker=speaker, names=names)
        text = str(turn.get("text") or "").strip()
        # Remove only an exact copy of the structured speaker label at the start.
        text = re.sub(r"^(?:" + re.escape(speaker) + r"\s*[:：]\s*)+", "", text)
        date, clock = time_parts(int(turn.get("ts_ms") or 0))
        if date and date != day:
            lines.append(f"{date} · 北京时间")
            day = date
        lines.append(f"{clock}  {label}：{text}")
    return "\n\n".join(lines)


def _dialogue_speaker_label(turn: dict[str, Any], *, speaker: str, names: dict[str, str]) -> str:
    if speaker == "agent_self":
        return "小欧"

    attribution = turn.get("speaker_attribution")
    if not isinstance(attribution, dict):
        attribution = {}
    if attribution.get("visibility") in {"ambiguous", "offscreen", "not_visible"}:
        return "未识别说话人"
    if speaker in {"unknown_speaker", "unknown", "用户", "0", ""}:
        return "未识别说话人"
    display_name = str(attribution.get("display_name") or "").strip()
    if display_name:
        return display_name
    return f"{names[speaker]}（{speaker}）" if names.get(speaker) else speaker


def render_chunk(item, *, names=None, seen=None, exclude_ids=()) -> str:
    semantic = str(item.get("semantic_summary") or "").strip()
    turns = [
        {**turn, "session_id": turn.get("session_id") or item.get("session_id") or ""}
        for turn in item.get("dialogue") or () if isinstance(turn, dict)
    ]
    if not semantic and not turns:
        semantic = str(item.get("summary") or "").strip()
    sections = []
    if item.get("summary_source") == "brain_fallback":
        sections.append("【事件】\n摘要暂缺")
        if not turns and semantic:
            sections.append("【旧版记录】\n" + semantic)
    elif semantic:
        sections.append(semantic if semantic.startswith("【") else "【事件】\n" + semantic)
    dialogue = render_dialogue(
        turns, names=names, seen=seen, exclude_ids=exclude_ids,
        initial_day=time_parts(int(item.get("start_ms") or 0))[0],
    )
    if dialogue:
        sections.append("【对话】\n" + dialogue)
    uncertainty = item.get("uncertainty") or ()
    if uncertainty:
        sections.append("【待确认】\n" + "\n".join(f"- {value}" for value in uncertainty))
    return "\n\n".join(sections)
