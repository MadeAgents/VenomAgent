# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Durable, code-owned latest sightings for recognized people.

The legacy person_id column holds the resolved subject key in registry mode.
Observation JSON stores observed_at_ms, location (place, map_id, observer_pose,
pose_timestamp_ms, position_semantics) and source (session/frame/source IDs).
Time, location and source are replaced together, including an unknown location.
Existing timestamp-only databases migrate in place without inventing a position.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Iterable


class PersonPresenceStore:
    """Keep one monotonic latest observation per person.

    Presence is metadata rather than an LLM-managed fact, so consolidation and
    fact maintenance cannot rewrite or delete it.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(self._path, check_same_thread=False)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS person_presence (
                person_id TEXT PRIMARY KEY,
                last_seen_at_ms INTEGER NOT NULL
            )
            """
        )
        columns = {row[1] for row in self._connection.execute("PRAGMA table_info(person_presence)")}
        if "observation" not in columns:
            self._connection.execute("ALTER TABLE person_presence ADD COLUMN observation TEXT NOT NULL DEFAULT '{}'")
        self._connection.commit()

    def record(self, person_ids: Iterable[str], *, seen_at_ms: int,
               location: dict | None = None, source: dict | None = None) -> None:
        timestamp = int(seen_at_ms or 0)
        people = tuple(dict.fromkeys(
            str(person_id or "").strip()
            for person_id in person_ids
            if str(person_id or "").strip()
        ))
        if timestamp <= 0 or not people:
            return
        observation = json.dumps({
            "observed_at_ms": timestamp,
            "location": location or {"status": "unknown", "reason": "location_missing"},
            "source": source or {},
        }, ensure_ascii=False, allow_nan=False)
        with self._lock:
            self._connection.executemany(
                """
                INSERT INTO person_presence (person_id, last_seen_at_ms, observation)
                VALUES (?, ?, ?)
                ON CONFLICT(person_id) DO UPDATE SET
                    last_seen_at_ms = excluded.last_seen_at_ms,
                    observation = excluded.observation
                WHERE excluded.last_seen_at_ms > last_seen_at_ms
                    OR (excluded.last_seen_at_ms = last_seen_at_ms AND observation = '{}')
                """,
                ((person_id, timestamp, observation) for person_id in people),
            )
            self._connection.commit()

    def read(self, person_id: str) -> int:
        return int(self.read_observation(person_id).get("observed_at_ms") or 0)

    def read_observation(self, person_id: str) -> dict:
        clean_person_id = str(person_id or "").strip()
        if not clean_person_id:
            return {}
        with self._lock:
            row = self._connection.execute(
                "SELECT last_seen_at_ms, observation FROM person_presence WHERE person_id = ?",
                (clean_person_id,),
            ).fetchone()
        if not row:
            return {}
        return json.loads(row[1]) or {
            "observed_at_ms": int(row[0]),
            "location": {"status": "unknown", "reason": "legacy_timestamp_only"},
            "source": {},
        }

    def close(self) -> None:
        with self._lock:
            self._connection.close()
