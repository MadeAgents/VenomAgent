# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


class RecentChunkIndex:
    """Durable, rebuildable ordering index for chunks stored in Milvus."""

    def __init__(self, path: str | Path, *, namespace: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.namespace = str(namespace)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            self.path,
            timeout=5.0,
            check_same_thread=False,
        )
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA synchronous = NORMAL")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunk_recency (
                namespace TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                event_end_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                status TEXT NOT NULL,
                PRIMARY KEY (namespace, chunk_id)
            );

            CREATE INDEX IF NOT EXISTS idx_chunk_recency_latest
            ON chunk_recency (
                namespace,
                status,
                event_end_ms DESC,
                chunk_id DESC
            );

            CREATE TABLE IF NOT EXISTS chunk_recency_state (
                namespace TEXT PRIMARY KEY,
                initialized INTEGER NOT NULL,
                watermark_updated_at_ms INTEGER NOT NULL,
                dirty INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        state_columns = {
            str(row[1])
            for row in self._connection.execute(
                "PRAGMA table_info(chunk_recency_state)"
            ).fetchall()
        }
        if "dirty" not in state_columns:
            self._connection.execute(
                "ALTER TABLE chunk_recency_state ADD COLUMN dirty INTEGER NOT NULL DEFAULT 0"
            )
        self._connection.commit()

    def is_initialized(self) -> bool:
        with self._lock:
            row = self._connection.execute(
                "SELECT initialized FROM chunk_recency_state WHERE namespace = ?",
                (self.namespace,),
            ).fetchone()
        return bool(row and int(row[0]))

    def watermark(self) -> int:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT watermark_updated_at_ms
                FROM chunk_recency_state
                WHERE namespace = ? AND initialized = 1
                """,
                (self.namespace,),
            ).fetchone()
        return int(row[0]) if row else 0

    def needs_reconciliation(self) -> bool:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT dirty
                FROM chunk_recency_state
                WHERE namespace = ? AND initialized = 1
                """,
                (self.namespace,),
            ).fetchone()
        return bool(row and int(row[0]))

    def mark_dirty(self) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                UPDATE chunk_recency_state
                SET dirty = 1
                WHERE namespace = ? AND initialized = 1
                """,
                (self.namespace,),
            )

    def replace(self, rows: Iterable[Mapping[str, Any]]) -> None:
        normalized = [_normalize_row(row) for row in rows]
        normalized = [row for row in normalized if row[0]]
        watermark = max((row[2] for row in normalized), default=0)
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM chunk_recency WHERE namespace = ?",
                (self.namespace,),
            )
            self._connection.executemany(
                """
                INSERT INTO chunk_recency (
                    namespace, chunk_id, event_end_ms, updated_at_ms, status
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (self.namespace, chunk_id, event_end_ms, updated_at_ms, status)
                    for chunk_id, event_end_ms, updated_at_ms, status in normalized
                ],
            )
            self._connection.execute(
                """
                INSERT INTO chunk_recency_state (
                    namespace, initialized, watermark_updated_at_ms, dirty
                ) VALUES (?, 1, ?, 0)
                ON CONFLICT(namespace) DO UPDATE SET
                    initialized = 1,
                    watermark_updated_at_ms = excluded.watermark_updated_at_ms,
                    dirty = 0
                """,
                (self.namespace, watermark),
            )

    def apply(self, rows: Iterable[Mapping[str, Any]]) -> None:
        normalized = [_normalize_row(row) for row in rows]
        normalized = [row for row in normalized if row[0]]
        if not normalized:
            return
        max_updated_at_ms = max(row[2] for row in normalized)
        with self._lock, self._connection:
            self._connection.executemany(
                """
                INSERT INTO chunk_recency (
                    namespace, chunk_id, event_end_ms, updated_at_ms, status
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(namespace, chunk_id) DO UPDATE SET
                    event_end_ms = excluded.event_end_ms,
                    updated_at_ms = excluded.updated_at_ms,
                    status = excluded.status
                """,
                [
                    (self.namespace, chunk_id, event_end_ms, updated_at_ms, status)
                    for chunk_id, event_end_ms, updated_at_ms, status in normalized
                ],
            )
            self._connection.execute(
                """
                UPDATE chunk_recency_state
                SET watermark_updated_at_ms = MAX(watermark_updated_at_ms, ?),
                    dirty = 0
                WHERE namespace = ? AND initialized = 1
                """,
                (max_updated_at_ms, self.namespace),
            )

    def latest_ids(self, *, limit: int, offset: int = 0) -> list[str]:
        if limit <= 0:
            return []
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT chunk_id
                FROM chunk_recency
                WHERE namespace = ? AND status = 'active'
                ORDER BY event_end_ms DESC, chunk_id DESC
                LIMIT ? OFFSET ?
                """,
                (self.namespace, int(limit), max(0, int(offset))),
            ).fetchall()
        return [str(row[0]) for row in rows]

    def existing_ids(self, chunk_ids: Iterable[str]) -> set[str]:
        clean_ids = sorted({str(chunk_id).strip() for chunk_id in chunk_ids if str(chunk_id).strip()})
        if not clean_ids:
            return set()
        placeholders = ",".join("?" for _ in clean_ids)
        with self._lock:
            rows = self._connection.execute(
                f"SELECT chunk_id FROM chunk_recency WHERE namespace = ? AND chunk_id IN ({placeholders})",
                (self.namespace, *clean_ids),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def remove(self, chunk_ids: Iterable[str]) -> None:
        clean_ids = [str(chunk_id) for chunk_id in chunk_ids if str(chunk_id)]
        if not clean_ids:
            return
        with self._lock, self._connection:
            self._connection.executemany(
                "DELETE FROM chunk_recency WHERE namespace = ? AND chunk_id = ?",
                [(self.namespace, chunk_id) for chunk_id in clean_ids],
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()


def _normalize_row(row: Mapping[str, Any]) -> tuple[str, int, int, str]:
    return (
        str(row.get("id") or row.get("chunk_id") or "").strip(),
        int(row.get("event_end_ms") or 0),
        int(row.get("updated_at_ms") or 0),
        str(row.get("status") or "active").strip() or "active",
    )
