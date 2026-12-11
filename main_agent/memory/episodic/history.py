# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Immutable source records behind a revisable logical event summary."""
from __future__ import annotations

from typing import Any
import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from main_agent.memory.models import ChunkEntry, SegmentInput


class StaleSummaryContextError(RuntimeError):
    """The logical event changed after the summarizer read its base."""


class CurrentSummaryRequiredError(StaleSummaryContextError):
    """A rejected merge needs a fresh summary using only the current segment."""


class IncompleteSummaryError(RuntimeError):
    """Current-only facts are missing; retaining raw evidence is required."""


class MissingSummaryEvidenceError(RuntimeError):
    """A referenced immutable record is absent; retrying cannot restore it."""


class EvidenceHistoryStore:
    """Durable immutable records and manifests, outside Milvus VARCHAR limits."""

    def __init__(self, path: Path, *, namespace: str) -> None:
        self._namespace = namespace
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("CREATE TABLE IF NOT EXISTS evidence_objects "
                         "(namespace TEXT, ref TEXT, payload TEXT NOT NULL, "
                         "PRIMARY KEY (namespace, ref))")
        self._db.commit()

    def _put(self, payload: Any) -> str:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        ref = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self._db.execute("INSERT OR IGNORE INTO evidence_objects VALUES (?, ?, ?)",
                         (self._namespace, ref, text))
        return ref

    def put(self, records: Any) -> str:
        with self._lock, self._db:
            refs = [self._put(record) for record in records]
            return self._put({"records": refs})

    def _get(self, ref: str) -> Any:
        row = self._db.execute("SELECT payload FROM evidence_objects WHERE namespace=? AND ref=?",
                               (self._namespace, ref)).fetchone()
        if row is None:
            raise MissingSummaryEvidenceError(f"Missing immutable summary evidence: {ref}")
        return json.loads(row[0])

    def read(self, ref: str) -> list[dict[str, Any]]:
        with self._lock:
            return [self._get(key) for key in self._get(ref)["records"]]

    def put_payload(self, payload: dict[str, Any]) -> str:
        with self._lock, self._db:
            return self._put(payload)

    def read_payload(self, ref: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._get(ref))

    def close(self) -> None:
        with self._lock:
            self._db.close()


def summary_base(chunk: ChunkEntry | None) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id if chunk else "",
        "revision": chunk.revision if chunk else 0,
    }


def validate_summary_base(current: SegmentInput, previous: ChunkEntry | None) -> None:
    expected = current.refs.get("summary_base")
    if isinstance(expected, dict) and expected != summary_base(previous):
        raise StaleSummaryContextError("summary base changed; regenerate against the latest event")


def segment_history(
    segment: SegmentInput, *, start_ms: int | None = None, end_ms: int | None = None,
) -> list[dict[str, Any]]:
    start = int(segment.start_ms if start_ms is None else start_ms)
    end = int(segment.end_ms or segment.timestamp_ms) if end_ms is None else int(end_ms)
    clipped = start_ms is not None or end_ms is not None
    terminal = end >= int(segment.end_ms or segment.timestamp_ms)
    events = [dict(item) for item in segment.refs.get("segment_events") or ()
              if isinstance(item, dict) and start <= int(item.get("ts_ms") or 0)
              and (int(item.get("ts_ms") or 0) <= end if terminal else int(item.get("ts_ms") or 0) < end)]
    # Keep only source events and references, never another generated summary.
    return [{
        "chunk_id": segment.chunk_id, "start_ms": start, "end_ms": end,
        "events": events,
        "event_ids": [str(item) for item in segment.refs.get("event_ids") or ()] if not clipped
                     else [str(item.get("event_id") or "") for item in events],
        "source_frame_refs": [str(item[key]) for item in segment.refs.get("event_timeline") or ()
                              if item.get("kind") == "frame"
                              and (not clipped or start <= int(item.get("ts_ms") or 0)
                                   and (int(item.get("ts_ms") or 0) <= end if terminal else int(item.get("ts_ms") or 0) < end))
                              for key in ("ref", "capture_ref") if item.get(key)],
        "frame_ids": [str(item.get("id") or "") for item in segment.refs.get("frames") or ()
                      if isinstance(item, dict) and
                      (not clipped or start <= int(item.get("ts_ms") or 0) and
                       (int(item.get("ts_ms") or 0) <= end if terminal else int(item.get("ts_ms") or 0) < end))],
    }]


def chunk_history(chunk: ChunkEntry) -> list[dict[str, Any]]:
    if chunk.segment_history:
        return [{key: value for key, value in item.items() if key != "summary"}
                for item in chunk.segment_history]
    # A legacy checkpoint retains provenance without duplicating its summary.
    return [{"chunk_id": chunk.chunk_id, "start_ms": chunk.start_ms, "end_ms": chunk.end_ms,
             "kind": "legacy_checkpoint"}]


def merge_history(*groups: Any) -> list[dict[str, Any]]:
    records: dict[tuple[str, int, int], dict[str, Any]] = {}
    for group in groups:
        for item in group or ():
            if not isinstance(item, dict):
                continue
            key = (str(item.get("chunk_id") or ""), int(item.get("start_ms") or 0),
                   int(item.get("end_ms") or 0))
            records.setdefault(key, {k: v for k, v in item.items() if k != "summary"})
    return list(records.values())
