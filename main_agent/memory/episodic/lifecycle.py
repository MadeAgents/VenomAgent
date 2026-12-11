# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""One lifecycle for canonical interaction summaries and their source coverage.

``frame_keys`` and ``source_coverage`` moved to
``main_agent.runtime.content.memory.coverage``; they are re-exported here
for existing memory-internal imports."""
from __future__ import annotations

from typing import Any, Iterable
import json

from main_agent.runtime.content.memory.coverage import frame_keys, source_coverage  # noqa: F401

CONSOLIDATION_BATCH_SIZE = 8
SUMMARY_CONTEXT_LIMIT = 16


__all__ = ["frame_keys", "source_coverage", "pending_window", "consolidation_batches"]


def pending_window(rows: Iterable[dict[str, Any]], *, inflight_ids: Iterable[str] = (),
                   limit: int = SUMMARY_CONTEXT_LIMIT) -> tuple[list[dict], list[dict]]:
    latest: dict[str, dict] = {}
    for row in rows:
        key = str(row.get("chunk_id") or row.get("segment_id") or "")
        if not key:
            continue
        previous = latest.get(key)
        if previous is None or int(row.get("revision") or 1) >= int(previous.get("revision") or 1):
            latest[key] = row
    pending = sorted((r for r in latest.values() if not r.get("consolidated")),
                     key=lambda r: (int(r.get("end_ms") or 0), str(r.get("chunk_id") or r.get("segment_id"))))
    if len(pending) <= limit:
        return pending, []
    pinned_ids = set(inflight_ids)
    pinned = [r for r in pending if str(r.get("chunk_id") or r.get("segment_id")) in pinned_ids][:limit]
    # With no active request (for example during retry backoff), preserve the
    # oldest batch which will be retried, and the newest available context.
    if not pinned:
        pinned = pending[:min(CONSOLIDATION_BATCH_SIZE, limit)]
    pinned_keys = {str(r.get("chunk_id") or r.get("segment_id")) for r in pinned}
    tail = [r for r in pending if str(r.get("chunk_id") or r.get("segment_id")) not in pinned_keys]
    selected = pinned + (tail[-(limit-len(pinned)):] if limit > len(pinned) else [])
    selected_keys = {str(r.get("chunk_id") or r.get("segment_id")) for r in selected}
    return sorted(selected, key=lambda r: (int(r.get("end_ms") or 0), str(r.get("chunk_id") or r.get("segment_id")))), [
        r for r in pending if str(r.get("chunk_id") or r.get("segment_id")) not in selected_keys]
