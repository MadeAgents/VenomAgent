# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
from typing import Any

from main_agent.memory.models import ChunkMergeDecision, SegmentInput

_ACTIONS = {"extend", "merge", "new", "split"}


def decision_from_segment(segment: SegmentInput) -> ChunkMergeDecision:
    """Read and validate the decision emitted by Brain's summary continuation."""
    refs = segment.refs if isinstance(segment.refs, dict) else {}
    payload = refs.get("chunk_merge")
    if not isinstance(payload, dict):
        return ChunkMergeDecision(reason="brain_merge_decision_missing")
    return parse_chunk_merge_decision(
        json.dumps(payload, ensure_ascii=False),
        current=segment,
        boundary_candidates_ms=boundary_candidates(segment),
    )


def parse_chunk_merge_decision(
    text: str,
    *,
    current: SegmentInput,
    boundary_candidates_ms: tuple[int, ...],
    boundary_time_map: dict[str, int] | None = None,
    primary_summary: str = "",
) -> ChunkMergeDecision:
    parsed = _json_object(text)
    if parsed is None:
        return ChunkMergeDecision(reason="invalid_json")
    if isinstance(parsed.get("chunk_merge"), dict):
        parsed = {**parsed, **parsed["chunk_merge"]}

    action = str(parsed.get("action") or "new").strip().lower()
    if action not in _ACTIONS:
        return ChunkMergeDecision(reason=f"invalid_action:{action or '<empty>'}")

    reason = str(parsed.get("reason") or "").strip()
    summary = str(parsed.get("summary") or "").strip()
    if action in {"merge", "split"} and not summary:
        summary = str(primary_summary or "").strip()
    next_summary = str(
        parsed.get("next_event_summary")
        or parsed.get("new_event_summary")
        or ""
    ).strip()
    boundary_ms = _int(parsed.get("boundary_ms"))
    if not boundary_ms and boundary_time_map:
        boundary_ms = int(
            boundary_time_map.get(str(parsed.get("boundary_time") or "").strip(), 0)
        )

    if action == "merge" and not summary:
        return ChunkMergeDecision(reason="merge_missing_summary")
    if action == "split":
        valid_boundaries = set(boundary_candidates_ms)
        if (
            not summary
            or not next_summary
            or boundary_ms not in valid_boundaries
            or boundary_ms <= int(current.start_ms or 0)
            or boundary_ms >= int(current.end_ms or current.timestamp_ms or 0)
        ):
            return ChunkMergeDecision(reason="invalid_split_payload")

    return ChunkMergeDecision(
        action=action,  # type: ignore[arg-type]
        reason=reason,
        summary=summary,
        boundary_ms=boundary_ms if action == "split" else 0,
        next_event_summary=next_summary if action == "split" else "",
    )


def boundary_candidates(segment: SegmentInput) -> tuple[int, ...]:
    refs = segment.refs if isinstance(segment.refs, dict) else {}
    values = refs.get("boundary_candidates_ms") or []
    if not isinstance(values, list):
        return ()
    start_ms = int(segment.start_ms or 0)
    end_ms = int(segment.end_ms or segment.timestamp_ms or 0)
    return tuple(sorted({
        candidate
        for item in values
        if (candidate := _int(item)) > start_ms and candidate < end_ms
    }))


def segment_media_spans(segment: SegmentInput) -> list[dict[str, Any]]:
    refs = segment.refs if isinstance(segment.refs, dict) else {}
    raw = refs.get("media_spans")
    if isinstance(raw, list):
        spans = [_normalized_span(item) for item in raw if isinstance(item, dict)]
        spans = [item for item in spans if item is not None]
        if spans:
            return [dict(item) for item in spans]

    media_id = str(
        refs.get("media_id")
        or refs.get("video_id")
        or refs.get("source_id")
        or segment.session_id
        or ""
    ).strip()
    start_ms = int(segment.start_ms or 0)
    end_ms = int(segment.end_ms or segment.timestamp_ms or start_ms)
    if not media_id or end_ms <= start_ms:
        return []
    return [{"media_id": media_id, "start_ms": start_ms, "end_ms": end_ms}]


def clip_media_spans(
    spans: list[dict[str, Any]],
    *,
    start_ms: int,
    end_ms: int,
) -> list[dict[str, Any]]:
    clipped: list[dict[str, Any]] = []
    for raw in spans:
        span = _normalized_span(raw)
        if span is None:
            continue
        clipped_start = max(int(span["start_ms"]), int(start_ms))
        clipped_end = min(int(span["end_ms"]), int(end_ms))
        if clipped_end > clipped_start:
            clipped.append({
                "media_id": span["media_id"],
                "start_ms": clipped_start,
                "end_ms": clipped_end,
            })
    return merge_media_spans(clipped)


def merge_media_spans(*groups: Any) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for group in groups:
        for raw in group or ():
            span = _normalized_span(raw)
            if span is not None:
                spans.append(span)
    spans.sort(key=lambda item: (str(item["media_id"]), int(item["start_ms"]), int(item["end_ms"])))
    merged: list[dict[str, Any]] = []
    for span in spans:
        if (
            merged
            and merged[-1]["media_id"] == span["media_id"]
            and int(span["start_ms"]) <= int(merged[-1]["end_ms"])
        ):
            merged[-1]["end_ms"] = max(int(merged[-1]["end_ms"]), int(span["end_ms"]))
        else:
            merged.append(dict(span))
    return merged


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match is None:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _normalized_span(value: dict[str, Any]) -> dict[str, Any] | None:
    media_id = str(value.get("media_id") or "").strip()
    start_ms = _int(value.get("start_ms"))
    end_ms = _int(value.get("end_ms"))
    if not media_id or end_ms <= start_ms:
        return None
    return {"media_id": media_id, "start_ms": start_ms, "end_ms": end_ms}


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
