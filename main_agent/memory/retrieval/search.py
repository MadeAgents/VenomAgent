# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Standalone entity/time retrieval. Nothing here registers an Agent tool.

    service = MemorySearch(memory_backend)
    result = await service.search({"object": "绿色本子"})

memory_backend is the factory-owned MemoryBackend. Brain tools use MemoryService.search.
Object-only callers may instead supply object_store=SQLiteObjectMemoryStore(...).
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from main_agent.memory.retrieval.hybrid import HybridRecall
from main_agent.memory.storage.objects import ObjectQuery, async_object_store, object_text
from main_agent.memory.contracts import MemoryBackendPort

BEIJING = timezone(timedelta(hours=8))


def iso_time(value: int) -> str:
    return datetime.fromtimestamp(value / 1000, BEIJING).isoformat(timespec="milliseconds")


def _timestamp(value: Any) -> int:
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("time values must be ISO 8601 date-times with a timezone")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid ISO 8601 date-time") from exc
    if parsed.tzinfo is None or parsed.microsecond % 1000:
        raise ValueError("time values require a timezone and at most millisecond precision")
    delta = parsed - datetime(1970, 1, 1, tzinfo=timezone.utc)
    result = delta.days * 86400000 + delta.seconds * 1000 + delta.microseconds // 1000
    if result < 0:
        raise ValueError("time values must not precede the Unix epoch")
    return result


@dataclass(frozen=True)
class SearchRequest:
    kind: str
    name: str
    start_ms: int
    end_ms: int
    explicit_start: bool
    coordinates: dict | None = None

    @classmethod
    def parse(cls, arguments: dict, *, now_ms: int):
        if not isinstance(arguments, dict) or set(arguments) - {"object", "person", "place", "query", "time", "include_images"}:
            raise ValueError("only object, person, place, query, time and include_images are accepted")
        entities = set(arguments) & {"object", "person", "place", "query"}
        if len(entities) > 1 or (not entities and "time" not in arguments):
            raise ValueError("provide one of object, person, place or query, or time alone")
        kind = entities.pop() if entities else "chunks"
        if "include_images" in arguments:
            if not isinstance(arguments["include_images"], bool):
                raise ValueError("include_images must be a boolean")
            if kind not in {"object", "place"}:
                raise ValueError("include_images is only supported for object/place queries")
        name = arguments[kind] if kind != "chunks" else ""
        coordinates = None
        if kind == "place" and isinstance(name, dict):
            if set(name) - {"x", "y", "radius_m", "map_id", "coordinate_frame", "name"}:
                raise ValueError("unknown coordinate place field")
            coordinates = dict(name)
            coordinates.setdefault("radius_m", 1.5)
            coordinates.setdefault("coordinate_frame", "map")
            for key in ("x", "y", "radius_m"):
                value = coordinates.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"place.{key} must be a finite number")
            if coordinates["radius_m"] <= 0:
                raise ValueError("place.radius_m must be positive")
            for key in ("map_id", "coordinate_frame", "name"):
                if key in coordinates:
                    value = coordinates[key]
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"place.{key} must be a nonempty string")
                    coordinates[key] = value.strip()
            name = coordinates.get("name", "coordinates")
        if kind != "chunks" and (not isinstance(name, str) or not name.strip()):
            raise ValueError(f"{kind} must be a nonempty string")
        window = arguments.get("time", {})
        if "time" in arguments and (not isinstance(window, dict) or not window):
            raise ValueError("omit time or provide start and/or end")
        if set(window) - {"start", "end"}:
            raise ValueError("time accepts only start and end")
        start = _timestamp(window["start"]) if "start" in window else 0
        end = _timestamp(window["end"]) if "end" in window else now_ms
        if start >= end:
            raise ValueError("time start must precede end")
        return cls(kind, name.strip(), start, end, "start" in window, coordinates)

    def time_result(self):
        return {"start": iso_time(self.start_ms) if self.explicit_start else None,
                "end": iso_time(self.end_ms)}

    def overlaps(self, row):
        start, end = row.get("start_ms"), row.get("end_ms")
        return (isinstance(start, int) and isinstance(end, int) and 0 < start <= end
                and end >= self.start_ms and start < self.end_ms)


class MemorySearch:
    def __init__(self, memory: MemoryBackendPort | None = None, *, object_store=None, embedding=None,
                 clock_ms: Callable[[], int] | None = None, result_limit=10,
                 object_scan_limit=2048, person_page_limit=100, timeout_sec=30.0,
                 dense_threshold=0.35):
        if min(result_limit, object_scan_limit, person_page_limit, timeout_sec) <= 0:
            raise ValueError("limits and timeout must be positive")
        self.memory = memory
        self.object_store = async_object_store(object_store if object_store is not None else memory.object_store if memory is not None else None)
        self.clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self.result_limit = result_limit
        self.object_scan_limit = object_scan_limit
        self.person_page_limit = person_page_limit
        self.timeout_sec = timeout_sec
        self.dense_threshold = dense_threshold
        self.recall = HybridRecall(embedding, dense_threshold=dense_threshold)

    async def search(self, arguments: dict) -> dict:
        try:
            request = SearchRequest.parse(arguments, now_ms=self.clock_ms())
        except (ValueError, TypeError, OverflowError) as exc:
            return {"status": "error", "error_type": "invalid_request", "error": str(exc)}
        is_chunks = request.kind in {"query", "chunks"}
        result = {"type": "chunks" if is_chunks else request.kind, "status": "ok",
                  "resolved": {"query": request.name} if is_chunks else {"name": request.name},
                  "time": request.time_result(), "data": {}, "truncated": False}
        try:
            data = await asyncio.wait_for(
                self._chunks(request) if is_chunks else
                self._person(request) if request.kind == "person" else self._objects(request),
                self.timeout_sec)
            return {**result, **data}
        except Exception as exc:
            # Do not expose endpoint URLs or provider credentials in model output.
            return {**result, "status": "error", "error_type": type(exc).__name__,
                    "error": "memory_search backend failed"}

    async def _chunks(self, request):
        if self.memory is None:
            raise RuntimeError("chunk search requires a MemoryBackend backend")
        mode = "dense" if request.kind == "query" else "recent"
        page = await self.memory.search_for_brain({
            "query": request.name, "scope": "chunk", "retrieval": mode,
            "start_ms": request.start_ms, "end_ms": request.end_ms,
            "limit": self.result_limit, "min_score": self.dense_threshold,
        })
        if page.get("error"):
            return {"status": "error", "error_type": page.get("error_type", "backend_error"),
                    "error": "chunk search backend rejected the request", "data": {"chunks": []}}
        chunks = []
        for row in page.get("chunks") or []:
            item = {"id": row["chunk_id"], "start": iso_time(row["start_ms"]),
                    "end": iso_time(row["end_ms"]), "summary": row.get("summary", ""),
                    "frame_ids": row.get("frame_ids", []),
                    "overlaps_boundary": row["start_ms"] < request.start_ms or row["end_ms"] >= request.end_ms}
            for key in ("semantic_summary", "dialogue", "source_chunk_ids", "media_spans"):
                if key in row:
                    item[key] = row[key]
            if mode == "dense":
                item["score"] = row["score"]
            chunks.append(item)
        return {"status": "ok" if chunks else "no_match", "data": {"chunks": chunks},
                "truncated": bool(page.get("truncated")),
                "diagnostics": {"retrieval": mode, "sort": "similarity" if mode == "dense" else "recent"},
                "instruction": "结果是历史片段，摘要不是逐字原话；跨边界片段不表示其中所有事件都发生在查询范围内。"}

    async def _objects(self, request):
        store = self.object_store
        if store is None:
            return {"status": "disabled", "data": {"objects": []}}
        coordinates = request.coordinates
        if coordinates is not None:
            configured_map = getattr(store.config, "map_id", "")
            map_id = coordinates.get("map_id") or configured_map
            if not map_id or (configured_map and map_id != configured_map):
                return {"status": "error", "error_type": "invalid_request",
                        "error": "coordinate search requires the current map_id", "data": {"objects": []}}
            coordinates = {**coordinates, "map_id": map_id}
        remote_recall = request.kind == "object" and getattr(store, "semantic_search", False)
        page = await store.search(ObjectQuery(
            start_ms=request.start_ms, end_ms=request.end_ms,
            limit=self.result_limit if remote_recall else self.object_scan_limit,
            text_query=request.name if remote_recall else None, dense_threshold=self.dense_threshold,
            location_text=request.name if request.kind == "place" and coordinates is None else None,
            coordinates=coordinates))
        rows, diagnostics = page["records"], page.get("diagnostics", {})
        if request.kind == "object" and not remote_recall:
            documents = [object_text(row) for row in rows]
            ranked, diagnostics = await self.recall.rank(request.name, documents)
            rows = [{**rows[hit["index"]], "match": {"status": "candidate", "requires_confirmation": True,
                     "retrieval": {key: value for key, value in hit.items() if key != "index"}}} for hit in ranked]
        objects = rows[:self.result_limit]
        if coordinates is not None:
            for row in objects:
                from main_agent.memory.objects.model import observation_location
                location = observation_location(row)
                pose = location.get("observer_pose") or location["pose"]
                row.update(distance_m=math.hypot(float(pose["x_m"]) - coordinates["x"],
                                                float(pose["y_m"]) - coordinates["y"]),
                           position_basis="observer_pose")
        scan_truncated = bool(page["truncated"] and not remote_recall)
        partial = (scan_truncated or page.get("incomplete", False) or diagnostics.get("incomplete", False)
                   or diagnostics.get("dense") == "unavailable" or diagnostics.get("truncated", False))
        return {"status": "partial" if partial else "ok" if objects else "no_match",
                "resolved": coordinates or {"name": request.name}, "data": {"objects": objects},
                "truncated": bool(page["truncated"] or len(rows) > self.result_limit or diagnostics.get("truncated")),
                "diagnostics": {"retrieval": diagnostics, "scan_truncated": scan_truncated,
                                "incomplete": bool(page.get("incomplete", False))},
                "instruction": "结果是当前保留的物品快照，不保证物品仍在场。时间筛选依据最近保存的证据时间，不能还原完整历史；过去的变化请查询 chunks。最近看到的时间可能因刷新间隔而滞后。需要确认是否为同一物品时，结合可用的当前与历史图片核对；不能仅凭相似度确认。所有者来自用户声明。"
                               + ("坐标是采集时机器人所在位置，不是物品精确坐标。" if coordinates else "")}

    async def _person(self, request):
        if self.memory is None:
            raise RuntimeError("person search requires a MemoryBackend backend")
        intent = {"person": request.name, "time": {
            "start": iso_time(request.start_ms), "end": iso_time(request.end_ms)}, "limit": 30}
        chunks, facts, sources, cursors = {}, {}, {}, set()
        identity = {}
        has_more = False
        for _ in range(self.person_page_limit):
            page = await self.memory.search_for_brain(intent)
            if page.get("error"):
                return {"status": "error", "error_type": page.get("error_type", "backend_error"),
                        "error": "person search backend rejected the request", "data": {"memories": [], "chunks": []}}
            match = page.get("identity") or {}
            if match.get("status") != "resolved":
                return {"status": "ambiguous" if match.get("status") == "ambiguous" else "unresolved",
                        "resolved": match, "data": {"memories": [], "chunks": []}}
            if not match.get("subject_id"):
                raise RuntimeError("resolved identity is missing its subject ID")
            if identity and identity.get("subject_id") != match.get("subject_id"):
                raise RuntimeError("person identity changed while reading pages")
            if not identity:
                identity = match
            for fact in page.get("person_facts") or []:
                facts[fact.get("fact_id") or fact.get("text")] = fact
            for chunk in page.get("chunks") or []:
                if not request.overlaps(chunk):
                    continue
                chunks[chunk["chunk_id"]] = chunk
                # Do not map every merged source ID to the merged time range:
                # an old source may fall outside the requested window.
                history = chunk.get("segment_history") or [chunk]
                for segment in history:
                    if segment.get("chunk_id"):
                        sources[segment["chunk_id"]] = segment
            has_more = bool(page.get("has_more"))
            if not has_more:
                break
            cursor = page.get("cursor")
            if not cursor or cursor in cursors:
                raise RuntimeError("invalid person pagination")
            cursors.add(cursor)
            intent = {**intent, "person": identity["subject_id"], "cursor": cursor}
        memories, undated = [], 0
        for fact in facts.values():
            refs = fact.get("sources") or []
            known = [sources[s["source_id"]] for s in refs
                     if s.get("source_type") == "chunk" and s.get("source_id") in sources]
            # Person facts are independent of the chunk time window. Known
            # source dates enrich provenance; missing/out-of-range sources
            # must never suppress a fact or turn a successful search partial.
            evidence = [s for s in known if isinstance(s.get("start_ms"), int)
                        and isinstance(s.get("end_ms"), int) and 0 < s["start_ms"] <= s["end_ms"]]
            if not evidence:
                undated += 1
            memories.append({"id": fact.get("fact_id", ""), "text": fact.get("text", ""),
                             "source_refs": refs, "time_status": "known" if evidence else "unknown",
                             "evidence": [{"chunk_id": s["chunk_id"], "start": iso_time(s["start_ms"]),
                                           "end": iso_time(s["end_ms"])} for s in evidence]})
        ordered = sorted(chunks.values(), key=lambda c: (c["end_ms"], c["chunk_id"]), reverse=True)
        chunk_results = [{"id": c["chunk_id"], "start": iso_time(c["start_ms"]),
                          "end": iso_time(c["end_ms"]), "summary": c.get("summary", ""),
                          "frame_ids": c.get("frame_ids", []),
                          "overlaps_boundary": c["start_ms"] < request.start_ms or c["end_ms"] >= request.end_ms}
                         for c in ordered[:self.result_limit]]
        return {"status": "partial" if has_more else "ok" if memories or ordered else "no_match",
                "resolved": identity,
                "data": {"memories": memories, "chunks": chunk_results},
                "truncated": has_more or len(ordered) > self.result_limit,
                "diagnostics": {"scan_truncated": has_more, "memories_with_unknown_time": undated},
                "instruction": "人物事实完整返回，不受时间或 chunks 条数限制；time 只筛选 chunks。"
                               "人物事实不表示发生于查询时段；跨边界片段不表示其中所有事件都发生在查询范围内。"}


