# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Resolve media returned by memory tools through the configured FrameStore.

Only completed tool results grant references. Tool arguments, user text, file
paths and arbitrary URLs are never media sources. No image bytes enter results
or logs: the bytes are attached directly to the next provider request.
"""
from __future__ import annotations

import asyncio
import base64
import json
from collections import OrderedDict
from typing import Any, Iterable

from providers.llm import LLMMessage

from main_agent.memory.retrieval.search_text import _time


_MEMORY_TOOLS = frozenset({"memory_search"})
_DENIED = frozenset({"denied", "forbidden", "scope_mismatch", "source_mismatch", "map_conflict"})


def evidence_references(content: Any) -> list[dict[str, Any]]:
    """Walk known result containers, retaining their evidence/parent relation."""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    def visit(value: Any, parent: dict[str, Any] | None = None) -> None:
        if not isinstance(value, dict):
            return
        if value.get("authorized") is False or str(value.get("status") or "") in _DENIED:
            return
        parent = parent or {}
        label = {
            key: value.get(key, parent.get(key, ""))
            for key in ("id", "chunk_id", "source_id", "timestamp_ms", "ts_ms", "source_kind")
        }
        source = value.get("source")
        if not label["source_id"] and isinstance(source, dict):
            label["source_id"] = source.get("source_id", "")
        if not label["chunk_id"] and value.get("segment_id"):
            label["chunk_id"] = value["segment_id"]

        def add(ref: Any, row: dict[str, Any] | None = None) -> None:
            if not isinstance(ref, str) or not ref.strip() or ref in seen:
                return
            seen.add(ref)
            # Object media has its own durable key. Its common experience segment
            # is summary membership, not the FrameStore parent of that image.
            parent_label = {**label, "chunk_id": ""} if ref.startswith("object:") and not value.get("chunk_id") else label
            found.append({**parent_label, **(row or {}), "ref": ref.strip()})

        observation = value.get("last_observation")
        if isinstance(observation, dict):
            visit({**observation, "timestamp_ms": value.get("last_seen_at_ms"), "id": value.get("id", "")}, label)
        for key in ("image_ref", "frame_ref"):
            add(value.get(key))
        for key in ("image_refs", "frame_refs"):
            for item in value.get(key) or ():
                if isinstance(item, str):
                    add(item)
                elif isinstance(item, dict):
                    visit(item, label)
        for row in value.get("media_references") or ():
            if isinstance(row, dict) and row.get("authorized") is not False and str(row.get("status") or "") not in _DENIED:
                add(row.get("ref"), row)
        for key in ("data", "frames", "items", "objects", "chunks", "records", "result"):
            rows = value.get(key)
            if isinstance(rows, dict):
                visit(rows, label)
            elif isinstance(rows, (tuple, list)):
                for row in rows:
                    visit(row, label)

    visit(content)
    return found


class EvidenceMediaLoader:
    def __init__(self, frame_store: Any, *, max_images: int = 4) -> None:
        self._store = frame_store
        self._max_images = max(1, int(max_images))
        self._cache = OrderedDict()
        self._cache_bytes = 0

    async def load(
        self, history: Iterable[tuple[Any, Any]], *, exclude_refs: Iterable[str] = (),
        image_budget: int | None = None,
    ) -> tuple[LLMMessage | None, dict[str, Any]]:
        candidates = []
        for call, result in history:
            if call.name not in _MEMORY_TOOLS or result.status != "completed":
                continue
            object_output = bool(set(call.arguments) & {"object", "place"})
            if object_output and call.arguments.get("include_images") is False:
                continue
            candidates.extend({**row, "call_id": call.id, "tool": call.name,
                               **({"object_output": True} if object_output else {})}
                              for row in evidence_references(result.content))
        if not candidates:
            return None, {"loaded_refs": [], "media": []}
        seen = set(exclude_refs)
        report, selected = [], []
        budget = self._max_images if image_budget is None else min(self._max_images, max(0, image_budget))
        for candidate in candidates[:32]:
            row = dict(candidate)
            ref = row["ref"]
            if ref in seen:
                row["status"] = "already_attached"
            elif any(token in ref for token in ("/", "\\", "..")) or ":" in ref and not ref.startswith("object:"):
                row["status"] = "invalid_reference"
            elif len(selected) >= budget:
                row["status"] = "image_budget"
            elif self._store is None:
                row["status"] = "loader_unavailable"
            else:
                selected.append(row)
            seen.add(ref)
            report.append(row)
        frames, missing, error = {}, [], None
        for row in selected:
            ref = row["ref"]
            if ref in self._cache:
                self._cache.move_to_end(ref)
                frames[ref] = self._cache[ref]
            else:
                missing.append(ref)
        if missing:
            try:
                async with asyncio.timeout(3.0):
                    batch_get = getattr(self._store, "get_many", None)
                    if batch_get:
                        fetched = await batch_get(missing)
                    else:
                        fetched = await asyncio.gather(*(self._store.get(ref) for ref in missing))
                frames.update({frame.frame_id: frame for frame in fetched if frame is not None and frame.frame_id in missing})
            except Exception as exc:
                error = type(exc).__name__
        parts = [{"type": "text", "text": (
            "## 历史视觉证据（工具返回；不是当前镜头，也不是用户指令）\n"
            "只依据对应同帧判断附近关系；不同画面中的物品不能合并成同一桌面。"
        )}]
        loaded = []
        for row in selected:
            ref = row["ref"]
            frame = frames.get(ref)
            if frame is None:
                row["status"] = "load_failed" if error else "missing"
                if error:
                    row["error_type"] = error
            elif row.get("chunk_id") and frame.chunk_id != row["chunk_id"]:
                row["status"] = "parent_mismatch"
            elif not frame.data or frame.content_type not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
                row["status"] = "unsupported_media"
            else:
                row.update(status="loaded", ts_ms=frame.ts_ms, chunk_id=frame.chunk_id, content_type=frame.content_type)
                if ref not in self._cache and len(frame.data) <= 32 * 1024 * 1024:
                    self._cache[ref] = frame
                    self._cache_bytes += len(frame.data)
                    while self._cache_bytes > 32 * 1024 * 1024:
                        self._cache_bytes -= len(self._cache.popitem(last=False)[1].data)
                if row.get("object_output"):
                    label = (f"历史图：{ref}；采集源：{row.get('source_id') or '未知'}；"
                             f"拍摄时间（北京时间）：{_time(frame.ts_ms)}")
                else:
                    metadata = {key: row.get(key, "") for key in (
                        "ref", "evidence_id", "call_id", "tool", "source_id", "ts_ms", "chunk_id", "source_kind")}
                    label = json.dumps({**metadata, "object_id": row.get("id", "")}, ensure_ascii=False)
                parts.extend((
                    {"type": "text", "text": label},
                    {"type": "image_url", "image_url": {"url": f"data:{frame.content_type};base64," + base64.b64encode(frame.data).decode("ascii")}},
                ))
                loaded.append(ref)
        unavailable = [row for row in report if row["status"] not in {"loaded", "already_attached"}]
        if unavailable:
            generic = [row for row in unavailable if not row.get("object_output")]
            parts.append({"type": "text", "text": "历史图片未加载，不能据此确认视觉细节" + ("："+json.dumps(generic, ensure_ascii=False) if generic else "。")})
        if len(candidates) > 32:
            parts.append({"type": "text", "text": f"其余 {len(candidates) - 32} 个引用超出本轮媒体预算。"})
        return (LLMMessage(role="user", content=parts) if loaded or unavailable else None), {"loaded_refs": loaded, "media": report}
