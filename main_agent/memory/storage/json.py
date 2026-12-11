# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Optional lexical JSON memory backend for isolated embedded sessions."""

from __future__ import annotations

import json
import hashlib
import math
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from main_agent.memory.episodic.chunk_merge import clip_media_spans, merge_media_spans, segment_media_spans
from main_agent.memory.episodic.history import chunk_history, merge_history, segment_history, validate_summary_base
from main_agent.memory.models import (
    ChunkEntry,
    ChunkMergeDecision,
    IdentityMemory,
    SegmentInput,
    compose_chunk_summary,
    format_time_text,
    now_ms,
)


class LocalJsonMemoryStore:
    """JSONL-backed chunk store with adaptive logical-event merging and search."""

    def __init__(self, root_path: str | Path, *, embedding_client: Any | None = None) -> None:
        self.root = Path(root_path)
        self.root.mkdir(parents=True, exist_ok=True)
        self._chunks_path = self.root / "chunks.jsonl"
        self._facts_path = self.root / "facts.jsonl"
        self._identities_path = self.root / "identities.json"
        self._identities: dict[str, dict[str, Any]] = {}
        self._chunks: list[dict[str, Any]] = []
        self._facts: list[dict[str, Any]] = []
        self._chunk_embedding = embedding_client
        self._load()

    # ── write path used by MemoryBackend.ingest_segment_summary ──────────

    async def append_chunk(self, segment: SegmentInput) -> list[str]:
        """Persist one sealed Brain segment as a searchable chunk row."""
        dialogue = _segment_dialogue(segment)
        row = {
            "chunk_id": segment.chunk_id,
            "session_id": segment.session_id,
            "start_ms": int(segment.start_ms or 0),
            "end_ms": int(segment.end_ms or segment.timestamp_ms or 0),
            "timestamp_ms": int(segment.timestamp_ms or segment.end_ms or 0),
            "timestamp": format_time_text(segment.timestamp_ms or segment.end_ms or now_ms()),
            "summary": compose_chunk_summary(
                dialogue=dialogue,
                semantic_summary=segment.summary,
            ),
            "semantic_summary": str(segment.summary or "").strip(),
            "summary_source": segment.summary_source,
            "people": list(segment.people),
            "uncertainty": list(segment.uncertainty),
            "dialogue": _segment_dialogue(segment),
            "consolidated": False,
            "status": "active",
            "source_chunk_ids": [segment.chunk_id],
            "media_spans": segment_media_spans(segment),
            "frame_ids": _segment_frame_ids(segment),
            "merge_action": "new",
            "revision": 1,
            "segment_history": segment_history(segment),
            "created_at_ms": now_ms(),
        }
        existing = _find_chunk(self._chunks, segment.chunk_id)
        if existing is not None:
            row["created_at_ms"] = existing.get("created_at_ms", row["created_at_ms"])
            existing.clear()
            existing.update(row)
            self._persist_chunks()
            return [str(self._chunks_path)]
        self._chunks.append(row)
        with self._chunks_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return [str(self._chunks_path)]

    async def apply_chunk_merge(
        self,
        previous: ChunkEntry,
        current: SegmentInput,
        decision: ChunkMergeDecision,
    ) -> tuple[ChunkEntry, ...]:
        if decision.action == "new":
            return ()
        previous_row = _find_chunk(self._chunks, previous.chunk_id)
        current_row = _find_chunk(self._chunks, current.chunk_id)
        if previous_row is None or current_row is None:
            return ()
        validate_summary_base(current, _chunk_entry(previous_row))

        previous_sources = _dedupe(
            list(previous_row.get("source_chunk_ids") or [previous.chunk_id])
        )
        previous_spans = list(previous_row.get("media_spans") or [])
        current_spans = list(current_row.get("media_spans") or segment_media_spans(current))
        current_frames = _segment_frames(current)
        people = _dedupe([*list(previous_row.get("people") or []), *list(current.people)])
        current_uncertainty = _dedupe(list(current.uncertainty))[:3]
        uncertainty = (
            current_uncertainty
            if decision.action in {"extend", "merge"}
            else _dedupe([
                *list(previous_row.get("uncertainty") or []),
                *current_uncertainty,
            ])[:3]
        )
        dialogue = _merge_dialogue(
            list(previous_row.get("dialogue") or []),
            _segment_dialogue(current),
        )
        semantic_summary = (
            str(previous_row.get("semantic_summary") or previous_row.get("summary") or "").strip()
            if decision.action == "extend"
            else str(decision.summary or "").strip()
        )
        if decision.action in {"extend", "merge"}:
            previous_row.update({
                "end_ms": int(current.end_ms or current.timestamp_ms or 0),
                "timestamp_ms": int(current.end_ms or current.timestamp_ms or 0),
                "timestamp": format_time_text(current.end_ms or current.timestamp_ms),
                "summary": compose_chunk_summary(
                    dialogue=dialogue,
                    semantic_summary=semantic_summary,
                ),
                "semantic_summary": semantic_summary,
                "people": people,
                "uncertainty": uncertainty,
                "dialogue": dialogue,
                "consolidated": False,
                "source_chunk_ids": _dedupe([*previous_sources, current.chunk_id]),
                "media_spans": merge_media_spans(previous_spans, current_spans),
                "frame_ids": _dedupe([
                    *list(previous_row.get("frame_ids") or []),
                    *[str(item["id"]) for item in current_frames],
                ]),
                "merge_action": decision.action,
                "revision": int(previous_row.get("revision") or 1) + 1,
                "segment_history": merge_history(
                    chunk_history(_chunk_entry(previous_row)), segment_history(current),
                ),
            })
            current_row.update({
                "status": "merged",
                "merged_into": previous.chunk_id,
                "merge_action": decision.action,
            })
            self._persist_chunks()
            return (_chunk_entry(previous_row),)

        if decision.action != "split":
            return ()
        boundary = int(decision.boundary_ms)
        previous_row.update({
            "end_ms": boundary,
            "timestamp_ms": boundary,
            "timestamp": format_time_text(boundary),
            "summary": compose_chunk_summary(
                dialogue=_merge_dialogue(
                    list(previous_row.get("dialogue") or []),
                    [item for item in _segment_dialogue(current) if int(item.get("ts_ms") or 0) < boundary],
                ),
                semantic_summary=decision.summary,
            ),
            "semantic_summary": str(decision.summary or "").strip(),
            "people": people,
            "uncertainty": uncertainty,
            "dialogue": _merge_dialogue(
                list(previous_row.get("dialogue") or []),
                [item for item in _segment_dialogue(current) if int(item.get("ts_ms") or 0) < boundary],
            ),
            "consolidated": False,
            "source_chunk_ids": _dedupe([*previous_sources, current.chunk_id]),
            "media_spans": merge_media_spans(
                previous_spans,
                clip_media_spans(
                    current_spans,
                    start_ms=int(current.start_ms or 0),
                    end_ms=boundary,
                ),
            ),
            "frame_ids": _dedupe([
                *list(previous_row.get("frame_ids") or []),
                *[
                    str(item["id"])
                    for item in current_frames
                    if int(item["ts_ms"]) < boundary
                ],
            ]),
            "merge_action": "split",
            "revision": int(previous_row.get("revision") or 1) + 1,
            "segment_history": merge_history(
                chunk_history(_chunk_entry(previous_row)), segment_history(current, end_ms=boundary),
            ),
        })
        current_row.update({
            "start_ms": boundary,
            "summary": compose_chunk_summary(
                dialogue=[
                    item for item in _segment_dialogue(current)
                    if int(item.get("ts_ms") or 0) >= boundary
                ],
                semantic_summary=decision.next_event_summary,
            ),
            "semantic_summary": str(decision.next_event_summary or "").strip(),
            "dialogue": [
                item for item in _segment_dialogue(current)
                if int(item.get("ts_ms") or 0) >= boundary
            ],
            "frame_ids": [
                str(item["id"])
                for item in current_frames
                if int(item["ts_ms"]) >= boundary
            ],
            "source_chunk_ids": [current.chunk_id],
            "media_spans": clip_media_spans(
                current_spans,
                start_ms=boundary,
                end_ms=int(current.end_ms or current.timestamp_ms or boundary),
            ),
            "merge_action": "split",
            "revision": 1,
            "segment_history": segment_history(current, start_ms=boundary),
            "consolidated": False,
        })
        self._persist_chunks()
        return (_chunk_entry(previous_row), _chunk_entry(current_row))

    async def count_unconsolidated_chunks(self, *args: Any, **kwargs: Any) -> int:
        del args, kwargs
        return sum(
            1
            for row in self._chunks
            if row.get("status", "active") == "active" and not row.get("consolidated")
        )

    async def get_stats(self) -> dict[str, Any]:
        return {
            "store": "local_json",
            "path": str(self.root),
            "chunks": sum(
                row.get("status", "active") == "active"
                for row in self._chunks
            ),
            "physical_chunks": len(self._chunks),
            "active_facts": len(self._facts),
            "inactive_facts": 0,
            "person_identities": 0,
            "frames": sum(
                len(row.get("frame_ids") or [])
                for row in self._chunks
                if row.get("status", "active") == "active"
            ),
        }

    async def debug_list_rows(
        self, *, kind: str = "", status: str = "", person_id: str = "", limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Read-only, JSON-friendly rows for the debug UI; rereads the files on every call."""
        clean_kind = str(kind or "").strip().lower()
        clean_status = str(status or "").strip().lower()
        clean_person = str(person_id or "").strip()
        if clean_kind and clean_kind not in {"fact", "chunk", "frame", "person_identity", "memory_hour", "memory_day"}:
            raise ValueError("unsupported memory kind")
        if clean_status and clean_status not in {"active", "inactive", "merged"}:
            raise ValueError("status must be active, inactive, or merged")
        self._load()
        rows: list[dict[str, Any]] = []
        if clean_kind in {"", "chunk"}:
            for row in self._chunks:
                people = [str(item) for item in row.get("people") or [] if item]
                summary = str(row.get("summary") or "")
                rows.append({
                    "id": str(row.get("chunk_id") or ""), "kind": "chunk",
                    "status": str(row.get("status") or "active"), "person_ids": people,
                    "chunk_id": str(row.get("chunk_id") or ""), "text": summary, "summary": summary,
                    "created_at_ms": int(row.get("created_at_ms") or 0),
                    "updated_at_ms": int(row.get("created_at_ms") or 0),
                    "event_start_ms": int(row.get("start_ms") or 0),
                    "event_end_ms": int(row.get("end_ms") or 0), "payload": row,
                })
        if clean_kind in {"", "fact"}:
            for row in self._facts:
                owner = str(row.get("person_id") or "")
                rows.append({
                    "id": str(row.get("id") or ""), "kind": "fact", "status": "active",
                    "person_ids": [owner] if owner else [], "chunk_id": "",
                    "text": str(row.get("text") or ""), "summary": "", "created_at_ms": 0,
                    "updated_at_ms": 0, "event_start_ms": 0, "event_end_ms": 0, "payload": row,
                })
        if clean_kind in {"", "person_identity"}:
            for owner, identity in self._identities.items():
                payload = identity if isinstance(identity, dict) else {}
                rows.append({
                    "id": f"person_identity:{owner}", "kind": "person_identity", "status": "active",
                    "person_ids": [str(owner)], "chunk_id": "", "text": str(payload.get("description") or ""),
                    "summary": "", "created_at_ms": 0, "updated_at_ms": int(payload.get("formed_at_ms") or 0),
                    "event_start_ms": 0, "event_end_ms": 0, "payload": payload,
                    "name": str(payload.get("name") or ""), "description": str(payload.get("description") or ""),
                    "confidence": float(payload.get("confidence") or 0.0),
                    "formed_at_ms": int(payload.get("formed_at_ms") or 0),
                })
        if clean_status:
            rows = [row for row in rows if row["status"] == clean_status]
        if clean_person:
            rows = [row for row in rows if clean_person in row["person_ids"]]
        rows.sort(key=lambda row: (row["event_end_ms"] or row["updated_at_ms"], row["id"]), reverse=True)
        return rows[:min(max(int(limit), 1), 500)]

    # ── read path used by MemoryBackend.retrieve ─────────────────────────

    async def read_chunks(self, *, limit: int = 8) -> tuple[ChunkEntry, ...]:
        chunks = tuple(
            _chunk_entry(row)
            for row in self._chunks
            if row.get("status", "active") == "active"
        )
        if limit and limit > 0:
            return chunks[-limit:]
        return chunks

    async def read_chunks_by_ids(self, chunk_ids: list[str]) -> tuple[ChunkEntry, ...]:
        wanted = set(chunk_ids)
        return tuple(_chunk_entry(row) for row in self._chunks
                     if row.get("chunk_id") in wanted and row.get("status", "active") == "active")

    async def read_chunks_for_session(
        self,
        session_id: str,
        *,
        limit: int = 8,
        start_ms: int = 0,
        end_ms: int = 0,
    ) -> tuple[ChunkEntry, ...]:
        chunks = tuple(
            chunk
            for chunk in await self.read_chunks(limit=0)
            if chunk.session_id == str(session_id or "")
            and (start_ms <= 0 or chunk.end_ms >= start_ms)
            and (end_ms <= 0 or chunk.start_ms <= end_ms)
        )
        if limit and limit > 0:
            return chunks[-limit:]
        return chunks

    async def read_person_facts(self, person_id: str, *, limit: int) -> tuple[str, ...]:
        rows = [
            str(row.get("text") or "")
            for row in self._facts
            if str(row.get("person_id") or "") == str(person_id)
        ]
        return tuple(rows[: max(0, int(limit))])

    async def read_person_identity(self, person_id: str) -> IdentityMemory | None:
        value = self._identities.get(person_id)
        return IdentityMemory(**value) if value is not None else None

    async def upsert_person_identity(self, person_id: str, identity: IdentityMemory) -> None:
        self._identities[person_id] = asdict(identity)
        temporary = self._identities_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._identities, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self._identities_path)

    async def read_general_facts(self, *, limit: int) -> tuple[str, ...]:
        rows = [
            str(row.get("text") or "")
            for row in self._facts
            if not str(row.get("person_id") or "")
        ]
        return tuple(rows[: max(0, int(limit))])

    async def read_person_fact_records(self, person_id: str) -> tuple[dict[str, Any], ...]:
        return tuple(dict(row) for row in self._facts if str(row.get("person_id") or "") == person_id)

    async def read_general_fact_records(self) -> tuple[dict[str, Any], ...]:
        return await self.read_person_fact_records("")

    async def append_general_facts(
        self, facts: list[str], *, source: str = "", source_chunk_ids: list[str] | None = None,
    ) -> int:
        return await self.apply_fact_ops(
            [{"op": "add", "person_id": "", "text": text} for text in facts],
            source=source,
            evidence_sources=[{"source_type": "chunk", "source_id": key}
                              for key in source_chunk_ids or ()],
        )

    async def apply_fact_ops(self, ops: list[dict[str, Any]], *, source: str = "",
                             evidence_sources: list[dict[str, str]] | None = None) -> int:
        changed = 0
        for op in ops:
            if op.get("op") == "add":
                text, person_id = str(op.get("text") or "").strip(), str(op.get("person_id") or "")
                if not text or any(r.get("text") == text and str(r.get("person_id") or "") == person_id for r in self._facts):
                    continue
                fact_id = hashlib.sha256((person_id + "|" + text).encode()).hexdigest()
                self._facts.append({"id": fact_id, "text": text, "person_id": person_id,
                    "source": source, "sources": list(evidence_sources or ())})
                changed += 1
            elif op.get("op") == "deactivate" and op.get("reason") in {"superseded", "rejected"}:
                old = len(self._facts)
                self._facts = [r for r in self._facts if r.get("id") != op.get("fact_id")]
                changed += old - len(self._facts)
        temporary = self._facts_path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self._facts), encoding="utf8")
        temporary.replace(self._facts_path)
        return changed

    async def mark_chunks_consolidated(self, person_id: str | None, *, chunk_ids: list[str]) -> int:
        wanted, changed = set(chunk_ids), 0
        for row in self._chunks:
            if row.get("chunk_id") in wanted and not row.get("consolidated"):
                row["consolidated"] = True
                changed += 1
        self._persist_chunks()
        return changed

    # ── search path used by MemoryBackend.search_for_brain ───────────────

    async def search_chunks(
        self, *, query: str = "", start_ms: int, end_ms: int,
        limit: int = 10, min_score: float = 0.35,
    ) -> dict[str, Any]:
        """Use actual embeddings for the unified chunk tool, even in local mode."""
        from copy import deepcopy
        from main_agent.memory.retrieval.hybrid import cosine

        if limit <= 0 or not 0 <= start_ms < end_ms:
            raise ValueError("invalid chunk search range or limit")
        rows = [deepcopy(row) for row in self._chunks
                if row.get("status", "active") == "active"
                and int(row.get("end_ms") or 0) >= start_ms
                and int(row.get("start_ms") or 0) < end_ms]
        if query and rows:
            from providers.llm import create_embedding_client_from_env
            embedding = self._chunk_embedding or create_embedding_client_from_env(allow_missing=False)
            try:
                async def vectors(texts):
                    response = await embedding.embed(texts)
                    result = response.embeddings
                    if len(result) != len(texts) or any(
                        not vector or not all(math.isfinite(x) for x in vector) for vector in result
                    ):
                        raise ValueError("invalid chunk embeddings")
                    return result

                query_vector = (await vectors([query]))[0]
                for offset in range(0, len(rows), 64):
                    batch = rows[offset:offset + 64]
                    embeddings = await vectors([str(row.get("summary") or " ") for row in batch])
                    for row, vector in zip(batch, embeddings):
                        row["score"] = cosine(query_vector, vector)
            finally:
                if self._chunk_embedding is None and callable(getattr(embedding, "close", None)):
                    await embedding.close()
            rows = [row for row in rows if row["score"] >= min_score]
            rows.sort(key=lambda row: (row["score"], row["end_ms"], row["chunk_id"]), reverse=True)
        else:
            rows.sort(key=lambda row: (row["end_ms"], row["chunk_id"]), reverse=True)
            for row in rows:
                row.pop("score", None)
        return {"chunks": rows[:limit], "truncated": len(rows) > limit}

    async def search(self, intent: Any = None, **kwargs: Any) -> dict[str, Any]:
        """Lexical overlap search over the embedded local JSON memory store."""
        del kwargs
        intent = dict(intent or {}) if isinstance(intent, dict) else {}
        query = str(intent.get("query") or "").strip()
        scope = str(intent.get("scope") or "auto").strip().lower()
        chunk_limit = 16000 if intent.get("_object_fallback") else 5
        fact_limit = 8
        query_tokens = _tokens(query)

        scored_chunks: list[tuple[float, dict[str, Any]]] = []
        for row in self._chunks:
            if row.get("status", "active") != "active":
                continue
            if intent.get("_object_fallback"):
                start, end = int(intent.get("start_ms") or 0), int(intent.get("end_ms") or 0)
                if ((start and int(row.get("end_ms") or 0) < start)
                        or (end and int(row.get("start_ms") or 0) > end)
                        or (intent.get("session_id") and row.get("session_id") != intent["session_id"])):
                    continue
            text = str(row.get("summary") or "")
            score = _overlap_score(query_tokens, _tokens(text))
            if query and score <= 0:
                continue
            scored_chunks.append((score if query else 1.0, row))
        scored_chunks.sort(key=lambda item: (item[0], int(item[1].get("end_ms") or 0)), reverse=True)

        chunks = [
            {
                "chunk_id": row.get("chunk_id"),
                **({"session_id": row.get("session_id", "")} if intent.get("_object_fallback") else {}),
                "text": row.get("summary"),
                "summary": row.get("summary"),
                "semantic_summary": row.get("semantic_summary") or row.get("summary"),
                "dialogue": [dict(item) for item in (row.get("dialogue") or []) if isinstance(item, dict)],
                "score": score,
                "start_ms": row.get("start_ms"),
                "end_ms": row.get("end_ms"),
                "person_ids": list(row.get("people") or []),
                "source_chunk_ids": list(row.get("source_chunk_ids") or []),
                "media_spans": [
                    dict(item)
                    for item in row.get("media_spans") or []
                    if isinstance(item, dict)
                ],
                "frame_ids": list(row.get("frame_ids") or []),
            }
            for score, row in scored_chunks[:chunk_limit]
        ]

        scored_facts: list[tuple[float, dict[str, Any]]] = []
        for row in self._facts:
            text = str(row.get("text") or "")
            score = _overlap_score(query_tokens, _tokens(text))
            if query and score <= 0:
                continue
            scored_facts.append((score if query else 1.0, row))
        scored_facts.sort(key=lambda item: item[0], reverse=True)
        facts = [
            {
                "text": row.get("text"),
                "score": score,
                "person_id": row.get("person_id") or "",
            }
            for score, row in scored_facts[:fact_limit]
        ]

        if scope == "fact":
            chunks = []
        if scope == "chunk":
            facts = []

        return {
            "query": query,
            "people": list(intent.get("people") or []),
            "scope": scope,
            "start_ms": int(intent.get("start_ms") or 0),
            "end_ms": int(intent.get("end_ms") or 0),
            "sort": str(intent.get("sort") or "relevance"),
            "facts": facts,
            "chunks": chunks,
            "frames": [],
            "items": [],
        }

    async def close(self) -> None:
        return None

    def _load(self) -> None:
        self._chunks = _read_jsonl(self._chunks_path)
        self._facts = _read_jsonl(self._facts_path)
        raw = _read_text(self._identities_path)
        self._identities = json.loads(raw) if raw else {}

    def _persist_chunks(self) -> None:
        body = "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in self._chunks
        )
        self._chunks_path.write_text(body, encoding="utf-8")


def _chunk_entry(row: dict[str, Any]) -> ChunkEntry:
    return ChunkEntry(
        timestamp=str(row.get("timestamp") or ""),
        chunk_id=str(row.get("chunk_id") or ""),
        session_id=str(row.get("session_id") or ""),
        start_ms=int(row.get("start_ms") or 0),
        end_ms=int(row.get("end_ms") or 0),
        people=tuple(str(x) for x in (row.get("people") or [])),
        summary_source=str(row.get("summary_source") or "brain"),  # type: ignore[arg-type]
        summary=str(row.get("summary") or ""),
        semantic_summary=str(row.get("semantic_summary") or row.get("summary") or ""),
        uncertainty=tuple(str(x) for x in (row.get("uncertainty") or [])),
        dialogue=tuple(
            dict(item)
            for item in (row.get("dialogue") or [])
            if isinstance(item, dict)
        ),
        consolidated=bool(row.get("consolidated")),
        source_chunk_ids=tuple(str(x) for x in (row.get("source_chunk_ids") or [])),
        media_spans=tuple(
            dict(item)
            for item in row.get("media_spans") or []
            if isinstance(item, dict)
        ),
        frame_ids=tuple(str(x) for x in (row.get("frame_ids") or [])),
        merge_action=str(row.get("merge_action") or "new"),  # type: ignore[arg-type]
        revision=int(row.get("revision") or 1),
        segment_history=tuple(
            dict(item) for item in row.get("segment_history") or () if isinstance(item, dict)
        ),
    )


def _find_chunk(rows: list[dict[str, Any]], chunk_id: str) -> dict[str, Any] | None:
    return next(
        (row for row in rows if str(row.get("chunk_id") or "") == chunk_id),
        None,
    )


def _segment_frames(segment: SegmentInput) -> list[dict[str, Any]]:
    refs = segment.refs if isinstance(segment.refs, dict) else {}
    frames = refs.get("frames") or []
    if not isinstance(frames, list):
        return []
    return [
        {"id": str(item.get("id") or ""), "ts_ms": int(item.get("ts_ms") or 0)}
        for item in frames
        if isinstance(item, dict) and str(item.get("id") or "")
    ]


def _segment_dialogue(segment: SegmentInput) -> list[dict[str, Any]]:
    refs = segment.refs if isinstance(segment.refs, dict) else {}
    values = refs.get("dialogue") or []
    return [
        dict(item)
        for item in values
        if isinstance(item, dict) and str(item.get("text") or "").strip()
    ]


def _merge_dialogue(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from main_agent.memory.episodic.dialogue import merge_dialogue
    return merge_dialogue(*groups)


def _segment_frame_ids(segment: SegmentInput) -> list[str]:
    return [str(item["id"]) for item in _segment_frames(segment)]


def _dedupe(values: list[Any]) -> list[Any]:
    result: list[Any] = []
    seen: set[str] = set()
    for value in values:
        key = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, dict) else str(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", text.lower()) if tok}


def _overlap_score(query_tokens: set[str], doc_tokens: set[str]) -> float:
    if not query_tokens:
        return 0.0
    if not doc_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / float(len(query_tokens))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _read_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")
