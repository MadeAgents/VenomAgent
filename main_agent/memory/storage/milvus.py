# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from main_agent.memory.models import (
    ChunkEntry,
    ChunkMergeDecision,
    IdentityMemory,
    SegmentInput,
    compose_chunk_summary,
    format_time_text,
    now_ms,
)
from main_agent.memory.episodic.chunk_merge import (
    clip_media_spans,
    merge_media_spans,
    segment_media_spans,
)
from main_agent.memory.episodic.history import (
    EvidenceHistoryStore, chunk_history, merge_history, segment_history, validate_summary_base,
)
from main_agent.memory.storage.namespace import namespaced_collection
from main_agent.memory.storage.chunk_index import RecentChunkIndex
from providers.llm import create_embedding_client_from_env
from utils.timing import latency_span, timed_await, timed_operation


DEFAULT_COLLECTION = "venom_memory_dev"
DEFAULT_TEXT_MAX_LENGTH = 16384
DEFAULT_PAYLOAD_MAX_LENGTH = 65535
MILVUS_CONSISTENCY_LEVEL = "Bounded"
AUTO_RETRIEVE_CONSISTENCY_LEVEL = "Eventually"
TEXT_ANALYZER_PARAMS = {"tokenizer": "jieba"}

logger = logging.getLogger(__name__)


class MilvusMemoryStore:
    """Milvus-backed memory store.

    Milvus is the primary store for searchable memory objects. MongoDB owns
    frame bytes; Milvus stores searchable frame metadata and image refs.
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        embedding_client: Any | None = None,
        collection_name: str | None = None,
        root_path: str | Path = "data/memory",
        dense_dim: int | None = None,
        hybrid_min_score: float | None = None,
        auto_create: bool = True,
    ) -> None:
        self.root = Path(root_path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or namespaced_collection("MILVUS_COLLECTION", DEFAULT_COLLECTION)
        self._evidence_history = EvidenceHistoryStore(
            self.root / "summary_evidence.sqlite3", namespace=self.collection_name,
        )
        self._client = client
        self._embedding = embedding_client
        from config import load_memory_runtime_config

        memory_config = load_memory_runtime_config()
        self._dense_dim = int(
            dense_dim if dense_dim is not None else memory_config.embedding.dimension
        )
        if self._dense_dim <= 0:
            raise ValueError("memory.embedding.dimension must be positive")
        self._hybrid_min_score = float(
            hybrid_min_score
            if hybrid_min_score is not None
            else memory_config.retrieval.hybrid_min_score
        )
        if self._hybrid_min_score < 0:
            raise ValueError("memory.retrieval.hybrid_min_score must be non-negative")
        self._auto_create = auto_create
        self._collection_checked = False
        self._query_order_by_supported: bool | None = None
        self._ready_lock = asyncio.Lock()
        self._recent_index_lock = asyncio.Lock()
        self._recent_index_write_lock = asyncio.Lock()
        self._recent_index_checked = False
        try:
            self._recent_index: RecentChunkIndex | None = RecentChunkIndex(
                self.root / "chunk_index.sqlite3",
                namespace=self.collection_name,
            )
        except Exception:
            logger.exception("Failed to open recent chunk SQLite index; using Milvus scan fallback")
            self._recent_index = None
        self._closed = False

    async def prepare_chunk_append(self, segment: SegmentInput) -> list[float]:
        """Perform the remote embedding call before MemoryBackend's write lock."""
        await self._ensure_ready()
        return await self._embed_one(_chunk_text(segment))

    async def append_chunk(
        self,
        segment: SegmentInput,
        *,
        prepared_dense: list[float] | None = None,
    ) -> list[Any]:
        segment = replace(segment, people=tuple(dict.fromkeys(_person_key(p) for p in segment.people)))
        await self._ensure_ready()
        timestamp = now_ms()
        frame_ids: list[str] = []
        rows: list[dict[str, Any]] = []
        frames = _frames_from_segment(segment)
        for frame in frames:
            frame_id = str(frame["id"])
            frame_ids.append(frame_id)
            rows.append(self._row(
                point_id=frame_id,
                kind="frame",
                status="active",
                text="",
                dense_vector=self._zero_vector(),
                payload={
                    "frame_id": frame_id,
                    "chunk_id": segment.chunk_id,
                    "ts_ms": int(frame.get("ts_ms") or 0),
                    "image_ref": str(frame.get("image_ref") or ""),
                    "person_ids": list(segment.people),
                },
                chunk_id=segment.chunk_id,
                person_ids=list(segment.people),
                created_at_ms=timestamp,
                updated_at_ms=timestamp,
            ))

        dense = (
            list(prepared_dense)
            if prepared_dense is not None
            else await self._embed_one(_chunk_text(segment))
        )
        dialogue = _segment_dialogue(segment)
        rows.append(self._row(
            point_id=segment.chunk_id,
            kind="chunk",
            status="active",
            text=compose_chunk_summary(
                dialogue=dialogue,
                semantic_summary=segment.summary,
            ),
            dense_vector=dense,
            payload={
                "chunk_id": segment.chunk_id,
                "timestamp": format_time_text(segment.timestamp_ms or segment.end_ms),
                "session_id": segment.session_id,
                "start_ms": int(segment.start_ms or 0),
                "end_ms": int(segment.end_ms or segment.timestamp_ms or 0),
                "timestamp_ms": int(segment.timestamp_ms or segment.end_ms or 0),
                "summary_source": segment.summary_source,
                "summary": compose_chunk_summary(
                    dialogue=dialogue,
                    semantic_summary=segment.summary,
                ),
                "semantic_summary": str(segment.summary or "").strip(),
                "person_ids": list(segment.people),
                "identity_evidence": [{
                    "source_chunk_id": segment.chunk_id,
                    "source_people": list(segment.refs.get("identity_source_people") or ()),
                    "subject_map": dict(segment.refs.get("subject_map") or {}),
                    "observations": list(segment.refs.get("identity_observations") or ()),
                }],
                "uncertainty": list(segment.uncertainty),
                "dialogue": _segment_dialogue(segment),
                "frame_ids": frame_ids,
                "consolidated": False,
                "source_chunk_ids": [segment.chunk_id],
                "media_spans": segment_media_spans(segment),
                "merge_action": "new",
                "revision": 1,
                "segment_history": segment_history(segment),
            },
            chunk_id=segment.chunk_id,
            person_ids=list(segment.people),
            created_at_ms=timestamp,
            updated_at_ms=timestamp,
        ))
        await self._upsert_chunk_rows(rows)
        return [self.collection_name]

    async def prepare_chunk_merge(
        self,
        previous: ChunkEntry,
        current: SegmentInput,
        decision: ChunkMergeDecision,
    ) -> tuple[list[float], ...]:
        """Precompute replacement vectors without holding MemoryBackend's lock."""
        await self._ensure_ready()
        if decision.action not in {"extend", "merge", "split"}:
            return ()
        current_dialogue = _segment_dialogue(current)
        if decision.action in {"extend", "merge"}:
            semantic_summary = (
                str(previous.semantic_summary or previous.summary or "").strip()
                if decision.action == "extend"
                else str(decision.summary or "").strip()
            )
            summary = compose_chunk_summary(
                dialogue=_merge_dialogue(list(previous.dialogue), current_dialogue),
                semantic_summary=semantic_summary,
            )
            return (await self._embed_one(summary or " "),)

        boundary = int(decision.boundary_ms)
        head_summary = compose_chunk_summary(
            dialogue=_merge_dialogue(
                list(previous.dialogue),
                [item for item in current_dialogue if int(item.get("ts_ms") or 0) < boundary],
            ),
            semantic_summary=decision.summary,
        )
        tail_summary = compose_chunk_summary(
            dialogue=[
                item for item in current_dialogue
                if int(item.get("ts_ms") or 0) >= boundary
            ],
            semantic_summary=decision.next_event_summary,
        )
        head_dense, tail_dense = await asyncio.gather(
            self._embed_one(head_summary or " "),
            self._embed_one(tail_summary or " "),
        )
        return head_dense, tail_dense

    async def apply_chunk_merge(
        self,
        previous: ChunkEntry,
        current: SegmentInput,
        decision: ChunkMergeDecision,
        *,
        prepared_dense: tuple[list[float], ...] | None = None,
    ) -> tuple[ChunkEntry, ...]:
        """Apply one validated adjacent-chunk decision after current was appended."""
        if previous.chunk_id == current.chunk_id:
            raise ValueError("Cannot merge a chunk into itself")
        if decision.action == "new":
            return ()
        previous_row = await self._get_row(previous.chunk_id, consistency_level="Strong")
        current_row = await self._get_row(current.chunk_id, consistency_level="Strong")
        if previous_row is None or current_row is None:
            return ()

        now = now_ms()
        previous_payload = self._canonical_payload(_payload(previous_row))
        current_payload = self._canonical_payload(_payload(current_row))
        validate_summary_base(current, _chunk_from_payload(previous_payload))
        previous_sources = _dedupe(
            _string_list(previous_payload.get("source_chunk_ids"))
            or [previous.chunk_id]
        )
        current_spans = list(current_payload.get("media_spans") or segment_media_spans(current))
        previous_spans = list(previous_payload.get("media_spans") or [])
        previous_frames = _string_list(previous_payload.get("frame_ids"))
        current_frames = _frames_from_segment(current)
        current_frame_ids = [str(item.get("id") or "") for item in current_frames if item.get("id")]
        people = _clean_people([_person_key(p) for p in [
            *_clean_people(previous_payload.get("person_ids")),
            *list(current.people),
        ]])
        # The summarizer re-evaluates the complete logical event for every
        # extend/merge. Its list is therefore authoritative: appending old
        # entries would retain resolved questions and bypass the three-item cap.
        current_uncertainty = _dedupe(list(current.uncertainty))[:3]
        uncertainty = (
            current_uncertainty
            if decision.action in {"extend", "merge"}
            else _dedupe([
                *_string_list(previous_payload.get("uncertainty")),
                *current_uncertainty,
            ])[:3]
        )
        dialogue = _merge_dialogue(
            list(previous_payload.get("dialogue") or []),
            _segment_dialogue(current),
        )
        semantic_summary = (
            str(previous_payload.get("semantic_summary") or previous_payload.get("summary") or "").strip()
            if decision.action == "extend"
            else str(decision.summary or "").strip()
        )
        if decision.action in {"extend", "merge"}:
            updated_previous = {
                **previous_payload,
                "timestamp": format_time_text(current.end_ms or current.timestamp_ms),
                "timestamp_ms": int(current.end_ms or current.timestamp_ms or 0),
                "end_ms": int(current.end_ms or current.timestamp_ms or 0),
                "summary": compose_chunk_summary(
                    dialogue=dialogue,
                    semantic_summary=semantic_summary,
                ),
                "semantic_summary": semantic_summary,
                "person_ids": people,
                "identity_evidence": [
                    *(previous_payload.get("identity_evidence") or ()),
                    *(current_payload.get("identity_evidence") or ()),
                ],
                "uncertainty": uncertainty,
                "dialogue": dialogue,
                "frame_ids": _dedupe([*previous_frames, *current_frame_ids]),
                "source_chunk_ids": _dedupe([*previous_sources, current.chunk_id]),
                "media_spans": merge_media_spans(previous_spans, current_spans),
                "merge_action": decision.action,
                "revision": int(previous_payload.get("revision") or 1) + 1,
                "segment_history": merge_history(chunk_history(_chunk_from_payload(previous_payload)),
                                                  segment_history(current)),
                "consolidated": False,
            }
            merged_current = {
                **current_payload,
                "merged_into": previous.chunk_id,
                "merge_action": decision.action,
            }
            merged_rows = [
                await self._chunk_row_from_payload(
                    previous_row,
                    updated_previous,
                    status="active",
                    updated_at_ms=now,
                    prepared_dense=prepared_dense[0] if prepared_dense else None,
                ),
                self._row_from_existing(
                    current_row,
                    payload=merged_current,
                    status="merged",
                    updated_at_ms=now,
                ),
            ]
            await self._upsert_chunk_rows(merged_rows)
            return (_chunk_from_payload(updated_previous),)

        if decision.action != "split":
            return ()

        boundary = int(decision.boundary_ms)
        head_frame_ids = [
            str(item.get("id") or "")
            for item in current_frames
            if item.get("id") and int(item.get("ts_ms") or 0) < boundary
        ]
        tail_frame_ids = [
            str(item.get("id") or "")
            for item in current_frames
            if item.get("id") and int(item.get("ts_ms") or 0) >= boundary
        ]
        head_payload = {
            **previous_payload,
            "timestamp": format_time_text(boundary),
            "timestamp_ms": boundary,
            "end_ms": boundary,
            "summary": compose_chunk_summary(
                dialogue=_merge_dialogue(
                    list(previous_payload.get("dialogue") or []),
                    [item for item in _segment_dialogue(current) if int(item.get("ts_ms") or 0) < boundary],
                ),
                semantic_summary=decision.summary,
            ),
            "semantic_summary": str(decision.summary or "").strip(),
            "person_ids": people,
            "identity_evidence": [
                *(previous_payload.get("identity_evidence") or ()),
                *(current_payload.get("identity_evidence") or ()),
            ],
            "uncertainty": uncertainty,
            "dialogue": _merge_dialogue(
                list(previous_payload.get("dialogue") or []),
                [item for item in _segment_dialogue(current) if int(item.get("ts_ms") or 0) < boundary],
            ),
            "frame_ids": _dedupe([*previous_frames, *head_frame_ids]),
            "source_chunk_ids": _dedupe([*previous_sources, current.chunk_id]),
            "media_spans": merge_media_spans(
                previous_spans,
                clip_media_spans(
                    current_spans,
                    start_ms=int(current.start_ms or 0),
                    end_ms=boundary,
                ),
            ),
            "merge_action": "split",
            "revision": int(previous_payload.get("revision") or 1) + 1,
            "segment_history": merge_history(chunk_history(_chunk_from_payload(previous_payload)),
                                              segment_history(current, end_ms=boundary)),
            "consolidated": False,
        }
        tail_payload = {
            **current_payload,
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
            "frame_ids": tail_frame_ids,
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
        }
        split_rows = [
            await self._chunk_row_from_payload(
                previous_row,
                head_payload,
                status="active",
                updated_at_ms=now,
                prepared_dense=prepared_dense[0] if prepared_dense else None,
            ),
            await self._chunk_row_from_payload(
                current_row,
                tail_payload,
                status="active",
                updated_at_ms=now,
                prepared_dense=prepared_dense[1] if prepared_dense else None,
            ),
        ]
        await self._upsert_chunk_rows(split_rows)
        return (_chunk_from_payload(head_payload), _chunk_from_payload(tail_payload))

    async def count_unconsolidated_chunks(self) -> int:
        # Consolidation state is retained inline even for externalized payloads.
        # Counting must not dereference historical evidence: an unrelated missing
        # object would otherwise turn an already completed ingest into a failure.
        rows = await self._read_all_active_chunk_rows()
        return sum(1 for row in rows if not _payload(row).get("consolidated", False))

    @timed_operation("memory.milvus.read_chunks")
    async def read_chunks(self, *, limit: int = 8) -> tuple[ChunkEntry, ...]:
        if limit > 0 and self._recent_index is not None:
            try:
                await self._ensure_recent_index()
                await self._ensure_ready()
                rows_by_id: dict[str, dict[str, Any]] = {}
                offset = 0
                while len(rows_by_id) < limit:
                    with latency_span("memory.sqlite.recent_chunk_ids", limit=limit, offset=offset) as attributes:
                        pending_ids = self._recent_index.latest_ids(
                            limit=int(limit), offset=offset,
                        )
                        attributes["row_count"] = len(pending_ids)
                    if not pending_ids:
                        break
                    offset += len(pending_ids)
                    with latency_span("memory.milvus.get", operation="recent_chunks",
                                      id_count=len(pending_ids), offset=offset,
                                      consistency_level=AUTO_RETRIEVE_CONSISTENCY_LEVEL) as attributes:
                        raw_rows = await self._client.get(
                            collection_name=self.collection_name,
                            ids=pending_ids,
                            output_fields=_OUTPUT_FIELDS,
                            consistency_level=AUTO_RETRIEVE_CONSISTENCY_LEVEL,
                        )
                        attributes["row_count"] = len(raw_rows)
                    valid_rows = [
                        _entity_to_row(row)
                        for row in raw_rows
                        if str(row.get("kind") or "") == "chunk"
                        and str(row.get("status") or "") == "active"
                    ]
                    rows_by_id.update({
                        str(row.get("id") or ""): row
                        for row in valid_rows
                    })
                    # Eventually-consistent reads may temporarily miss a row
                    # that was just written.  Its absence is not proof that the
                    # durable row was deleted, so keep it in the local index and
                    # page into older candidates for this snapshot instead.
                rows = list(rows_by_id.values())
            except Exception:
                logger.exception("Recent chunk SQLite lookup failed; using Milvus scan fallback")
                rows = await self._read_all_active_chunk_rows()
        else:
            rows = await self._read_all_active_chunk_rows()
        chunks = tuple(_chunk_from_payload(self._canonical_payload(_payload(row))) for row in rows)
        chunks = tuple(sorted(chunks, key=lambda item: (item.end_ms, item.chunk_id)))
        return _tail(chunks, limit)

    async def read_chunks_by_ids(self, chunk_ids: list[str]) -> tuple[ChunkEntry, ...]:
        """Read explicit current-run sources without scanning historical backlog."""
        ids = sorted(set(chunk_ids))
        if not ids:
            return ()
        await self._ensure_ready()
        chunks = []
        for offset in range(0, len(ids), 128):
            rows = await self._client.get(
                collection_name=self.collection_name, ids=ids[offset:offset + 128],
                output_fields=_OUTPUT_FIELDS, consistency_level="Strong",
            )
            chunks.extend(_chunk_from_payload(self._canonical_payload(_payload(_entity_to_row(row))))
                          for row in rows if row.get("kind") == "chunk" and row.get("status") == "active")
        return tuple(sorted(chunks, key=lambda c: (c.end_ms, c.chunk_id)))

    async def persisted_chunk_ids(self, chunk_ids: list[str]) -> set[str]:
        """Return physical chunk IDs already represented in durable memory."""
        clean_ids = [str(chunk_id).strip() for chunk_id in chunk_ids if str(chunk_id).strip()]
        if not clean_ids or self._recent_index is None:
            return set()
        await self._ensure_recent_index()
        return self._recent_index.existing_ids(clean_ids)

    async def _read_all_active_chunk_rows(self) -> list[dict[str, Any]]:
        return await self._query_rows('kind == "chunk" and status == "active"', limit=16384, consistency_level="Strong")

    @timed_operation("memory.sqlite.ensure_recent_index")
    async def _ensure_recent_index(self) -> None:
        if self._recent_index_checked or self._recent_index is None:
            return
        async with self._recent_index_lock:
            if self._recent_index_checked or self._recent_index is None:
                return
            if (
                self._recent_index.is_initialized()
                and self._recent_index.needs_reconciliation()
            ):
                watermark = self._recent_index.watermark()
                rows = await self._query_chunk_index_rows(
                    f'kind == "chunk" and updated_at_ms >= {max(0, watermark)}'
                )
                self._recent_index.apply(rows)
            elif not self._recent_index.is_initialized():
                rows = await self._query_chunk_index_rows(
                    'kind == "chunk" and status == "active"'
                )
                self._recent_index.replace(rows)
            self._recent_index_checked = True

    async def _query_chunk_index_rows(self, expr: str) -> list[dict[str, Any]]:
        await self._ensure_ready()
        with latency_span("memory.milvus.query", operation="chunk_index_reconcile",
                          limit=16384, consistency_level="Strong") as attributes:
            rows = await self._client.query(
                collection_name=self.collection_name,
                filter=expr,
                output_fields=["id", "status", "event_end_ms", "updated_at_ms"],
                limit=16384,
                consistency_level="Strong",
            )
            attributes["row_count"] = len(rows)
        return [dict(row) for row in rows]

    def _apply_recent_index_rows(self, rows: list[dict[str, Any]]) -> None:
        if self._recent_index is None:
            return
        chunk_rows = [row for row in rows if str(row.get("kind") or "") == "chunk"]
        if not chunk_rows:
            return
        try:
            self._recent_index.apply(chunk_rows)
        except Exception:
            self._recent_index_checked = False
            logger.exception("Failed to update recent chunk SQLite index")

    def _mark_recent_index_dirty(self) -> None:
        if self._recent_index is None:
            return
        try:
            self._recent_index.mark_dirty()
        except Exception:
            self._recent_index_checked = False
            logger.exception("Failed to mark recent chunk SQLite index dirty")

    async def read_chunks_for_session(
        self,
        session_id: str,
        *,
        limit: int = 8,
        start_ms: int = 0,
        end_ms: int = 0,
    ) -> tuple[ChunkEntry, ...]:
        clauses = ['kind == "chunk"', 'status == "active"']
        if start_ms > 0:
            clauses.append(f"event_end_ms >= {int(start_ms)}")
        if end_ms > 0:
            clauses.append(f"event_start_ms <= {int(end_ms)}")
        rows = await self._query_rows(
            " and ".join(clauses),
            limit=16384,
            consistency_level="Strong",
        )
        chunks = tuple(_chunk_from_payload(self._canonical_payload(_payload(row))) for row in rows)
        chunks = tuple(sorted(chunks, key=lambda item: (item.end_ms, item.chunk_id)))
        matched = tuple(
            chunk for chunk in chunks
            if chunk.session_id == str(session_id or "")
        )
        return _tail(matched, limit)

    async def read_person_facts(self, person_id: str, *, limit: int) -> tuple[str, ...]:
        rows = await self._read_fact_records(person_id, limit=limit)
        return tuple(str(row["text"]) for row in rows)

    async def read_person_identity(self, person_id: str) -> IdentityMemory | None:
        """Read the identity stored for one FaceIdentity person_id."""
        person_id = _person_key(person_id)
        # Perception can read an identity immediately after its write succeeds.
        row = await self._get_row(_person_identity_id(person_id), consistency_level="Strong")
        if (
            row is None
            or str(row.get("kind") or "") != "person_identity"
            or str(row.get("status") or "") != "active"
        ):
            return None
        payload = _payload(row)
        name = str(payload.get("name") or "").strip()
        description = str(payload.get("description") or "").strip()
        if not name and not description:
            return None
        return IdentityMemory(
            name=name,
            description=description,
            confidence=_float(payload.get("confidence")),
            formed_at_ms=int(payload.get("formed_at_ms") or 0),
        )

    async def upsert_person_identity(
        self,
        person_id: str,
        identity: IdentityMemory,
    ) -> None:
        await self._ensure_ready()
        clean_person_id = _person_key(person_id)
        point_id = _person_identity_id(clean_person_id)
        existing = await self._get_row(point_id, consistency_level="Strong")
        timestamp = now_ms()
        payload = {
            "name": str(identity.name or "").strip(),
            "description": str(identity.description or "").strip(),
            "confidence": max(0.0, min(1.0, float(identity.confidence or 0.0))),
            "formed_at_ms": int(identity.formed_at_ms or timestamp),
        }
        text = "；".join(item for item in (payload["name"], payload["description"]) if item)
        await self._upsert_rows([self._row(
            point_id=point_id,
            kind="person_identity",
            status="active",
            text=text,
            dense_vector=self._zero_vector(),
            payload=payload,
            person_ids=[clean_person_id],
            created_at_ms=int(existing.get("created_at_ms") or timestamp) if existing else timestamp,
            updated_at_ms=timestamp,
        )])

    async def read_general_facts(self, *, limit: int) -> tuple[str, ...]:
        rows = await self._read_fact_records("", limit=limit)
        return tuple(str(row["text"]) for row in rows)

    async def read_person_fact_records(self, person_id: str) -> tuple[dict[str, Any], ...]:
        return await self._read_fact_records(person_id)

    async def read_general_fact_records(self) -> tuple[dict[str, Any], ...]:
        return await self._read_fact_records("")

    async def read_all_fact_records(self) -> tuple[dict[str, Any], ...]:
        """Return every physical active fact for compact background maintenance."""
        rows = await self._query_rows(
            'kind == "fact" and status == "active"',
            limit=16384,
            consistency_level="Strong",
        )
        records = []
        for row in rows:
            payload = _payload(row)
            records.append({
                "id": str(payload.get("fact_id") or row.get("id") or ""),
                "person_id": _person_key(payload.get("person_id")),
                "text": str(payload.get("text") or row.get("text") or ""),
                "source": str(payload.get("source") or ""),
                "created_at_ms": int(row.get("created_at_ms") or 0),
                "updated_at_ms": int(row.get("updated_at_ms") or 0),
            })
        records.sort(key=lambda item: (item["updated_at_ms"], item["id"]))
        return tuple(records)

    async def apply_fact_maintenance(
        self,
        *,
        replacements: list[dict[str, Any]],
        delete_ids: list[str],
        source: str,
    ) -> int:
        """Apply a compact rewrite and physically delete replaced fact rows."""
        await self._ensure_ready()
        ids_to_delete = {
            str(fact_id or "").strip()
            for fact_id in delete_ids
            if str(fact_id or "").strip()
        }
        changed = 0
        replacement_ids: set[str] = set()
        for replacement in replacements:
            person_id = _person_key(replacement.get("person_id"))
            text = str(replacement.get("text") or "").strip()
            if not text:
                continue
            replacement_id = _fact_id(person_id, text)
            replacement_ids.add(replacement_id)
            source_fact_ids = [
                str(fact_id or "").strip()
                for fact_id in replacement.get("source_fact_ids") or []
                if str(fact_id or "").strip()
            ]
            changed += await self.apply_fact_ops(
                [{"op": "add", "person_id": person_id, "text": text}],
                source=source,
                evidence_sources=[
                    {"source_type": "fact", "source_id": fact_id}
                    for fact_id in source_fact_ids
                ],
            )
            ids_to_delete.update(source_fact_ids)

        # If the canonical rewritten text already has the same deterministic
        # ID as one of its sources, keep that row and delete only the others.
        ids_to_delete.difference_update(replacement_ids)
        if ids_to_delete:
            await self._client.delete(
                collection_name=self.collection_name,
                ids=sorted(ids_to_delete),
            )
            changed += len(ids_to_delete)
        return changed

    async def append_person_facts(
        self,
        person_id: str,
        facts: list[str],
        *,
        source: str = "",
        source_chunk_ids: list[str] | None = None,
    ) -> int:
        return await self.apply_fact_ops(
            [{"op": "add", "person_id": person_id, "text": fact} for fact in facts],
            source=source,
            evidence_sources=[{"source_type": "chunk", "source_id": chunk_id} for chunk_id in (source_chunk_ids or [])],
        )

    async def append_general_facts(
        self,
        facts: list[str],
        *,
        source: str = "",
        source_chunk_ids: list[str] | None = None,
    ) -> int:
        return await self.append_person_facts("", facts, source=source, source_chunk_ids=source_chunk_ids)

    async def reject_fact(self, fact_id: str) -> bool:
        return await self._deactivate_fact(fact_id, reason="rejected")

    async def apply_fact_ops(
        self,
        ops: list[dict[str, Any]],
        *,
        source: str = "",
        evidence_sources: list[dict[str, str]] | None = None,
    ) -> int:
        await self._ensure_ready()
        clean_sources = _clean_evidence_sources(evidence_sources or [])
        source_chunk_ids = [
            item["source_id"] for item in clean_sources
            if item["source_type"] == "chunk"
        ]
        source_frame_ids = [
            item["source_id"] for item in clean_sources
            if item["source_type"] == "frame"
        ]
        changed = 0
        timestamp = now_ms()
        for op in ops:
            if not isinstance(op, dict):
                continue
            kind = str(op.get("op") or "").strip()
            if kind == "add":
                text = str(op.get("text") or "").strip()
                if not text:
                    continue
                person_id = _person_key(op.get('person_id'))
                fact_id = _fact_id(person_id, text)
                existing = await self._get_row(fact_id, consistency_level="Strong")
                if existing and str(existing.get("status") or "") == "active":
                    continue
                dense = await self._embed_one(text)
                # The mapping may change while embedding awaits the provider.
                # Resolve once here and keep the hash and payload in agreement.
                person_id = _person_key(person_id)
                fact_id = _fact_id(person_id, text)
                await self._upsert_rows([self._row(
                    point_id=fact_id,
                    kind="fact",
                    status="active",
                    text=text,
                    dense_vector=dense,
                    payload={
                        "fact_id": fact_id,
                        "person_id": person_id,
                        "person_ids": [person_id] if person_id else [],
                        "text": text,
                        "source": source,
                        "source_chunk_ids": source_chunk_ids,
                        "source_frame_ids": source_frame_ids,
                        "sources": clean_sources,
                    },
                    person_ids=[person_id] if person_id else [],
                    created_at_ms=timestamp,
                    updated_at_ms=timestamp,
                )])
                changed += 1
            elif kind == "deactivate":
                fact_id = str(op.get("fact_id") or "").strip()
                reason = str(op.get("reason") or "").strip()
                if fact_id and reason in {"superseded", "rejected"}:
                    changed += 1 if await self._deactivate_fact(fact_id, reason=reason) else 0
        return changed

    async def mark_chunks_consolidated(self, person_id: str | None, *, chunk_ids: list[str]) -> int:
        _ = person_id
        await self._ensure_ready()
        changed = 0
        timestamp = now_ms()
        for chunk_id in [str(item or "").strip() for item in chunk_ids]:
            if not chunk_id:
                continue
            row = await self._get_row(chunk_id, consistency_level="Strong")
            if not row:
                continue
            payload = _payload(row)
            if payload.get("consolidated") is True:
                continue
            payload["consolidated"] = True
            await self._upsert_rows([self._row_from_existing(row, payload=payload, updated_at_ms=timestamp)])
            changed += 1
        return changed

    async def read_frames(self, chunk_id: str) -> tuple[dict[str, Any], ...]:
        rows = await self._query_rows(f'kind == "frame" and chunk_id == "{_expr_string(chunk_id)}"', limit=1024)
        frames = [_frame_item(_payload(row)) for row in rows]
        return tuple(sorted(frames, key=lambda item: (item["ts_ms"], item["frame_id"])))

    async def search(
        self,
        intent: dict[str, Any] | None = None,
        *,
        fact_limit: int = 8,
        chunk_limit: int = 5,
        frame_limit: int = 3,
    ) -> dict[str, Any]:
        await self._ensure_ready()
        intent = dict(intent or {})
        query = str(intent.get("query") or "").strip()
        people = sorted({alias for p in _clean_people(intent.get('people')) for alias in await self._identity_aliases(p)})
        scope = str(intent.get("scope") or "auto").strip().lower()
        if scope not in {"auto", "fact", "chunk", "frame"}:
            scope = "auto"
        start_ms = int(intent.get("start_ms") or 0)
        end_ms = int(intent.get("end_ms") or 0)
        # ``0`` is both the beginning of an offline simulation and the legacy
        # "no time filter" sentinel. Distinguish them by ``end_ms``:
        # (0, 0) means no filter, while (0, positive) is a valid range that
        # starts at the first frame of a replay.
        if (
            start_ms < 0
            or end_ms < 0
            or (start_ms > 0 and end_ms == 0)
            or (end_ms > 0 and end_ms <= start_ms)
        ):
            raise ValueError("start_ms and end_ms must define a valid time range")
        sort = str(intent.get("sort") or "relevance").strip().lower()
        if sort not in {"relevance", "recent"}:
            raise ValueError("sort must be relevance or recent")
        temporal = bool(end_ms > 0 and scope != "fact")
        kinds = _scope_kinds(scope, episodic_only=temporal or (sort == "recent" and scope == "auto"))
        if intent.get("_object_fallback"):
            chunk_limit, fact_limit = 16000, 0
        candidate_limit = max(fact_limit + chunk_limit, 20 if sort == "recent" else 10)
        rows = await self._hybrid_search(
            query=query,
            kinds=kinds,
            people=people,
            start_ms=start_ms if temporal else 0,
            end_ms=end_ms + int(bool(intent.get("_object_fallback"))) if temporal else 0,
            limit=candidate_limit,
        )
        candidate_count = len(rows)
        if intent.get("_object_fallback") and intent.get("session_id"):
            rows = [row for row in rows if _payload(row).get("session_id") == intent["session_id"]]
        if query and self._hybrid_min_score > 0:
            rows = [row for row in rows if _row_score(row) >= self._hybrid_min_score]
        discarded_count = candidate_count - len(rows)
        if sort == "recent":
            rows.sort(key=lambda row: (int(row.get("event_end_ms") or 0), str(row.get("id") or "")), reverse=True)
        facts = self._canonical_facts([
            _fact_search_item(_payload(row), score=_row_score(row))
            for row in rows if str(row.get("kind") or "") == "fact"
        ])[:fact_limit]
        chunks = [
            {**_chunk_search_item(self._canonical_payload(_payload(row)), score=_row_score(row)),
             **({"session_id": _payload(row).get("session_id", "")} if intent.get("_object_fallback") else {})}
            for row in rows if str(row.get("kind") or "") == "chunk"
        ][:chunk_limit]
        if scope == "fact":
            chunks = []
        if scope == "chunk":
            facts = []
        frames = []
        if scope == "frame":
            frame_ids = _frame_ids_from_results(facts=facts, chunks=chunks)
            frames = await self._read_frame_ids(
                frame_ids,
                limit=frame_limit,
                start_ms=start_ms if temporal else 0,
                end_ms=end_ms if temporal else 0,
            )
        return {
            "query": query,
            "people": people,
            "scope": scope,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "sort": sort,
            "min_score": self._hybrid_min_score,
            "candidate_count": candidate_count,
            "discarded_count": discarded_count,
            "facts": facts,
            "chunks": chunks,
            "frames": frames,
        }

    async def search_chunks(
        self, *, query: str = "", start_ms: int, end_ms: int,
        limit: int = 10, min_score: float = 0.35,
    ) -> dict[str, Any]:
        """Dense-only chunk recall, or chronological retrieval without embedding."""
        if limit <= 0 or not 0 <= start_ms < end_ms:
            raise ValueError("invalid chunk search range or limit")
        expr = _filter_expr(["chunk"], start_ms=start_ms, end_ms=end_ms)
        if query:
            await self._ensure_ready()
            dense = await self._embed_one(query)
            result = await self._client.search(
                collection_name=self.collection_name, data=[dense], anns_field="dense_vector",
                filter=expr, search_params={"metric_type": "COSINE"}, limit=limit + 1,
                output_fields=_OUTPUT_FIELDS, consistency_level=MILVUS_CONSISTENCY_LEVEL,
            )
            rows = [_hit_to_row(hit) for hit in (result[0] if result else [])]
            rows = sorted((row for row in rows if _row_score(row) >= min_score),
                          key=_row_score, reverse=True)
        else:
            # Older Milvus versions cannot order scalar queries. Read the bounded
            # set before sorting; never sort only an arbitrary first result page.
            if await self._supports_query_order_by():
                rows = await self._query_rows(expr, limit=limit + 1, consistency_level="Strong",
                                              order_by=["event_end_ms:desc", "id:desc"])
            else:
                rows = await self._query_rows(expr, limit=16_384, consistency_level="Strong")
                if len(rows) >= 16_384:
                    raise ValueError("too many chunks; narrow the time range")
            rows.sort(key=lambda row: (int(row.get("event_end_ms") or 0), str(row.get("id") or "")),
                      reverse=True)
        chunks = [_chunk_search_item(self._canonical_payload(_payload(row)), score=_row_score(row))
                  for row in rows[:limit]]
        if not query:
            for chunk in chunks:
                chunk.pop("score", None)
        return {"chunks": chunks, "truncated": len(rows) > limit}

    async def search_structured(
        self, *, subject_id: str = "", start_ms: int = 0,
        end_ms: int = 0, cursor: str = "", limit: int = 10,
    ) -> dict[str, Any]:
        """Return a time-ordered chunk page and all matching active person facts.

        Time only filters chunks. Refuse saturated scans rather than silently
        omitting records; general facts never enter person_facts.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 30:
            raise ValueError("limit must be between 1 and 30")
        if (start_ms, end_ms) != (0, 0) and not (0 <= start_ms < end_ms):
            raise ValueError("invalid chunk time range")
        marker = _decode_search_cursor(cursor, "chunks", subject_id, start_ms, end_ms)
        aliases = sorted({subject_id, *(await self._identity_aliases(subject_id))}) if subject_id else []
        expr = _filter_expr(
            ["chunk"], aliases, start_ms=start_ms, end_ms=end_ms,
            include_unscoped=False,
        )
        rows = await self._query_rows(expr, limit=16_384, consistency_level="Strong")
        if len(rows) >= 16_384:
            raise ValueError("too many chunks; narrow time or person")
        rows.sort(key=lambda row: (int(row.get("event_end_ms") or 0), str(row.get("id") or "")), reverse=True)
        if marker:
            rows = [row for row in rows if
                    (int(row.get("event_end_ms") or 0), str(row.get("id") or "")) < marker]
        page = rows[:limit]
        next_cursor = (
            _encode_search_cursor("chunks", subject_id, start_ms, end_ms, page[-1])
            if len(rows) > limit and page else ""
        )
        chunks = [
            _chunk_search_item(self._canonical_payload(_payload(row)))
            for row in page
        ]
        fact_expr = _filter_expr(["fact"], aliases, include_unscoped=False)
        if not subject_id:
            fact_expr += ' and person_keys != ""'
        fact_rows = await self._query_rows(fact_expr, limit=16_384, consistency_level="Strong")
        if len(fact_rows) >= 16_384:
            raise ValueError("too many person facts; specify person")
        fact_rows.sort(key=lambda row: (int(row.get("event_end_ms") or 0), str(row.get("id") or "")), reverse=True)
        fact_items = []
        for row in fact_rows:
            item = _fact_search_item(_payload(row))
            owner = str(item.get("person_id") or "").strip()
            if not owner or (subject_id and owner not in aliases):
                continue
            if subject_id:
                item["person_id"] = subject_id
            fact_items.append(item)
        return {"person_facts": self._canonical_facts(fact_items), "chunks": chunks, "cursor": next_cursor,
                "has_more": bool(next_cursor)}

    async def get_stats(self) -> dict[str, Any]:
        return {
            "store": "milvus",
            "collection": self.collection_name,
            "chunks": len(await self.read_chunks(limit=0)),
            "active_facts": len(await self._query_rows('kind == "fact" and status == "active"', limit=16384)),
            "inactive_facts": len(await self._query_rows('kind == "fact" and status == "inactive"', limit=16384)),
            "person_identities": len(await self._query_rows('kind == "person_identity" and status == "active"', limit=16384)),
            "frames": len(await self._query_rows('kind == "frame"', limit=16384)),
        }

    async def debug_list_rows(
        self,
        *,
        kind: str = "",
        status: str = "",
        person_id: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return a read-only, JSON-friendly view for the local debug UI."""
        clean_kind = str(kind or "").strip().lower()
        clean_status = str(status or "").strip().lower()
        clean_person_id = str(person_id or "").strip()
        if clean_kind and clean_kind not in {"fact", "chunk", "frame", "person_identity", "memory_hour", "memory_day"}:
            raise ValueError("unsupported memory kind")
        if clean_status and clean_status not in {"active", "inactive", "merged"}:
            raise ValueError("status must be active, inactive, or merged")

        clauses = ['id != ""']
        if clean_kind:
            clauses.append(f'kind == "{_expr_string(clean_kind)}"')
        if clean_status:
            clauses.append(f'status == "{_expr_string(clean_status)}"')
        if clean_person_id:
            aliases = await self._identity_aliases(clean_person_id)
            clauses.append('(' + ' or '.join(f'person_keys like "%|{_expr_string(alias)}|%"' for alias in sorted(aliases)) + ')')
        requested_limit = min(max(int(limit), 1), 500)
        expression = " and ".join(clauses)
        if clean_kind == "chunk" and await self._supports_query_order_by():
            rows = await self._query_rows(
                expression,
                limit=requested_limit,
                consistency_level="Strong",
                order_by=["event_end_ms:desc", "updated_at_ms:desc"],
            )
        elif clean_kind == "chunk":
            rows = await self._recent_debug_chunk_rows(
                expression,
                requested_limit=requested_limit,
            )
        else:
            rows = await self._query_rows(
                expression,
                limit=requested_limit,
                consistency_level="Strong",
            )
        rows.sort(
            key=lambda row: (
                int(row.get("event_end_ms") or row.get("updated_at_ms") or 0),
                str(row.get("id") or ""),
            ),
            reverse=True,
        )
        return [_debug_row(row) for row in rows[:requested_limit]]

    async def _supports_query_order_by(self) -> bool:
        if self._query_order_by_supported is not None:
            return self._query_order_by_supported
        await self._ensure_ready()
        get_version = getattr(self._client, "get_server_version", None)
        if not callable(get_version):
            self._query_order_by_supported = False
            return False
        try:
            version = str(await get_version() or "")
            major = int(version.split(".", 1)[0])
        except (TypeError, ValueError):
            major = 0
        except Exception:
            major = 0
        self._query_order_by_supported = major >= 3
        return self._query_order_by_supported

    async def _recent_debug_chunk_rows(
        self,
        expression: str,
        *,
        requested_limit: int,
    ) -> list[dict[str, Any]]:
        """Bound a 2.x debug query before sorting its unspecified result order."""
        candidate_limit = min(max(requested_limit * 5, 1_000), 16_384)
        window_ms = 24 * 60 * 60 * 1_000
        rows: list[dict[str, Any]] = []
        while window_ms >= 15 * 60 * 1_000:
            cutoff_ms = now_ms() - window_ms
            rows = await self._query_rows(
                f"{expression} and event_end_ms >= {cutoff_ms}",
                limit=candidate_limit,
                consistency_level="Strong",
            )
            if len(rows) < candidate_limit:
                break
            window_ms //= 2
        if rows:
            return rows
        return await self._query_rows(
            expression,
            limit=requested_limit,
            consistency_level="Strong",
        )

    async def _deactivate_fact(self, fact_id: str, *, reason: str) -> bool:
        await self._ensure_ready()
        row = await self._get_row(fact_id, consistency_level="Strong")
        if not row or str(row.get("status") or "") != "active":
            return False
        payload = _payload(row)
        payload["inactive_reason"] = reason
        payload["deactivated_at_ms"] = now_ms()
        await self._upsert_rows([self._row_from_existing(row, payload=payload, status="inactive", updated_at_ms=now_ms())])
        return True

    async def _hybrid_search(
        self,
        *,
        query: str,
        kinds: list[str],
        people: list[str],
        start_ms: int,
        end_ms: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not query:
            return await self._recent_rows(
                kinds=kinds,
                people=people,
                start_ms=start_ms,
                end_ms=end_ms,
                limit=limit,
            )
        dense = await self._embed_one(query)
        expr = _filter_expr(kinds, people, start_ms=start_ms, end_ms=end_ms)
        try:
            from pymilvus import AnnSearchRequest, RRFRanker
        except ImportError:
            AnnSearchRequest = None
            RRFRanker = None
        if AnnSearchRequest is None or RRFRanker is None:
            reqs = []
            ranker = None
        else:
            reqs = [
                AnnSearchRequest(
                    data=[dense],
                    anns_field="dense_vector",
                    param={"metric_type": "COSINE"},
                    limit=limit,
                    expr=expr,
                ),
                AnnSearchRequest(
                    data=[query],
                    anns_field="sparse_vector",
                    param={"metric_type": "BM25", "params": {"drop_ratio_search": 0.0}},
                    limit=limit,
                    expr=expr,
                ),
            ]
            ranker = RRFRanker()
        result = await self._client.hybrid_search(
            collection_name=self.collection_name,
            reqs=reqs,
            ranker=ranker,
            limit=limit,
            output_fields=_OUTPUT_FIELDS,
            consistency_level=MILVUS_CONSISTENCY_LEVEL,
        )
        return [_hit_to_row(hit) for hit in (result[0] if result else [])]

    async def _recent_rows(
        self,
        *,
        kinds: list[str],
        people: list[str],
        start_ms: int,
        end_ms: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        rows = await self._query_rows(
            _filter_expr(kinds, people, start_ms=start_ms, end_ms=end_ms),
            limit=limit,
        )
        return sorted(rows, key=lambda row: int(row.get("event_end_ms") or 0), reverse=True)[:limit]

    async def _read_fact_records(
        self,
        person_id: str,
        *,
        limit: int | None = None,
    ) -> tuple[dict[str, Any], ...]:
        if limit is not None and limit <= 0:
            return ()
        aliases = await self._identity_aliases(person_id)
        person_id = _person_key(person_id)
        # Context reads have a fixed candidate budget. Consolidation explicitly
        # requests limit=None and retains its existing larger budget.
        candidate_limit = min(16384, max(32, limit * 4)) if limit is not None else 16384
        rows = await self._query_rows(' or '.join('('+_fact_filter_expr(alias)+')' for alias in sorted(aliases)),
                                      limit=candidate_limit, consistency_level="Strong")
        records: list[dict[str, Any]] = []
        for row in rows:
            payload = _payload(row)
            if str(payload.get("person_id") or "") not in aliases:
                continue
            records.append({
                "id": str(payload.get("fact_id") or row.get("id") or ""),
                "person_id": person_id,
                "text": str(payload.get("text") or row.get("text") or ""),
                "source": str(payload.get("source") or ""),
                "created_at_ms": int(row.get("created_at_ms") or 0),
                "updated_at_ms": int(row.get("updated_at_ms") or 0),
            })
        records.sort(key=lambda item: (item["updated_at_ms"], item["id"]), reverse=True)
        records = self._canonical_facts(records)
        if limit is not None:
            records = records[:limit]
        return tuple(records)

    async def _identity_aliases(self, person_id: str) -> set[str]:
        return {_person_key(person_id)}

    def _canonical_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = dict(payload)
        if payload.get("chunk_payload_ref"):
            payload = {**self._evidence_history.read_payload(payload["chunk_payload_ref"]),
                       **{key: value for key, value in payload.items() if key != "chunk_payload_ref"}}
        if payload.get("segment_history_ref") and "segment_history" not in payload:
            payload["segment_history"] = self._evidence_history.read(payload["segment_history_ref"])
        if "person_ids" in payload:
            payload["person_ids"] = _clean_people([
                _person_key(p)
                for p in _clean_people(payload["person_ids"])
            ])
        if payload.get("person_id"):
            payload["person_id"] = _person_key(payload["person_id"])
        return payload

    def _stored_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = dict(payload)
        if "segment_history" in payload:
            payload["segment_history_ref"] = self._evidence_history.put(payload.pop("segment_history"))
            payload.setdefault("source_evidence_ref", payload["segment_history_ref"])
        if ("semantic_summary" in payload and
                len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > DEFAULT_PAYLOAD_MAX_LENGTH):
            ref = self._evidence_history.put_payload(payload)
            # Keep fields used by indexes and merge retries directly readable.
            payload = {key: payload[key] for key in (
                "chunk_id", "session_id", "start_ms", "end_ms", "timestamp_ms", "timestamp",
                "revision", "merge_action", "consolidated", "merged_into", "source_evidence_ref",
            ) if key in payload}
            payload["chunk_payload_ref"] = ref
        return payload

    def _canonical_facts(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Deduplicate the bounded result set without writes or extra queries.

        Keep physical fact IDs intact for deactivate operations. Alias records
        remain available as provenance instead of silently losing their IDs.
        """
        unique = {}
        for record in records:
            item = self._canonical_payload(record)
            key = (item.get("person_id", ""), " ".join(str(item.get("text") or "").split()))
            physical_id = item.get("id") or item.get("fact_id")
            if key not in unique:
                item["duplicate_fact_ids"] = []
                unique[key] = item
            elif physical_id:
                duplicates = unique[key]["duplicate_fact_ids"]
                if physical_id not in duplicates:
                    duplicates.append(physical_id)
                if item.get("sources"):
                    unique[key]["sources"] = _clean_evidence_sources([
                        *unique[key].get("sources", []), *item["sources"]
                    ])
        return list(unique.values())

    async def _ensure_ready(self) -> None:
        if self._collection_checked:
            return
        async with self._ready_lock:
            if self._collection_checked:
                return
            if self._closed:
                raise RuntimeError("MilvusMemoryStore is closed")
            if self._client is None:
                self._client = _create_milvus_client_from_env()
            if self._auto_create:
                await self._ensure_collection()
            self._collection_checked = True

    async def _ensure_collection(self) -> None:
        if await self._client.has_collection(self.collection_name):
            await self._validate_collection()
            return
        try:
            from pymilvus import DataType, Function, FunctionType
        except ImportError as exc:
            raise RuntimeError("pymilvus is required for MilvusMemoryStore") from exc
        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field(field_name="kind", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="status", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="person_keys", datatype=DataType.VARCHAR, max_length=4096)
        schema.add_field(field_name="chunk_id", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=DEFAULT_TEXT_MAX_LENGTH,
            enable_analyzer=True,
            analyzer_params=TEXT_ANALYZER_PARAMS,
        )
        schema.add_field(field_name="payload_json", datatype=DataType.VARCHAR, max_length=DEFAULT_PAYLOAD_MAX_LENGTH)
        schema.add_field(field_name="created_at_ms", datatype=DataType.INT64)
        schema.add_field(field_name="updated_at_ms", datatype=DataType.INT64)
        schema.add_field(field_name="event_start_ms", datatype=DataType.INT64)
        schema.add_field(field_name="event_end_ms", datatype=DataType.INT64)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self._dense_dim)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(Function(
            name="text_bm25_emb",
            input_field_names=["text"],
            output_field_names=["sparse_vector"],
            function_type=FunctionType.BM25,
        ))
        index_params = self._client.prepare_index_params()
        index_params.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
            params={"inverted_index_algo": "DAAT_MAXSCORE", "bm25_k1": 1.2, "bm25_b": 0.75},
        )
        await self._client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )

    async def _validate_collection(self) -> None:
        describe = getattr(self._client, "describe_collection", None)
        if not callable(describe):
            return
        info = await describe(collection_name=self.collection_name)
        field_names = _collection_field_names(info)
        required = {
            "id", "kind", "status", "text", "payload_json", "dense_vector", "sparse_vector",
            "event_start_ms", "event_end_ms",
        }
        missing = sorted(required - field_names)
        if missing:
            raise RuntimeError(f"Milvus collection {self.collection_name} schema mismatch; missing fields: {missing}")
        analyzer_params = _collection_field_params(info, "text").get("analyzer_params")
        if isinstance(analyzer_params, str):
            try:
                analyzer_params = json.loads(analyzer_params)
            except json.JSONDecodeError:
                analyzer_params = None
        if analyzer_params != TEXT_ANALYZER_PARAMS:
            raise RuntimeError(
                f"Milvus collection {self.collection_name} schema mismatch; "
                "text field must use the jieba analyzer"
            )
        dense_params = _collection_field_params(info, "dense_vector")
        try:
            actual_dim = int(dense_params.get("dim") or 0)
        except (TypeError, ValueError):
            actual_dim = 0
        if actual_dim != self._dense_dim:
            raise RuntimeError(
                f"Milvus collection {self.collection_name} schema mismatch; "
                f"dense_vector dim must be {self._dense_dim}, got {actual_dim or '<missing>'}"
            )

    async def _embed_one(self, text: str) -> list[float]:
        await self._ensure_clients()
        response = await self._embedding.embed([text or " "])
        vector = list(response.embeddings[0])
        if self._dense_dim > 0 and len(vector) != self._dense_dim:
            raise ValueError(f"Embedding dim mismatch: expected {self._dense_dim}, got {len(vector)}")
        return vector

    async def _ensure_clients(self) -> None:
        if self._closed:
            raise RuntimeError("MilvusMemoryStore is closed")
        if self._client is None:
            self._client = _create_milvus_client_from_env()
        if self._embedding is None:
            self._embedding = create_embedding_client_from_env(allow_missing=False)

    def _zero_vector(self) -> list[float]:
        return [0.0] * self._dense_dim

    def _row(
        self,
        *,
        point_id: str,
        kind: str,
        status: str,
        text: str,
        dense_vector: list[float],
        payload: dict[str, Any],
        person_ids: list[str] | None = None,
        chunk_id: str = "",
        created_at_ms: int,
        updated_at_ms: int,
    ) -> dict[str, Any]:
        people = _clean_people([
            p if kind == "fact" else _person_key(p)
            for p in person_ids or []
        ])
        payload = dict(payload)
        if 'person_ids' in payload:
            payload['person_ids'] = people
        if payload.get('person_id') and kind != "fact":
            payload['person_id'] = _person_key(payload['person_id'])
        event_start_ms, event_end_ms = _event_range(payload)
        return {
            "id": point_id,
            "kind": kind,
            "status": status,
            "person_keys": _person_keys(people),
            "chunk_id": chunk_id,
            "text": _truncate(text, DEFAULT_TEXT_MAX_LENGTH),
            "payload_json": _payload_json(self._stored_payload(payload)),
            "created_at_ms": int(created_at_ms or 0),
            "updated_at_ms": int(updated_at_ms or 0),
            "event_start_ms": event_start_ms,
            "event_end_ms": event_end_ms,
            "dense_vector": dense_vector,
        }

    def _row_from_existing(
        self,
        row: dict[str, Any],
        *,
        payload: dict[str, Any],
        status: str | None = None,
        updated_at_ms: int,
    ) -> dict[str, Any]:
        people = _clean_people(payload.get("person_ids"))
        return {
            "id": str(row.get("id") or payload.get("fact_id") or payload.get("chunk_id") or payload.get("frame_id") or ""),
            "kind": str(row.get("kind") or payload.get("kind") or ""),
            "status": status or str(row.get("status") or "active"),
            "person_keys": _person_keys(people),
            "chunk_id": str(row.get("chunk_id") or payload.get("chunk_id") or ""),
            "text": str(row.get("text") or payload.get("text") or ""),
            "payload_json": _payload_json(self._stored_payload(payload)),
            "created_at_ms": int(row.get("created_at_ms") or payload.get("created_at_ms") or updated_at_ms),
            "updated_at_ms": int(updated_at_ms),
            "event_start_ms": int(row.get("event_start_ms") or _event_range(payload)[0]),
            "event_end_ms": int(row.get("event_end_ms") or _event_range(payload)[1]),
            "dense_vector": list(row.get("dense_vector") or self._zero_vector()),
        }

    async def _chunk_row_from_payload(
        self,
        row: dict[str, Any],
        payload: dict[str, Any],
        *,
        status: str,
        updated_at_ms: int,
        prepared_dense: list[float] | None = None,
    ) -> dict[str, Any]:
        # This chunk is already being changed; normalize its index in the same
        # write. Preserve the historical summary and dialogue text.
        payload.update(self._canonical_payload(payload))
        summary = str(payload.get("summary") or "").strip()
        return self._row(
            point_id=str(row.get("id") or payload.get("chunk_id") or ""),
            kind="chunk",
            status=status,
            text=summary,
            dense_vector=(
                list(prepared_dense)
                if prepared_dense is not None
                else await self._embed_one(summary or " ")
            ),
            payload=payload,
            chunk_id=str(payload.get("chunk_id") or row.get("chunk_id") or ""),
            person_ids=_clean_people(payload.get("person_ids")),
            created_at_ms=int(row.get("created_at_ms") or updated_at_ms),
            updated_at_ms=updated_at_ms,
        )

    async def _upsert_rows(self, rows: list[dict[str, Any]]) -> None:
        if rows:
            await self._client.upsert(collection_name=self.collection_name, data=rows)

    async def _upsert_chunk_rows(self, rows: list[dict[str, Any]]) -> None:
        async with self._recent_index_write_lock:
            self._mark_recent_index_dirty()
            await self._upsert_rows(rows)
            self._apply_recent_index_rows(rows)

    async def _get_row(
        self,
        point_id: str,
        *,
        consistency_level: str = MILVUS_CONSISTENCY_LEVEL,
    ) -> dict[str, Any] | None:
        if not point_id:
            return None
        await timed_await("memory.milvus.ready_wait", self._ensure_ready())
        with latency_span("memory.milvus.get", operation="row", id_count=1,
                          consistency_level=consistency_level) as attributes:
            rows = await self._client.get(
                collection_name=self.collection_name,
                ids=[point_id],
                output_fields=[*_OUTPUT_FIELDS, "dense_vector"],
                consistency_level=consistency_level,
            )
            attributes["row_count"] = len(rows)
        if not rows:
            return None
        return _entity_to_row(rows[0])

    async def _query_rows(
        self,
        expr: str,
        *,
        limit: int,
        consistency_level: str = MILVUS_CONSISTENCY_LEVEL,
        order_by: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        await timed_await("memory.milvus.ready_wait", self._ensure_ready())
        kwargs: dict[str, Any] = {}
        if order_by:
            kwargs["order_by"] = order_by
        with latency_span("memory.milvus.query", operation="rows", limit=max(1, int(limit)),
                          consistency_level=consistency_level, ordered=bool(order_by)) as attributes:
            rows = await self._client.query(
                collection_name=self.collection_name,
                filter=expr,
                output_fields=_OUTPUT_FIELDS,
                limit=max(1, int(limit)),
                consistency_level=consistency_level,
                **kwargs,
            )
            attributes["row_count"] = len(rows)
        return [_entity_to_row(row) for row in rows]

    async def _read_frame_ids(
        self,
        frame_ids: list[str],
        *,
        limit: int,
        start_ms: int = 0,
        end_ms: int = 0,
    ) -> list[dict[str, Any]]:
        clean_ids = [item for item in frame_ids if item]
        if not clean_ids:
            return []
        await self._ensure_ready()
        rows = await self._client.get(
            collection_name=self.collection_name,
            ids=clean_ids,
            output_fields=_OUTPUT_FIELDS,
            consistency_level=MILVUS_CONSISTENCY_LEVEL,
        )
        frames = [_frame_item(_payload(_entity_to_row(row))) for row in rows]
        if end_ms > 0:
            frames = [frame for frame in frames if start_ms <= int(frame["ts_ms"]) < end_ms]
        return [frame for frame in frames if frame["frame_id"]][:limit]

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._evidence_history.close()
        client = self._client
        self._client = None
        self._collection_checked = False
        recent_index = self._recent_index
        self._recent_index = None
        if recent_index is not None:
            recent_index.close()
        if client is not None:
            await client.close()


_OUTPUT_FIELDS = [
    "id",
    "kind",
    "status",
    "person_keys",
    "chunk_id",
    "text",
    "payload_json",
    "created_at_ms",
    "updated_at_ms",
    "event_start_ms",
    "event_end_ms",
]


def _create_milvus_client_from_env() -> Any:
    from config import load_milvus_connection_config

    connection = load_milvus_connection_config()
    try:
        from pymilvus import AsyncMilvusClient
    except ImportError as exc:
        raise RuntimeError("pymilvus is required for MilvusMemoryStore") from exc
    return AsyncMilvusClient(**connection.client_kwargs())


def _chunk_text(segment: SegmentInput) -> str:
    return str(segment.summary or "").strip() or " "


def _chunk_from_payload(payload: dict[str, Any]) -> ChunkEntry:
    timestamp_ms = int(payload.get("timestamp_ms") or payload.get("end_ms") or payload.get("start_ms") or 0)
    return ChunkEntry(
        timestamp=_chunk_timestamp_text(payload, timestamp_ms),
        chunk_id=str(payload.get("chunk_id") or ""),
        session_id=str(payload.get("session_id") or ""),
        start_ms=int(payload.get("start_ms") or 0),
        end_ms=int(payload.get("end_ms") or timestamp_ms),
        people=tuple(_clean_people(payload.get("person_ids"))),
        summary_source=str(payload.get("summary_source") or "brain"),  # type: ignore[arg-type]
        summary=str(payload.get("summary") or payload.get("text") or ""),
        semantic_summary=str(payload.get("semantic_summary") or payload.get("summary") or payload.get("text") or ""),
        uncertainty=tuple(_string_list(payload.get("uncertainty"))),
        dialogue=tuple(
            dict(item)
            for item in (payload.get("dialogue") or [])
            if isinstance(item, dict)
        ),
        consolidated=bool(payload.get("consolidated")),
        source_chunk_ids=tuple(_string_list(payload.get("source_chunk_ids"))),
        media_spans=tuple(
            dict(item)
            for item in payload.get("media_spans") or []
            if isinstance(item, dict)
        ),
        frame_ids=tuple(_string_list(payload.get("frame_ids"))),
        merge_action=str(payload.get("merge_action") or "new"),  # type: ignore[arg-type]
        revision=int(payload.get("revision") or 1),
        segment_history=tuple(dict(item) for item in payload.get("segment_history") or ()
                              if isinstance(item, dict)),
    )


def _fact_search_item(payload: dict[str, Any], *, score: float = 0.0) -> dict[str, Any]:
    person_id = str(payload.get("person_id") or "")
    return {
        "fact_id": str(payload.get("fact_id") or ""),
        "person_id": person_id,
        "text": str(payload.get("text") or ""),
        "match": "hybrid",
        "score": score,
        "sources": list(payload.get("sources") or [
            {"source_type": "chunk", "source_id": chunk_id}
            for chunk_id in _string_list(payload.get("source_chunk_ids"))
        ]),
    }


def _chunk_search_item(payload: dict[str, Any], *, score: float = 0.0) -> dict[str, Any]:
    timestamp_ms = int(payload.get("timestamp_ms") or payload.get("end_ms") or payload.get("start_ms") or 0)
    return {
        "chunk_id": str(payload.get("chunk_id") or ""),
        "timestamp": _chunk_timestamp_text(payload, timestamp_ms),
        "start_ms": int(payload.get("start_ms") or 0),
        "end_ms": int(payload.get("end_ms") or timestamp_ms),
        "people": _clean_people(payload.get("person_ids")),
        "summary": str(payload.get("summary") or ""),
        "semantic_summary": str(payload.get("semantic_summary") or payload.get("summary") or ""),
        "dialogue": [
            dict(item)
            for item in (payload.get("dialogue") or [])
            if isinstance(item, dict)
        ],
        "summary_source": str(payload.get("summary_source") or "brain"),
        "frame_ids": _string_list(payload.get("frame_ids")),
        "source_chunk_ids": _string_list(payload.get("source_chunk_ids")),
        "media_spans": [
            dict(item)
            for item in payload.get("media_spans") or []
            if isinstance(item, dict)
        ],
        "merge_action": str(payload.get("merge_action") or "new"),
        "revision": int(payload.get("revision") or 1),
        "segment_history": list(payload.get("segment_history") or ()),
        "score": score,
    }


def _chunk_timestamp_text(payload: dict[str, Any], timestamp_ms: int) -> str:
    if timestamp_ms >= 946_684_800_000:
        return format_time_text(timestamp_ms)
    return str(payload.get("timestamp") or format_time_text(timestamp_ms))


def _frame_item(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "frame_id": str(payload.get("frame_id") or ""),
        "chunk_id": str(payload.get("chunk_id") or ""),
        "ts_ms": int(payload.get("ts_ms") or 0),
        "image_ref": str(payload.get("image_ref") or ""),
    }


def _frames_from_segment(segment: SegmentInput) -> list[dict[str, Any]]:
    refs = segment.refs if isinstance(segment.refs, dict) else {}
    raw_frames = refs.get("frames") or []
    if not isinstance(raw_frames, list):
        return []
    frames: list[dict[str, Any]] = []
    for item in raw_frames:
        if not isinstance(item, dict):
            continue
        frame_id = str(item.get("id") or "").strip()
        image_ref = str(item.get("image_ref") or "").strip()
        if not frame_id or not image_ref:
            continue
        frames.append({
            "id": frame_id,
            "ts_ms": int(item.get("ts_ms") or 0),
            "image_ref": image_ref,
        })
    return frames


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


def _frame_ids_from_results(*, facts: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    for fact in facts:
        for source in fact.get("sources") or []:
            if not isinstance(source, dict) or source.get("source_type") != "frame":
                continue
            ids.append(str(source.get("source_id") or ""))
    for chunk in chunks:
        ids.extend(_string_list(chunk.get("frame_ids")))
    return _dedupe(ids)


def _scope_kinds(scope: str, *, episodic_only: bool = False) -> list[str]:
    if scope == "fact":
        return ["fact"]
    if scope == "chunk":
        return ["chunk"]
    if episodic_only:
        return ["chunk", "memory_hour", "memory_day"]
    return ["fact", "chunk", "memory_hour", "memory_day"]


def _filter_expr(
    kinds: list[str],
    people: list[str] | None = None,
    *,
    start_ms: int = 0,
    end_ms: int = 0,
    include_unscoped: bool = True,
) -> str:
    kind_expr = " or ".join(f'kind == "{_expr_string(kind)}"' for kind in kinds)
    if not kind_expr:
        kind_expr = 'kind == "fact"'
    expr = f'status == "active" and ({kind_expr})'
    # ``end_ms > 0`` also covers a valid replay range beginning at 0ms.
    if end_ms > 0:
        expr += f" and event_end_ms >= {int(start_ms)} and event_start_ms < {int(end_ms)}"
    clean_people = _clean_people(people)
    if not clean_people:
        return expr
    person_expr = " or ".join(
        f'person_keys like "%|{_expr_string(person_id)}|%"'
        for person_id in clean_people
    )
    return f'{expr} and (person_keys == "" or {person_expr})' if include_unscoped else f'{expr} and ({person_expr})'


def _decode_search_cursor(
    cursor: str, mode: str, subject_id: str, start_ms: int, end_ms: int,
) -> tuple[int, str] | None:
    if not cursor:
        return None
    try:
        payload = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")))
        if [payload.get("mode"), payload.get("subject_id"), payload.get("start_ms"), payload.get("end_ms")] != [mode, subject_id, start_ms, end_ms]:
            raise ValueError("cursor belongs to another search")
        return int(payload["last_ms"]), str(payload["last_id"])
    except (ValueError, KeyError, TypeError, UnicodeError, binascii.Error) as exc:
        raise ValueError("invalid memory search cursor") from exc


def _encode_search_cursor(
    mode: str, subject_id: str, start_ms: int, end_ms: int, row: dict[str, Any],
) -> str:
    payload = {"mode": mode, "subject_id": subject_id, "start_ms": start_ms,
               "end_ms": end_ms, "last_ms": int(row.get("event_end_ms") or 0),
               "last_id": str(row.get("id") or "")}
    return base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()


def _event_range(payload: dict[str, Any]) -> tuple[int, int]:
    point_ms = int(payload.get("ts_ms") or payload.get("timestamp_ms") or 0)
    start_ms = int(payload.get("start_ms") or point_ms)
    end_ms = int(payload.get("end_ms") or point_ms or start_ms)
    return start_ms, end_ms


def _fact_filter_expr(person_id: str) -> str:
    clean_person_id = str(person_id or "").strip()
    if not clean_person_id:
        return 'kind == "fact" and status == "active" and person_keys == ""'
    return (
        'kind == "fact" and status == "active" and '
        f'person_keys like "%|{_expr_string(clean_person_id)}|%"'
    )


def _payload(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("payload_json")
    if isinstance(value, dict):
        return value
    try:
        payload = json.loads(str(value or "{}"))
    except json.JSONDecodeError:
        payload = {}
    if "kind" not in payload and row.get("kind"):
        payload["kind"] = row.get("kind")
    return payload


def _payload_json(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    if len(text.encode("utf-8")) > DEFAULT_PAYLOAD_MAX_LENGTH:
        raise ValueError("Memory payload exceeds Milvus capacity; evidence must not be truncated")
    return text


def _hit_to_row(hit: Any) -> dict[str, Any]:
    if isinstance(hit, dict):
        entity = hit.get("entity") if isinstance(hit.get("entity"), dict) else hit
        row = dict(entity)
        row.setdefault("id", hit.get("id"))
        row["_score"] = _hit_score(hit)
        return row
    entity = getattr(hit, "entity", None)
    if isinstance(entity, dict):
        row = dict(entity)
    else:
        row = {}
        get = getattr(hit, "get", None)
        if callable(get):
            for field in _OUTPUT_FIELDS:
                try:
                    row[field] = get(field)
                except Exception:
                    pass
    row.setdefault("id", getattr(hit, "id", ""))
    row["_score"] = _hit_score(hit)
    return row


def _hit_score(hit: Any) -> float:
    if isinstance(hit, dict):
        value = hit.get("distance")
        if value is None:
            value = hit.get("score")
    else:
        value = getattr(hit, "distance", None)
        if value is None:
            value = getattr(hit, "score", None)
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _row_score(row: dict[str, Any]) -> float:
    try:
        return float(row.get("_score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _person_key(value: Any) -> str:
    return str(value or "").strip()


def _debug_row(row: dict[str, Any]) -> dict[str, Any]:
    payload = _payload(row)
    kind = str(row.get("kind") or payload.get("kind") or "")
    summary = str(payload.get("summary") or "")
    text = str(row.get("text") or payload.get("text") or "")
    if kind == "chunk" and summary:
        text = summary
    item = {
        "id": str(row.get("id") or ""),
        "kind": kind,
        "status": str(row.get("status") or ""),
        "person_ids": _clean_people(payload.get("person_ids")),
        "chunk_id": str(row.get("chunk_id") or payload.get("chunk_id") or ""),
        "text": text or summary,
        "summary": summary,
        "created_at_ms": int(row.get("created_at_ms") or 0),
        "updated_at_ms": int(row.get("updated_at_ms") or 0),
        "event_start_ms": int(row.get("event_start_ms") or 0),
        "event_end_ms": int(row.get("event_end_ms") or 0),
        "payload": payload,
    }
    if item["kind"] == "person_identity":
        item.update({
            "name": str(payload.get("name") or ""),
            "description": str(payload.get("description") or ""),
            "confidence": _float(payload.get("confidence")),
            "formed_at_ms": int(payload.get("formed_at_ms") or 0),
        })
    return item


def _entity_to_row(entity: Any) -> dict[str, Any]:
    if isinstance(entity, dict):
        return dict(entity)
    return {field: getattr(entity, field, None) for field in [*_OUTPUT_FIELDS, "dense_vector"]}


def _collection_field_names(info: Any) -> set[str]:
    fields = info.get("fields") if isinstance(info, dict) else getattr(info, "fields", [])
    names: set[str] = set()
    for field in fields or []:
        if isinstance(field, dict):
            name = field.get("name") or field.get("field_name")
        else:
            name = getattr(field, "name", None)
        if name:
            names.add(str(name))
    return names


def _collection_field_params(info: Any, field_name: str) -> dict[str, Any]:
    fields = info.get("fields") if isinstance(info, dict) else getattr(info, "fields", [])
    for field in fields or []:
        if isinstance(field, dict):
            name = field.get("name") or field.get("field_name")
            params = field.get("params") or {}
        else:
            name = getattr(field, "name", None)
            params = getattr(field, "params", {})
        if str(name or "") == field_name and isinstance(params, dict):
            return dict(params)
    return {}


def _clean_people(value: Any) -> list[str]:
    return _dedupe(_string_list(value))


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    return [str(item or "").strip() for item in value if str(item or "").strip()]


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _person_keys(people: list[str]) -> str:
    return "".join(f"|{person_id}|" for person_id in _clean_people(people))


def _tail(chunks: tuple[ChunkEntry, ...], limit: int) -> tuple[ChunkEntry, ...]:
    if limit <= 0:
        return chunks
    return chunks[-limit:] if limit < len(chunks) else chunks


def _fact_id(person_id: str, text: str) -> str:
    digest = hashlib.sha1(f"{person_id}\0{text}".encode("utf-8")).hexdigest()
    return f"fact_{digest[:24]}"


def _person_identity_id(person_id: str) -> str:
    return f"person_identity:{str(person_id or '').strip()}"


def _float(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value or 0.0)))
    except (TypeError, ValueError):
        return 0.0


def _clean_evidence_sources(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    clean: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for source in sources:
        source_type = str(source.get("source_type") or "").strip()
        source_id = str(source.get("source_id") or "").strip()
        if not source_type or not source_id:
            continue
        key = (source_type, source_id)
        if key in seen:
            continue
        seen.add(key)
        clean.append({"source_type": source_type, "source_id": source_id})
    return clean


def _truncate(text: str, max_len: int) -> str:
    value = str(text or "")
    return value if len(value) <= max_len else value[:max_len]


def _expr_string(value: str) -> str:
    return str(value or "").replace("\\", "\\\\").replace('"', '\\"')
