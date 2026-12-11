# Copyright 2026 OPPO
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared memory engine: persistent event, identity, and long-term fact state."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from config import load_memory_runtime_config
from utils.observer import emit_event
from utils.telemetry import record_span
from utils.timing import latency_span, timed_await, timed_operation, timed_to_thread

from main_agent.memory.models import (
    ChunkEntry,
    ChunkMergeDecision,
    ConsolidationResult,
    IdentityMemory,
    MemoryIngestResult,
    MemoryView,
    PersonMemory,
    SegmentInput,
    compose_chunk_summary,
    _chunk_to_dict,
)
from main_agent.memory.episodic.lifecycle import pending_window, source_coverage
from main_agent.memory.async_operations import AsyncOperations, OperationBusyError, consume_result
from main_agent.memory.episodic.chunk_merge import decision_from_segment, segment_media_spans
from main_agent.memory.episodic.history import (
    EvidenceHistoryStore, CurrentSummaryRequiredError, StaleSummaryContextError,
    segment_history, validate_summary_base,
)
from main_agent.memory.people.keys import is_memory_person_key, reliable_face
from main_agent.memory.episodic.dialogue import DialogueStore
from main_agent.memory.storage.milvus import MilvusMemoryStore
from main_agent.memory.people.presence import PersonPresenceStore
from main_agent.memory.people.observations import observation_location
from main_agent.memory.objects.config import load_object_config
from main_agent.memory.storage.objects import create_object_store
from main_agent.memory.storage.namespace import namespaced_memory_root
from main_agent.memory.retrieval.scope import retrieval_scope
from main_agent.memory.people.names import PersonNameIndex
from main_agent.memory.retrieval.request import normalize_search_request, parse_time_window

from main_agent.memory.facts.consolidation import (
    ConsolidationPatch,
    Consolidator,
    FactMaintenancePatch,
    _bounded_fact_records,
    _bounded_person_fact_records,
    _clip_middle,
    _compact_consolidation_chunk,
    _consolidation_prompt_length,
    _create_default_consolidator,
    _fact_snapshot_hash,
)

logger = logging.getLogger(__name__)

DEFAULT_ROOT_PATH = "data/memory"
DEFAULT_MEMORY_CHUNK_WINDOW = 8
DEFAULT_CONSOLIDATE_EVERY = 8
DEFAULT_CONSOLIDATE_MAX_PROMPT_CHARS = 60_000
DEFAULT_CONSOLIDATE_CHUNK_MAX_CHARS = 10_000
DEFAULT_CONSOLIDATE_PERSON_FACT_LIMIT = 20
DEFAULT_CONSOLIDATE_TOTAL_PERSON_FACT_LIMIT = 60
DEFAULT_CONSOLIDATE_GENERAL_FACT_LIMIT = 40
DEFAULT_CONSOLIDATE_FACT_MAX_CHARS = 300
DEFAULT_CONTEXT_FACT_LIMIT = 5
DEFAULT_CONTEXT_CHUNK_LIMIT = 2
DEFAULT_CONTEXT_MAX_CHARS = 4000
DEFAULT_DIALOGUE_FALLBACK_MAX_AGE_MS = 5 * 60 * 1000
# Logical event boundaries are semantic decisions made by Brain.  A duration
# cap can still be configured for deployments that need one, but enabling a
# short cap by default turns an otherwise valid merge into a duplicate ``new``
# chunk whose text already contains the previous event.
DEFAULT_CHUNK_MERGE_MAX_DURATION_MS = 0
DEFAULT_CHUNK_MERGE_MAX_SUMMARY_CHARS = 2_000
DEFAULT_CHUNK_MERGE_MAX_GAP_MS = 15_000


@dataclass
class ConsolidationWork:
    chunks: tuple[ChunkEntry, ...]
    versions: dict[str, int]
    patch: ConsolidationPatch | None = None
    stage: str = "extract"
    attempts: int = 0
    added: int = 0


class MemoryBackend:
    """Factory-owned shared memory engine; session workers live in MemoryService."""

    def __init__(
        self,
        root_path: str | Path | None = None,
        *,
        store: Any | None = None,
        consolidator: "Consolidator | None" = None,
        chunk_merge_enabled: bool | None = None,
        consolidate_every: int | None = None,
        context_fact_limit: int | None = None,
        context_chunk_limit: int | None = None,
        context_max_chars: int | None = None,
        dialogue_fallback_max_age_ms: int | None = None,
        object_config: Any | None = None,
        storage_namespace: str | None = None,
    ) -> None:
        self._root = namespaced_memory_root(DEFAULT_ROOT_PATH) if root_path is None else Path(root_path)
        self._root.mkdir(parents=True, exist_ok=True)
        self._store = store or _create_default_store(self._root)
        self._name_index = PersonNameIndex()
        self._name_refresh_at = 0.0
        self._name_refresh_lock = asyncio.Lock()
        self._dialogue_store = DialogueStore(self._root / "dialogue.sqlite3")
        self._presence_store = PersonPresenceStore(self._root / "person_presence.sqlite3")
        object_config = object_config or load_object_config()
        self._presence_location_max_age_ms = object_config.location_max_age_ms
        from main_agent.memory.storage.namespace import memory_namespace
        self.object_store = create_object_store(self._root, object_config, namespace=storage_namespace)
        self._consolidator = consolidator or _create_default_consolidator()
        self._lock = asyncio.Lock()
        self._ingest_lock = asyncio.Lock()
        self._operations = AsyncOperations()
        self._storage_timeout = max(.05, float(os.environ.get("MEMORY_STORAGE_TIMEOUT_SEC", "15")))
        self._model_timeout = max(.05, float(os.environ.get("MEMORY_CONSOLIDATION_TIMEOUT_SEC", "120")))
        self._consolidation_work: ConsolidationWork | None = None
        self._failed_summary_versions: dict[str, int] = {}
        self._summary_generation_ms: dict[str, float] = {}
        self._empty_summary_evidence: EvidenceHistoryStore | None = None
        self._consolidation_tasks: dict[str, asyncio.Task] = {}
        self._consolidation_lock = asyncio.Lock()
        self._consolidating_ids: dict[str, int] = {}
        self._closed_summary_ids: set[str] = set()
        self._consolidation_revision = 0
        # Process-local context only: never restore summaries from storage.
        self._chunk_snapshot: tuple[ChunkEntry, ...] = ()
        # Only work admitted by this process may enter automatic consolidation.
        # IDs/versions survive context-cache eviction, but never process restart.
        self._consolidation_pending: dict[str, int] = {}
        self._fact_maintenance_task: asyncio.Task | None = None
        self._fact_maintenance_enabled = _env_bool(
            "MEMORY_FACT_MAINTENANCE_ENABLED", True
        )
        self._fact_maintenance_interval_sec = max(1, int(os.environ.get(
            "MEMORY_FACT_MAINTENANCE_INTERVAL_SEC", "600"
        )))
        self._fact_maintenance_max_chars = max(1, int(os.environ.get(
            "MEMORY_FACT_MAX_CHARS", "200"
        )))
        self._last_maintained_fact_hash = ""
        self._consolidate_every = max(1, int(
            consolidate_every if consolidate_every is not None
            else os.environ.get("MEMORY_CONSOLIDATE_EVERY", DEFAULT_CONSOLIDATE_EVERY)
        ))
        self._consolidate_max_prompt_chars = max(1, int(os.environ.get(
            "MEMORY_CONSOLIDATE_MAX_PROMPT_CHARS",
            DEFAULT_CONSOLIDATE_MAX_PROMPT_CHARS,
        )))
        self._consolidate_chunk_max_chars = max(1, int(os.environ.get(
            "MEMORY_CONSOLIDATE_CHUNK_MAX_CHARS",
            DEFAULT_CONSOLIDATE_CHUNK_MAX_CHARS,
        )))
        self._consolidate_person_fact_limit = max(0, int(os.environ.get(
            "MEMORY_CONSOLIDATE_PERSON_FACT_LIMIT",
            DEFAULT_CONSOLIDATE_PERSON_FACT_LIMIT,
        )))
        self._consolidate_total_person_fact_limit = max(0, int(os.environ.get(
            "MEMORY_CONSOLIDATE_TOTAL_PERSON_FACT_LIMIT",
            DEFAULT_CONSOLIDATE_TOTAL_PERSON_FACT_LIMIT,
        )))
        self._consolidate_general_fact_limit = max(0, int(os.environ.get(
            "MEMORY_CONSOLIDATE_GENERAL_FACT_LIMIT",
            DEFAULT_CONSOLIDATE_GENERAL_FACT_LIMIT,
        )))
        self._consolidate_fact_max_chars = max(1, int(os.environ.get(
            "MEMORY_CONSOLIDATE_FACT_MAX_CHARS",
            DEFAULT_CONSOLIDATE_FACT_MAX_CHARS,
        )))
        self._context_fact_limit = max(0, int(
            context_fact_limit if context_fact_limit is not None
            else os.environ.get("MEMORY_CONTEXT_FACT_LIMIT", DEFAULT_CONTEXT_FACT_LIMIT)
        ))
        self._context_chunk_limit = max(0, int(
            context_chunk_limit if context_chunk_limit is not None
            else os.environ.get("MEMORY_CONTEXT_CHUNK_LIMIT", DEFAULT_CONTEXT_CHUNK_LIMIT)
        ))
        self._context_max_chars = max(0, int(
            context_max_chars if context_max_chars is not None
            else os.environ.get("MEMORY_CONTEXT_MAX_CHARS", DEFAULT_CONTEXT_MAX_CHARS)
        ))
        self._dialogue_fallback_max_age_ms = max(0, int(
            dialogue_fallback_max_age_ms if dialogue_fallback_max_age_ms is not None
            else os.environ.get(
                "MEMORY_DIALOGUE_FALLBACK_MAX_AGE_MS",
                DEFAULT_DIALOGUE_FALLBACK_MAX_AGE_MS,
            )
        ))
        self._chunk_merge_enabled = (
            _env_bool("MEMORY_CHUNK_MERGE_ENABLED", True)
            if chunk_merge_enabled is None
            else bool(chunk_merge_enabled)
        )
        self._chunk_merge_max_duration_ms = max(0, int(os.environ.get(
            "MEMORY_CHUNK_MERGE_MAX_DURATION_MS",
            DEFAULT_CHUNK_MERGE_MAX_DURATION_MS,
        )))
        self._chunk_merge_max_source_chunks = max(1, int(os.environ.get(
            "MEMORY_CHUNK_MERGE_MAX_SOURCE_CHUNKS",
            load_memory_runtime_config().summary_merge.max_source_chunks,
        )))
        self._chunk_merge_max_summary_chars = max(1, int(os.environ.get(
            "MEMORY_CHUNK_MERGE_MAX_SUMMARY_CHARS",
            DEFAULT_CHUNK_MERGE_MAX_SUMMARY_CHARS,
        )))
        self._chunk_merge_max_gap_ms = max(0, int(os.environ.get(
            "MEMORY_CHUNK_MERGE_MAX_GAP_MS",
            DEFAULT_CHUNK_MERGE_MAX_GAP_MS,
        )))
        self._closed = False

    # ── public API ──

    async def ingest_dialogue(self, *, session_id: str, chunk_id: str, dialogue: list) -> None:
        await asyncio.to_thread(self._dialogue_store.append, session_id, chunk_id, dialogue)

    async def read_dialogue(self, session_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._dialogue_store.read, session_id, limit)

    @timed_operation("memory.auto_retrieve.uncovered_dialogue")
    async def read_uncovered_dialogue(
        self,
        session_id: str,
        *,
        limit: int = 100,
        now_ms: int = 0,
    ) -> list[dict[str, Any]]:
        turns = await timed_to_thread(
            "memory.sqlite.dialogue_read",
            self._dialogue_store.read_uncovered,
            session_id,
            limit,
        )
        # Backfill coverage for databases created before dialogue_coverage existed.
        # The local recent-chunk index contains both active canonical chunks and
        # physical chunks absorbed by a merge, so an evicted summary is not
        # mistaken for failed persistence merely because it is outside the
        # automatic recent_chunks window.
        chunk_ids = sorted({
            str(turn.get("chunk_id") or "").strip()
            for turn in turns
            if str(turn.get("chunk_id") or "").strip()
        })
        persisted_reader = getattr(self._store, "persisted_chunk_ids", None)
        if chunk_ids and callable(persisted_reader):
            try:
                persisted = set(await persisted_reader(chunk_ids) or ())
            except Exception:
                logger.exception("Failed to reconcile persisted dialogue coverage")
                persisted = set()
            if persisted:
                await timed_to_thread(
                    "memory.sqlite.dialogue_mark_covered",
                    self._dialogue_store.mark_covered,
                    session_id,
                    persisted,
                )
                turns = [
                    turn for turn in turns
                    if str(turn.get("chunk_id") or "").strip() not in persisted
                ]
        if now_ms > 0 and self._dialogue_fallback_max_age_ms > 0:
            cutoff_ms = now_ms - self._dialogue_fallback_max_age_ms
            turns = [
                turn for turn in turns
                if int(turn.get("ts_ms") or 0) >= cutoff_ms
            ]
        return turns

    async def take_note(self, text: str) -> int:
        return await self._operations.run("mutation", lambda: self._take_note(text), self._storage_timeout)

    async def _take_note(self, text: str) -> int:
        """Persist one model-normalized, self-contained note as a long-term fact."""
        note = str(text or "").strip()
        if not note:
            raise ValueError("take_note text must not be empty")
        writer = getattr(self._store, "append_general_facts", None)
        if not callable(writer):
            raise TypeError("memory store must implement append_general_facts()")
        async with self._lock:
            return int(await writer([note], source="take_note"))

    async def _summary_chunks(self, segment: SegmentInput) -> tuple[ChunkEntry, ...]:
        """Durable write/retry checks, never used to populate automatic context."""
        reader = getattr(self._store, "read_chunks_for_session", None)
        if callable(reader):
            return tuple(await reader(
                segment.session_id, limit=0,
                start_ms=max(0, int(segment.start_ms or 0) - self._chunk_merge_max_gap_ms),
                end_ms=int(segment.end_ms or segment.timestamp_ms or 0),
            ))
        return tuple(chunk for chunk in await self._store.read_chunks(limit=0)
                     if chunk.session_id == segment.session_id
                     and chunk.end_ms >= max(0, segment.start_ms - self._chunk_merge_max_gap_ms)
                     and chunk.start_ms <= int(segment.end_ms or segment.timestamp_ms))

    async def read_summary_predecessor(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Read this process's last eligible summary; a cache miss stays empty."""
        segment = SegmentInput.from_dict(payload)
        # No await: cache selection and copying cannot interleave with publication
        # on this event loop. Never wait for remote writes on _ingest_lock here;
        # ingestion validates the returned base ID/revision before committing.
        previous = self._cached_summary_predecessor(segment)
        return asdict(previous) if previous else None

    def _cached_summary_predecessor(self, segment: SegmentInput) -> ChunkEntry | None:
        start_ms = max(0, int(segment.start_ms or 0) - self._chunk_merge_max_gap_ms)
        end_ms = int(segment.end_ms or segment.timestamp_ms or 0)
        return next((chunk for chunk in reversed(self._chunk_snapshot)
                     if chunk.session_id == segment.session_id
                     and chunk.chunk_id != segment.chunk_id
                     and not chunk.consolidated
                     and chunk.chunk_id not in self._closed_summary_ids
                     and chunk.end_ms >= start_ms and chunk.start_ms <= end_ms), None)

    def _cache_summary_chunks(self, chunks: tuple[ChunkEntry, ...]) -> None:
        """Publish acknowledged canonical versions and remove absorbed sources."""
        absorbed = {source for chunk in chunks for source in chunk.source_chunk_ids
                    if source != chunk.chunk_id}
        for source in absorbed:
            self._consolidation_pending.pop(source, None)
        rows = {chunk.chunk_id: chunk for chunk in self._chunk_snapshot
                if chunk.chunk_id not in absorbed}
        for chunk in chunks:
            previous = rows.get(chunk.chunk_id)
            if previous is None or chunk.revision >= previous.revision:
                rows[chunk.chunk_id] = chunk
                if not chunk.consolidated:
                    self._consolidation_pending[chunk.chunk_id] = chunk.revision
        # Bound full evidence retained in RAM. Eviction never triggers a DB read.
        self._chunk_snapshot = tuple(sorted(rows.values(), key=lambda c: (c.end_ms, c.chunk_id))[-128:])

    def _complete_cached_summaries(self, versions: dict[str, int]) -> None:
        # Keep retirement metadata for Runtime; do not load missing cache entries.
        for key, version in versions.items():
            pending_version = self._consolidation_pending.get(key)
            # A merge may have committed even if its acknowledgement was lost.
            # A confirmed newer completion also finishes that older pending ID.
            if pending_version is not None and pending_version <= version:
                self._consolidation_pending.pop(key)
        if not any(not c.consolidated and versions.get(c.chunk_id) == c.revision
                   for c in self._chunk_snapshot):
            return
        self._chunk_snapshot = tuple(
            replace(c, consolidated=True) if versions.get(c.chunk_id) == c.revision else c
            for c in self._chunk_snapshot
        )
        self._consolidation_revision += 2

    async def ingest_segment_summary(
        self,
        summary: SegmentInput | dict[str, Any],
    ) -> MemoryIngestResult:
        """Bound the complete write, including lock waits and embedding."""
        return await self._operations.run("mutation", lambda: self._ingest_segment_summary(summary), self._storage_timeout)

    async def _ingest_segment_summary(self, summary: SegmentInput | dict[str, Any]) -> MemoryIngestResult:
        """Persist one Brain summary and optionally fold it into its predecessor."""
        segment = summary if isinstance(summary, SegmentInput) else SegmentInput.from_dict(summary)
        if segment.refs.get("summary_empty"):
            if (segment.refs.get("dialogue") or segment.refs.get("frames") or
                    any(item.get("text") for item in segment.refs.get("segment_events") or ())):
                raise ValueError("A segment with semantic evidence cannot be marked empty")
            async with self._ingest_lock:
                if self._empty_summary_evidence is None:
                    self._empty_summary_evidence = EvidenceHistoryStore(
                        self._root / "summary_evidence.sqlite3",
                        namespace=str(getattr(self._store, "collection_name", "local")),
                    )
                await asyncio.to_thread(self._empty_summary_evidence.put, segment_history(segment))
                await asyncio.to_thread(self._dialogue_store.mark_covered,
                                        segment.session_id, (segment.chunk_id,))
            emit_event("memory", "chunk_merge_applied", {
                "chunk_id": segment.chunk_id, "session_id": segment.session_id,
                "previous_chunk_id": "", "requested_action": "new", "applied_action": "new",
                "reason": "no_summary_evidence", "source_chunk_count": 0,
            })
            return MemoryIngestResult(action="new", reason="no_summary_evidence")
        await self.ingest_dialogue(
            session_id=segment.session_id, chunk_id=segment.chunk_id,
            dialogue=list(segment.refs.get("dialogue") or ()),
        )
        due: list[str] = []
        decision = decision_from_segment(segment)
        previous: ChunkEntry | None = None
        canonical_chunks: tuple[ChunkEntry, ...] = ()
        absorbed_chunk_ids: tuple[str, ...] = ()

        async with self._ingest_lock:
            # _ingest_lock already keeps predecessor selection stable across
            # concurrent segment ingests. Do not hold the mutation lock while
            # a Strong-consistency store read performs network I/O.
            chunks = await self._summary_chunks(segment)
            # A retry may arrive after merge succeeded but before its caller
            # acknowledged the durable result. Never append an absorbed source
            # again, or overwrite an already-split canonical tail.
            covered = tuple(chunk for chunk in chunks if
                segment.chunk_id in chunk.source_chunk_ids
                and (chunk.chunk_id != segment.chunk_id or chunk.merge_action == "split"))
            if covered:
                async with self._lock:
                    self._cache_summary_chunks(covered)
                    self._consolidation_revision += 2
                await asyncio.to_thread(
                    self._dialogue_store.mark_covered, segment.session_id, (segment.chunk_id,),
                )
                return MemoryIngestResult(
                    action="split" if any(c.merge_action == "split" for c in covered) else "merge",
                    canonical_chunks=covered,
                    absorbed_chunk_ids=(segment.chunk_id,),
                    reason="source_already_applied",
                )
            # An append can succeed before a subsequent operation fails. That
            # row is the current chunk, not its own merge predecessor.
            existing_current = next((chunk for chunk in chunks if chunk.chunk_id == segment.chunk_id), None)
            previous = self._cached_summary_predecessor(segment)
            validate_summary_base(segment, previous)

            requested_decision = decision
            rejection_reason = self._adaptive_merge_rejection_reason(
                previous,
                segment,
                decision,
            )
            if decision.action != "new" and rejection_reason:
                raise CurrentSummaryRequiredError(rejection_reason)
            replace_current = existing_current is not None and rejection_reason and (
                existing_current.semantic_summary or existing_current.summary
            ) != segment.summary

            # Milvus embeddings are remote calls and can take seconds.  Stores
            # may opt into preparing them before the short mutation critical
            # section; stores without this extension keep the legacy contract.
            prepare_started = time.perf_counter()
            append_preparer = getattr(self._store, "prepare_chunk_append", None)
            merge_preparer = getattr(self._store, "prepare_chunk_merge", None)
            append_prepare_task = (
                asyncio.create_task(append_preparer(segment))
                if callable(append_preparer) and existing_current is None
                else None
            )
            merge_prepare_task = (
                asyncio.create_task(merge_preparer(previous, segment, decision))
                if (
                    callable(merge_preparer)
                    and previous is not None
                    and decision.action != "new"
                )
                else None
            )
            if append_prepare_task is not None and merge_prepare_task is not None:
                prepared_append, prepared_merge = await asyncio.gather(
                    append_prepare_task,
                    merge_prepare_task,
                )
            elif append_prepare_task is not None:
                prepared_append = await append_prepare_task
                prepared_merge = None
            elif merge_prepare_task is not None:
                prepared_append = None
                prepared_merge = await merge_prepare_task
            else:
                prepared_append = None
                prepared_merge = None
            if append_prepare_task is not None or merge_prepare_task is not None:
                record_span(
                    "memory.chunk_prepare",
                    (time.perf_counter() - prepare_started) * 1000,
                    blocking=False,
                    attributes={
                        "append_prepared": append_prepare_task is not None,
                        "merge_prepared": merge_prepare_task is not None,
                    },
                )

            async with self._lock:
                if previous is not None and previous.chunk_id in self._closed_summary_ids:
                    raise StaleSummaryContextError("summary predecessor was sealed for consolidation")
                self._consolidation_revision += 1
                try:
                    if existing_current is not None and not replace_current:
                        paths = []  # Resume after append; never duplicate its row.
                    elif append_prepare_task is not None:
                        paths = await self._store.append_chunk(
                            segment,
                            prepared_dense=prepared_append,
                        )
                    else:
                        paths = await self._store.append_chunk(segment)
                    await self._record_segment_presence(segment)
                    apply_merge = getattr(self._store, "apply_chunk_merge", None)
                    if (
                        previous is not None
                        and decision.action != "new"
                        and callable(apply_merge)
                    ):
                        try:
                            if merge_prepare_task is not None:
                                merged = await apply_merge(
                                    previous,
                                    segment,
                                    decision,
                                    prepared_dense=prepared_merge,
                                )
                            else:
                                merged = await apply_merge(previous, segment, decision)
                            canonical_chunks = tuple(merged)
                            if not canonical_chunks:
                                raise RuntimeError("Memory store did not apply the requested chunk merge")
                        except StaleSummaryContextError:
                            raise
                        except Exception:
                            logger.exception(
                                "Memory store failed to apply chunk merge action=%s current=%s",
                                decision.action,
                                segment.chunk_id,
                            )
                            raise
                    if not canonical_chunks:
                        canonical_chunks = (
                            existing_current if existing_current is not None and not replace_current
                            else _segment_chunk_entry(segment),
                        )
                    if decision.action in {"extend", "merge"} and previous is not None:
                        absorbed_chunk_ids = (segment.chunk_id,)
                    self._cache_summary_chunks(canonical_chunks)
                    self._summary_generation_ms[segment.chunk_id] = max(0.0, float(
                        segment.refs.get("summary_generation_ms") or 0))
                    pending_count = len(self._consolidation_pending)
                    # A full batch seals its canonical versions; later evidence
                    # starts a new chunk instead of mutating the submitted batch.
                    if pending_count >= self._consolidate_every:
                        due.append("__all__")
                finally:
                    self._consolidation_revision += 1
        logger.info(
            "MemoryBackend ingested chunk_id=%s people=%s paths=%d merge_action=%s",
            segment.chunk_id,
            segment.people or (),
            len(paths),
            decision.action,
        )
        emit_event("memory", "chunk_merge_applied", {
            "chunk_id": segment.chunk_id,
            "session_id": segment.session_id,
            "previous_chunk_id": previous.chunk_id if previous is not None else "",
            "requested_action": requested_decision.action,
            "requested_reason": requested_decision.reason,
            "applied_action": decision.action,
            "reason": decision.reason,
            "source_chunk_count": sum(
                len(chunk.source_chunk_ids or (chunk.chunk_id,))
                for chunk in canonical_chunks
            ),
        })
        for key in due:
            try:
                self._schedule_consolidation(key)
            except Exception:
                logger.exception(
                    "Chunk %s persisted; consolidation scheduling failed",
                    segment.chunk_id,
                )
        await asyncio.to_thread(
            self._dialogue_store.mark_covered,
            segment.session_id,
            (segment.chunk_id,),
        )
        return MemoryIngestResult(
            action=decision.action,
            canonical_chunks=canonical_chunks,
            absorbed_chunk_ids=absorbed_chunk_ids,
            reason=decision.reason,
        )

    async def _resolve_stored_subject(self, key: str) -> str | None:
        """Person keys are FaceIdentity ids; nothing needs translating."""
        return str(key or "").strip() or None

    async def record_person_observations(self, observations: list[dict[str, Any]], *, session_id: str) -> None:
        """Persist code-owned confirmed sightings independently of LLM summaries."""
        accepted, people = [], []
        for observation in observations:
            if not isinstance(observation, dict):
                continue
            key = str(observation.get("person_key") or "")
            parts = key.split(":", 2)
            if len(parts) != 3 or parts[0] != "face" or not all(parts[1:]):
                continue
            source = observation.get("source") or {}
            if source.get("session_id") != session_id or int(observation.get("observed_at_ms") or 0) <= 0:
                continue
            accepted.append(observation)
            people.append(parts[2])
        if accepted:
            timestamps = [int(item["observed_at_ms"]) for item in accepted]
            await self._record_segment_presence(SegmentInput(chunk_id="", timestamp_ms=max(timestamps), session_id=session_id,
                start_ms=min(timestamps), end_ms=max(timestamps), people=tuple(dict.fromkeys(people)),
                refs={"person_observations": accepted}))

    async def _record_segment_presence(self, segment: SegmentInput) -> None:
        if "person_observations" not in segment.refs:
            # Compatibility for summaries produced before same-frame evidence existed.
            await asyncio.to_thread(self._presence_store.record, segment.people,
                                   seen_at_ms=int(segment.end_ms or segment.timestamp_ms or 0))
            return
        for observation in segment.refs.get("person_observations") or ():
            if not isinstance(observation, dict):
                continue
            source = observation.get("source") or {}
            timestamp = int(observation.get("observed_at_ms") or 0)
            if source.get("session_id") != segment.session_id or timestamp <= 0:
                continue
            if ((segment.start_ms and timestamp < segment.start_ms)
                    or (segment.end_ms and timestamp > segment.end_ms)):
                continue
            key = str(observation.get("person_key") or "")
            parts = key.split(":", 2)
            if len(parts) != 3 or parts[0] != "face":
                continue
            subject = parts[2]
            if subject not in segment.people:
                continue
            location = observation_location(
                observation.get("location_context") or {}, timestamp_ms=timestamp,
                source_id=str(source.get("source_id") or ""),
                max_age_ms=self._presence_location_max_age_ms,
            )
            await asyncio.to_thread(self._presence_store.record, (subject,),
                                   seen_at_ms=timestamp, location=location, source=source)

    async def _read_subject_presence(self, subject_id: str) -> int:
        return await self._read_presence_aliases(subject_id, observations=False)

    async def _read_subject_observation(self, subject_id: str) -> dict:
        return await self._read_presence_aliases(subject_id, observations=True)

    async def _read_presence_aliases(self, subject_id: str, *, observations: bool):
        reader = self._presence_store.read_observation if observations else self._presence_store.read
        return await timed_to_thread("memory.sqlite.presence_read", reader, subject_id)

    def _can_adaptively_merge(
        self,
        previous: ChunkEntry | None,
        current: SegmentInput,
    ) -> bool:
        return not self._adaptive_merge_rejection_reason(
            previous,
            current,
            decision_from_segment(current),
        )

    def _adaptive_merge_rejection_reason(
        self,
        previous: ChunkEntry | None,
        current: SegmentInput,
        decision: ChunkMergeDecision | None = None,
    ) -> str:
        if not self._chunk_merge_enabled:
            return "merge_disabled"
        if previous is None:
            return "previous_chunk_not_found"
        if previous.chunk_id == current.chunk_id:
            return "self_merge_forbidden"
        if not callable(getattr(self._store, "apply_chunk_merge", None)):
            return "store_merge_unsupported"
        if previous.summary_source != "brain" or current.summary_source != "brain":
            return "summary_source_not_brain"
        if not previous.summary.strip() or not current.summary.strip():
            return "summary_empty"
        if previous.session_id != current.session_id:
            return "session_mismatch"

        current_start = int(current.start_ms or 0)
        current_end = int(current.end_ms or current.timestamp_ms or current_start)
        previous_start = int(previous.start_ms or 0)
        previous_end = int(previous.end_ms or previous_start)
        if current_end <= current_start or previous_end < previous_start:
            return "invalid_time_range"
        if current_start - previous_end > self._chunk_merge_max_gap_ms:
            return "gap_too_large"
        if (
            self._chunk_merge_max_duration_ms > 0
            and current_end - previous_start > self._chunk_merge_max_duration_ms
        ):
            return "event_too_long"
        source_count = len(previous.source_chunk_ids or (previous.chunk_id,))
        if source_count >= self._chunk_merge_max_source_chunks:
            return "source_chunk_limit_reached"
        requested = decision or decision_from_segment(current)
        if requested.action == "extend":
            resulting_semantic = str(
                previous.semantic_summary or previous.summary or ""
            ).strip()
        else:
            # For merge/split the model output is already the complete merged
            # semantic summary.  Adding the previous summary again double
            # counts it and rejects progressively merged events too early.
            resulting_semantic = str(requested.summary or current.summary or "").strip()
        if len(resulting_semantic) > self._chunk_merge_max_summary_chars:
            return "summary_too_long"
        return ""

    @retrieval_scope
    async def retrieve(
        self,
        query: dict[str, Any] | None = None,
        *,
        people: list[str] | None = None,
    ) -> MemoryView:
        """Read the small automatic context supplied to Brain.

        Accepts either a Brain v2 query dict (with ``visual_frames`` whose
        faces carry person_ids) or an explicit ``people`` list.
        """
        identity_started = time.perf_counter()
        resolved_people = _resolve_people_from_query(query, people)
        record_span(
            "memory.auto_retrieve.identity",
            (time.perf_counter() - identity_started) * 1000,
            attributes={"people_count": len(resolved_people)},
        )
        # Automatic context is a latency-sensitive, read-only snapshot.  Store
        # implementations already provide their own concurrency controls, and
        # a slightly stale view is preferable to waiting behind remote
        # embedding or Milvus writes on the agent-wide mutation lock.
        record_span(
            "memory.auto_retrieve.lock_wait",
            0.0,
            attributes={"lock_mode": "lock_free"},
        )
        retrieve_started = time.perf_counter()

        async def read_person(person_id: str) -> PersonMemory:
            identity_reader = getattr(self._store, "read_person_identity", None)

            async def read_identity() -> IdentityMemory | None:
                if not callable(identity_reader):
                    return None
                return await identity_reader(person_id)

            identity, facts, last_seen = await asyncio.gather(
                timed_await("memory.auto_retrieve.person_identity", read_identity(), person_id=person_id),
                timed_await("memory.auto_retrieve.person_facts", self._store.read_person_facts(
                    person_id, limit=self._context_fact_limit,
                ), person_id=person_id),
                timed_await(
                    "memory.auto_retrieve.person_presence", self._read_subject_observation(person_id),
                    person_id=person_id,
                ),
            )
            return PersonMemory(
                person_id=person_id,
                identity=identity,
                facts=facts,
                last_seen_at_ms=int(last_seen.get("observed_at_ms") or 0),
                last_seen=last_seen,
            )

        people_task = asyncio.gather(*(read_person(person_id) for person_id in resolved_people))
        general_facts_task = asyncio.create_task(
            timed_await("memory.auto_retrieve.general_facts",
                        self._store.read_general_facts(limit=self._context_fact_limit))
        )
        person_memories_list, general_facts = await asyncio.gather(
            people_task,
            general_facts_task,
        )
        session_id = str((query or {}).get("session_id") or "")
        recent_chunks = tuple(c for c in self._chunk_snapshot
                              if not c.consolidated and (not session_id or c.session_id == session_id))
        if self._context_chunk_limit > 0:
            recent_chunks = recent_chunks[-self._context_chunk_limit:]
        person_memories = tuple(person_memories_list)
        record_span(
            "memory.auto_retrieve",
            (time.perf_counter() - retrieve_started) * 1000,
            attributes={
                "people_count": len(resolved_people),
                "general_fact_count": len(general_facts),
                "recent_chunk_count": len(recent_chunks),
                "lock_mode": "lock_free",
            },
        )
        return MemoryView(
            people=person_memories,
            general_facts=general_facts,
            recent_chunks=recent_chunks,
        )

    async def read_person_identity(self, person_id: str) -> IdentityMemory | None:
        """Read one fast identity by the existing FaceIdentity person_id."""
        clean_person_id = str(person_id or "").strip()
        if not is_memory_person_key(clean_person_id):
            return None
        reader = getattr(self._store, "read_person_identity", None)
        if not callable(reader):
            return None
        return await reader(clean_person_id)

    async def upsert_person_identity(
        self,
        person_id: str,
        identity: IdentityMemory,
    ) -> bool:
        """Persist one inferred identity without creating a new person binding."""
        return await self._operations.run("mutation", lambda: self._upsert_person_identity(person_id, identity), self._storage_timeout)

    async def _upsert_person_identity(self, person_id: str, identity: IdentityMemory) -> bool:
        clean_person_id = str(person_id or "").strip()
        if not is_memory_person_key(clean_person_id):
            return False
        if not str(identity.name or "").strip() and not str(identity.description or "").strip():
            return False
        writer = getattr(self._store, "upsert_person_identity", None)
        if not callable(writer):
            return False
        async with self._lock:
            await writer(clean_person_id, identity)
        return True

    async def consolidate_all(self) -> ConsolidationResult:
        """Drain this run's pending chunks in bounded oldest-first batches."""
        return await self._drain_consolidation(keep_latest=False)

    async def _current_run_chunks(self) -> tuple[ChunkEntry, ...]:
        return await self._read_consolidation_sources(set(self._consolidation_pending))

    async def _read_consolidation_sources(self, ids: set[str]) -> tuple[ChunkEntry, ...]:
        if not ids:
            return ()
        reader = getattr(self._store, "read_chunks_by_ids", None)
        chunks = (await reader(sorted(ids)) if callable(reader)
                  else await self._store.read_chunks(limit=0))
        chunks = tuple(c for c in chunks if c.chunk_id in ids)
        if {c.chunk_id for c in chunks} != ids:
            raise RuntimeError("current-run consolidation sources are temporarily incomplete")
        return tuple(sorted(chunks, key=lambda c: (c.end_ms, c.chunk_id)))

    async def _consolidate_batch(self) -> ConsolidationResult:
        """Drain full batches, preserving the incomplete tail."""
        return await self._drain_consolidation(keep_latest=True)

    async def _drain_consolidation(self, *, keep_latest: bool) -> ConsolidationResult:
        added = 0
        skipped = 0
        async with self._consolidation_lock:
            while True:
                try:
                    result, progressed, attempted = await self._consolidate_pending(keep_latest=keep_latest)
                finally:
                    self._consolidating_ids.clear()
                added += result.added_facts
                skipped += result.skipped
                if not attempted or not progressed:
                    break
        return ConsolidationResult(person_id="all", added_facts=added, skipped=skipped)

    async def _select_consolidation_work(self, keep_latest: bool) -> ConsolidationWork | None:
        async with self._lock:
            keys = list(self._consolidation_pending)[:self._consolidate_every]
            if not keys or (keep_latest and len(keys) < self._consolidate_every):
                return None
            versions = {key: self._consolidation_pending[key] for key in keys}
            self._closed_summary_ids.update(versions)
            return ConsolidationWork((), versions)

    def _consolidation_timeout(self, work: ConsolidationWork) -> float:
        sources = {key for c in work.chunks for key in (c.source_chunk_ids or (c.chunk_id,))}
        elapsed = sum(self._summary_generation_ms.get(key, 0) for key in sources) / 1000
        # Old/test records have no generation timing. Never use event timestamps
        # as a substitute for the actual model generation duration.
        return min(300.0, max(30.0, elapsed * 3)) if elapsed > 0 else self._model_timeout

    async def _prepare_work(self, work: ConsolidationWork):
        if not work.chunks:
            chunks = await self._read_consolidation_sources(set(work.versions))
            self._complete_cached_summaries({c.chunk_id: c.revision for c in chunks if c.consolidated})
            work.chunks = tuple(c for c in chunks if not c.consolidated)
            work.versions = {c.chunk_id: c.revision for c in work.chunks}
            if not work.chunks:
                return None
        candidates = list(work.chunks)
        prepared = await self._prepare_consolidation_batch(candidates)
        if prepared is None:
            raise ValueError("consolidation prompt exceeds its budget")
        return prepared

    async def _consolidate_pending(self, *, keep_latest: bool) -> tuple[ConsolidationResult, bool, bool]:
        if self._consolidation_work is None:
            self._consolidation_work = await self._operations.run(
                "mutation", lambda: self._select_consolidation_work(keep_latest), self._storage_timeout)
        work = self._consolidation_work
        if work is None:
            return ConsolidationResult(person_id="all", added_facts=0, skipped=0), False, False
        self._consolidating_ids = dict(work.versions)
        if work.stage == "extract":
            prepared = await self._operations.run(
                "consolidation_prepare", lambda: self._prepare_work(work), self._storage_timeout)
            if prepared is None:
                self._consolidation_work = None
                return ConsolidationResult(person_id="all", added_facts=0, skipped=0), True, True
            selected, people, existing_by_person, existing_general = prepared
            self._consolidating_ids = dict(work.versions)
            patch = await self._operations.run("consolidation_model", lambda: self._consolidator.consolidate(
                chunks=selected, allowed_people=people,
                existing_by_person=existing_by_person, existing_general=existing_general,
            ), self._consolidation_timeout(work))
            if patch.warnings and not patch.ops:
                raise RuntimeError("consolidation extraction failed: " + "; ".join(patch.warnings))
            work.patch, work.stage, work.attempts = patch, "facts", 0
        await self._operations.run("mutation", lambda: self._commit_consolidation_work(work), self._storage_timeout)
        self._consolidation_work = None
        return ConsolidationResult(person_id="all", added_facts=work.added, skipped=0), True, True

    async def _commit_consolidation_work(self, work: ConsolidationWork) -> None:
        async with self._lock:
            current = {c.chunk_id: c for c in await self._read_consolidation_sources(set(work.versions))}
            if any(current[key].revision != version for key, version in work.versions.items()):
                raise StaleSummaryContextError("consolidation source revision changed")
            self._consolidation_revision += 1
            try:
                if work.stage == "facts":
                    # Reuse the exact patch after ambiguous/partial commits; text-
                    # derived fact IDs make reapplying identical additions idempotent.
                    work.added += await self._store.apply_fact_ops(
                        work.patch.ops, source=work.patch.source,
                        evidence_sources=[{"source_type": "chunk", "source_id": key} for key in work.versions])
                    work.stage, work.attempts = "mark", 0
                if work.stage == "mark":
                    remaining = [key for key in work.versions if not current[key].consolidated]
                    if remaining:
                        await self._store.mark_chunks_consolidated(None, chunk_ids=remaining)
                        confirmed = await self._read_consolidation_sources(set(work.versions))
                        if any(not c.consolidated for c in confirmed):
                            raise RuntimeError("consolidation completion markers are incomplete")
                    self._complete_cached_summaries(work.versions)
                    work.stage = "done"
            finally:
                self._consolidation_revision += 1

    def _abandon_consolidation_work(self, work: ConsolidationWork) -> None:
        # Retirement is not success: retain the durable summaries/facts, but stop
        # a failed batch pinning the automatic context or starving newer batches.
        for key, version in work.versions.items():
            self._consolidation_pending.pop(key, None)
            self._failed_summary_versions[key] = version
        self._failed_summary_versions = dict(list(self._failed_summary_versions.items())[-128:])
        self._chunk_snapshot = tuple(c for c in self._chunk_snapshot if c.chunk_id not in work.versions)
        self._consolidation_revision += 2
        self._consolidation_work = None
        emit_event("memory", "consolidation_abandoned", {
            "chunk_ids": list(work.versions), "stage": work.stage, "attempts": work.attempts,
            "facts_may_be_persisted": work.stage in {"facts", "mark", "done"},
        })

    async def _prepare_consolidation_batch(
        self,
        candidates: list[ChunkEntry],
    ) -> tuple[
        list[ChunkEntry],
        tuple[str, ...],
        dict[str, tuple[dict[str, Any], ...]],
        tuple[dict[str, Any], ...],
    ] | None:
        compact_chunks = [
            _compact_consolidation_chunk(
                chunk,
                max_chars=min(self._consolidate_chunk_max_chars,
                              max(100, self._consolidate_max_prompt_chars // max(1, len(candidates)) // 2)),
            )
            for chunk in candidates
        ]
        all_people = tuple(sorted({
            pid
            for chunk in compact_chunks
            for pid in chunk.people
            if pid
        }))
        raw_by_person = {
            pid: await self._store.read_person_fact_records(pid)
            for pid in all_people
        }
        raw_general = await self._store.read_general_fact_records()

        selected = compact_chunks
        people = all_people
        mutable_by_person = {pid: list(records) for pid, records in _bounded_person_fact_records(
            raw_by_person, people=people, per_person_limit=self._consolidate_person_fact_limit,
            total_limit=self._consolidate_total_person_fact_limit,
            max_fact_chars=self._consolidate_fact_max_chars).items()}
        mutable_general = list(_bounded_fact_records(raw_general,
            limit=self._consolidate_general_fact_limit, max_fact_chars=self._consolidate_fact_max_chars))
        while True:
            existing_by_person = {pid: tuple(records) for pid, records in mutable_by_person.items()}
            existing_general = tuple(mutable_general)
            length = _consolidation_prompt_length(selected, allowed_people=people,
                existing_by_person=existing_by_person, existing_general=existing_general)
            if length <= self._consolidate_max_prompt_chars:
                return selected, people, existing_by_person, existing_general
            # A submitted batch keeps its exact source IDs. Reduce request text,
            # never silently commit a smaller subset of an eight-summary batch.
            largest = max([mutable_general, *mutable_by_person.values()], key=len, default=[])
            if largest:
                largest.pop()
                continue
            index = max(range(len(selected)), key=lambda i: len(selected[i].summary))
            text = selected[index].summary
            new_limit = len(text) - max(256, length-self._consolidate_max_prompt_chars)
            if new_limit <= 0:
                return None
            selected[index] = replace(selected[index], summary=_clip_middle(text, new_limit), uncertainty=())

    # ── Brain v2 adapter convenience ──

    @retrieval_scope
    async def retrieve_for_brain(self, query: dict[str, Any]) -> dict[str, Any]:
        """Return the shared dict-shaped memory view for Runtime consumers."""
        session_id = str(query.get("session_id") or "")
        snapshot_revision = self._consolidation_revision
        if snapshot_revision % 2:
            raise RuntimeError("long-term memory snapshot is being committed")
        trigger = query.get("trigger") if isinstance(query.get("trigger"), dict) else {}
        query_now_ms = int(trigger.get("ts_ms") or query.get("now_ms") or 0)
        dialogue_started = time.perf_counter()
        dialogue = (
            await self.read_uncovered_dialogue(session_id, now_ms=query_now_ms)
            if session_id else []
        )
        record_span(
            "memory.auto_retrieve.dialogue",
            (time.perf_counter() - dialogue_started) * 1000,
            attributes={"dialogue_count": len(dialogue)},
        )
        try:
            view = await self.retrieve(query)
            with latency_span("memory.auto_retrieve.prompt_dict"):
                result = view.to_prompt_dict(
                    max_chars=self._context_max_chars,
                    current_time_ms=query_now_ms,
                )
        except Exception:
            if not dialogue:
                raise
            logger.exception("Memory retrieval failed; returning independent dialogue evidence")
            result = {"recent_chunks": [], "retrieval_status": "dialogue_only"}
        result["recent_dialogue"] = dialogue
        # Both automatic context paths use only summaries published this run.
        # Keep completed versions locally so Runtime can retire its own copies.
        all_chunks = self._chunk_snapshot
        chunks = [c for c in all_chunks if not session_id or c.session_id == session_id]
        if snapshot_revision != self._consolidation_revision or self._consolidation_revision % 2:
            raise RuntimeError("long-term memory changed during context retrieval")
        if result.get("retrieval_status") == "dialogue_only":
            raise RuntimeError("cannot retire summaries without a matching long-term memory view")
        rows = [_chunk_to_dict(c) for c in chunks]
        visible, omitted = pending_window(rows, inflight_ids=self._consolidating_ids)
        covered_events, covered_frames = source_coverage(rows)
        result["recent_chunks"] = visible
        result["summary_state"] = {
            "authoritative": True, "revision": snapshot_revision,
            "pending_count": sum(not c.consolidated for c in chunks),
            "inflight_ids": list(self._consolidating_ids), "omitted_count": len(omitted),
            "omitted_summary_ids": [r["chunk_id"] for r in omitted],
            "covered_event_ids": sorted(covered_events), "covered_frame_refs": sorted(covered_frames),
            "completed_versions": {c.chunk_id: c.revision for c in chunks if c.consolidated},
            "failed_versions": dict(self._failed_summary_versions),
            "absorbed_source_ids": sorted({source for c in chunks for source in c.source_chunk_ids if source != c.chunk_id}),
        }
        if self._consolidation_work is not None or len(self._consolidation_pending) >= self._consolidate_every:
            self._schedule_consolidation("__all__")
        mapping_started = time.perf_counter()
        record_span(
            "memory.auto_retrieve.mapping",
            (time.perf_counter() - mapping_started) * 1000,
        )
        return result

    async def search_for_brain(self, intent: dict[str, Any]) -> dict[str, Any]:
        """Return a dict-shaped memory_search result for Brain tool calls."""
        if intent.get("scope") == "chunk" and intent.get("retrieval") in {"dense", "recent"}:
            # The unified tool's chunk path reads no person facts or identities.
            return await self._store.search_chunks(
                query=str(intent.get("query") or ""),
                start_ms=int(intent["start_ms"]), end_ms=int(intent["end_ms"]),
                limit=int(intent["limit"]), min_score=float(intent["min_score"]),
            )
        if intent.get("scope") == "object":
            raise ValueError("object retrieval uses memory_search with object/person/place")
        if "query" not in intent:
            return await self._search_structured_for_brain(intent)
        record_span(
            "memory.lock_wait",
            0.0,
            attributes={"operation": "search", "lock_mode": "lock_free"},
        )
        search_started = time.perf_counter()
        try:
            result = await self._store.search(intent)
        except ValueError as exc:
            # Model-generated tool arguments are untrusted input. A bad
            # time range or sort mode should become a tool result that the
            # model can correct, not abort the active session.
            logger.warning("Memory search rejected invalid intent: %s", exc)
            result = {
                "query": str(intent.get("query") or ""),
                "people": list(intent.get("people") or []),
                "scope": str(intent.get("scope") or "auto"),
                "start_ms": int(intent.get("start_ms") or 0),
                "end_ms": int(intent.get("end_ms") or 0),
                "sort": str(intent.get("sort") or "relevance"),
                "facts": [],
                "chunks": [],
                "frames": [],
                "items": [],
                "error": str(exc),
                "error_type": "invalid_search_intent",
            }
        record_span(
            "memory.store_search",
            (time.perf_counter() - search_started) * 1000,
            attributes={
                "query": str(intent.get("query") or ""),
                "scope": str(intent.get("scope") or "auto"),
                "error_type": str(result.get("error_type") or ""),
                "lock_mode": "lock_free",
            },
        )
        return result

    async def _refresh_search_names(self) -> None:
        """Rebuild the name lookup from the FaceIdentity gallery at most once a minute."""
        async with self._name_refresh_lock:
            if self._name_refresh_at and time.monotonic() - self._name_refresh_at < 60:
                return
            self._name_refresh_at = time.monotonic()
            from config import face_identity_enabled

            if not face_identity_enabled():
                return
            try:
                from providers.vision.face_identity import FaceIdentityClient

                client = FaceIdentityClient()
                try:
                    identities = await client.list_identities()
                finally:
                    await client.close()
                self._name_index.replace(identities)
            except Exception:
                logger.warning("FaceIdentity name lookup refresh unavailable", exc_info=True)

    async def _search_structured_for_brain(self, intent: dict[str, Any]) -> dict[str, Any]:
        try:
            intent = normalize_search_request(intent)
            person = intent["person"]
            start_ms = end_ms = 0
            start_time = end_time = ""
            if intent["time"] is not None:
                start_ms, end_ms, start_time, end_time = parse_time_window(intent.get("time"))
            match: dict[str, Any] = {}
            subject_id = ""
            if person:
                await self._refresh_search_names()
                match = self._name_index.resolve(person)
                if match["status"] != "resolved":
                    return {"person": person, "identity": match,
                            "person_facts": [], "chunks": [], "has_more": False, "cursor": ""}
                subject_id = str(match["subject_id"])
            search = getattr(self._store, "search_structured", None)
            if not callable(search):
                raise ValueError("structured memory search is unavailable")
            result = await search(
                subject_id=subject_id, start_ms=start_ms, end_ms=end_ms,
                cursor=intent["cursor"], limit=intent["limit"],
            )
            resolved_facts = []
            owners: dict[str, str | None] = {}
            for fact in result.get("person_facts") or ():
                source_owner = str(fact.get("person_id") or "")
                if not subject_id and source_owner not in owners:
                    owners[source_owner] = await self._resolve_stored_subject(source_owner)
                owner = subject_id or owners.get(source_owner)
                if not owner:
                    continue
                fact["person_id"] = owner
                fact["subject_id"] = owner
                resolved_facts.append(fact)
            unique_facts: dict[tuple[str, str], dict[str, Any]] = {}
            for fact in resolved_facts:
                key = (fact["subject_id"], " ".join(str(fact.get("text") or "").split()))
                if key not in unique_facts:
                    unique_facts[key] = fact
                else:
                    kept = unique_facts[key]
                    kept.setdefault("duplicate_fact_ids", []).extend(
                        [fact["fact_id"], *fact.get("duplicate_fact_ids", [])]
                    )
                    sources = kept.setdefault("sources", [])
                    sources.extend(source for source in fact.get("sources", []) if source not in sources)
            result["person_facts"] = list(unique_facts.values())
            for chunk in result.get("chunks") or ():
                source_people = list(chunk.get("people") or ())
                subjects = await asyncio.gather(*(
                    self._resolve_stored_subject(key) for key in source_people
                ))
                chunk["people"] = list(dict.fromkeys(item for item in subjects if item))
            presence = await self._read_subject_observation(subject_id) if subject_id else {}
            return {"identity": match, "subject_id": subject_id,
                    "last_seen": presence,
                    "time": {"start": start_time, "end": end_time,
                             "start_ms": start_ms, "end_ms": end_ms} if end_ms else None,
                    **result}
        except ValueError as exc:
            return {"person_facts": [], "chunks": [], "has_more": False,
                    "cursor": "", "error_type": "invalid_search", "error": str(exc)}

    async def read_frames_for_chunks(
        self,
        chunk_ids: list[str] | tuple[str, ...],
    ) -> tuple[dict[str, Any], ...]:
        """Read frames belonging exactly to the requested source chunks."""
        reader = getattr(self._store, "read_frames", None)
        if not callable(reader):
            return ()
        ordered_ids = tuple(dict.fromkeys(
            str(chunk_id).strip() for chunk_id in chunk_ids if str(chunk_id).strip()
        ))
        frame_groups = await asyncio.gather(*(reader(chunk_id) for chunk_id in ordered_ids))
        frames: list[dict[str, Any]] = []
        for rows in frame_groups:
            frames.extend(row for row in rows if isinstance(row, dict))
        return tuple(frames)

    async def debug_memory_stats(self, *, object_only: bool = False) -> dict[str, Any]:
        """Return read-only storage statistics for the local debug UI."""
        if object_only:
            if self.object_store is None:
                return {"status": "disabled", "objects": 0}
            from main_agent.memory.storage.objects import ObjectQuery
            page = await self.object_store.search(ObjectQuery(limit=10000))
            collection = getattr(self.object_store, "collection_name", "")
            return {"store": "Milvus" if collection else "SQLite",
                    "collection": collection or "object_memories", "objects": len(page["records"]),
                    "truncated": page["truncated"],
                    "status": "partial" if page.get("incomplete") else "ok"}
        return await self._store.get_stats()

    async def debug_list_memories(
        self,
        *,
        kind: str = "",
        status: str = "",
        person_id: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return read-only memory rows for the local debug UI."""
        if kind == "object":
            if self.object_store is None:
                return []
            from main_agent.memory.storage.objects import ObjectQuery
            return (await self.object_store.search(ObjectQuery(limit=limit)))["records"]
        return await self._store.debug_list_rows(
            kind=kind,
            status=status,
            person_id=person_id,
            limit=limit,
        )

    async def wait_background_tasks(self, timeout_sec: float = 300.0) -> list[Any]:
        """Bound the explicit drain; caller cancellation does not cancel workers."""
        tasks = set(self._consolidation_tasks.values())
        if not tasks:
            return []
        done, pending = await asyncio.wait(tasks, timeout=max(.001, timeout_sec))
        if pending:
            raise TimeoutError("background memory consolidation is still running")
        return [asyncio.CancelledError() if task.cancelled() else
                task.exception() or task.result() for task in done]

    def start_fact_maintenance(self) -> None:
        """Start the optional periodic active-fact maintenance loop."""
        if not self._fact_maintenance_enabled or self._closed:
            return
        if self._fact_maintenance_task is not None and not self._fact_maintenance_task.done():
            return
        self._fact_maintenance_task = asyncio.create_task(
            self._fact_maintenance_loop(),
            name="memory-fact-maintenance",
        )

    async def maintain_facts_once(self) -> dict[str, Any]:
        """Compactly rewrite changed facts and physically remove replaced rows."""
        reader = getattr(self._store, "read_all_fact_records", None)
        writer = getattr(self._store, "apply_fact_maintenance", None)
        if not callable(reader) or not callable(writer):
            return {"status": "unsupported", "changed": 0}

        facts = tuple(await self._operations.run("maintenance_read", reader, self._storage_timeout))
        snapshot_hash = _fact_snapshot_hash(facts)
        if len(facts) < 2:
            self._last_maintained_fact_hash = snapshot_hash
            return {"status": "skipped", "reason": "too_few_facts", "changed": 0}
        if snapshot_hash == self._last_maintained_fact_hash:
            return {"status": "skipped", "reason": "unchanged", "changed": 0}

        patch = await self._operations.run("maintenance_model", lambda: self._consolidator.maintain_facts(
            facts=facts, max_fact_chars=self._fact_maintenance_max_chars,
        ), self._model_timeout)
        if patch.warnings:
            logger.warning("MemoryBackend fact maintenance skipped: %s", patch.warnings)
            return {"status": "invalid", "warnings": patch.warnings, "changed": 0}

        async def commit():
            async with self._lock:
                current = tuple(await reader())
                if _fact_snapshot_hash(current) != snapshot_hash:
                    return {"status": "stale", "changed": 0}
                self._consolidation_revision += 1
                try:
                    changed = int(await writer(
                        replacements=patch.replacements, delete_ids=patch.delete_ids,
                        source="fact_maintenance"))
                    refreshed = tuple(await reader())
                    self._last_maintained_fact_hash = _fact_snapshot_hash(refreshed)
                finally:
                    self._consolidation_revision += 1
                return {"status": "completed", "changed": changed}
        return await self._operations.run("mutation", commit, self._storage_timeout)

    async def _fact_maintenance_loop(self) -> None:
        while True:
            await asyncio.sleep(self._fact_maintenance_interval_sec)
            try:
                await self.maintain_facts_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("MemoryBackend periodic fact maintenance failed")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        maintenance_task = self._fact_maintenance_task
        self._fact_maintenance_task = None
        tasks = [task for task in self._consolidation_tasks.values() if not task.done()]
        if maintenance_task is not None and not maintenance_task.done():
            tasks.append(maintenance_task)
        for task in tasks:
            task.cancel()
            task.add_done_callback(consume_result)
        if tasks:
            await asyncio.wait(tasks, timeout=1.0)
        await self._operations.close(timeout=1.0)
        self._consolidation_tasks.clear()
        cleanup = AsyncOperations()
        closers = [self._store.close, lambda: asyncio.to_thread(self._presence_store.close)]
        if self.object_store is not None:
            closers.append(self.object_store.close)
        if self._empty_summary_evidence is not None:
            closers.append(lambda: asyncio.to_thread(self._empty_summary_evidence.close))
        results = await asyncio.gather(*(cleanup.run(f"close-{i}", closer, 1.0)
                                        for i, closer in enumerate(closers)), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                logger.warning("Memory resource cleanup did not complete: %r", result)

    # ── internals ──

    def _schedule_consolidation(self, key: str) -> None:
        if self._closed:
            return
        existing = self._consolidation_tasks.get(key)
        if existing is not None and not existing.done():
            return
        task = asyncio.create_task(self._run_consolidation(key))
        self._consolidation_tasks[key] = task

        def _forget(done: asyncio.Task) -> None:
            if self._consolidation_tasks.get(key) is done:
                self._consolidation_tasks.pop(key, None)

        task.add_done_callback(_forget)

    async def _run_consolidation(self, key: str) -> None:
        if key != "__all__":
            logger.warning("MemoryBackend ignored unsupported consolidation key=%s", key)
            return
        await self._safe_consolidate_batch()

    async def _safe_consolidate_batch(self) -> None:
        delay, selection_failures = 1.0, 0
        while not self._closed:
            try:
                await self._consolidate_batch()
                if self._consolidation_work is None and len(self._consolidation_pending) < self._consolidate_every:
                    return
            except asyncio.CancelledError:
                raise
            except OperationBusyError:
                # A timed-out transport is still stopping. Do not spawn more
                # calls or block the caller; new work can schedule another pass.
                return
            except Exception:
                logger.exception("Memory consolidation stage failed")
                work = self._consolidation_work
                if work is not None:
                    work.attempts += 1
                    if work.attempts >= 3:
                        self._abandon_consolidation_work(work)
                        delay = 1.0
                        continue
                else:
                    selection_failures += 1
                    if selection_failures >= 3:
                        return
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)


# ── Consolidator ──


def _segment_chunk_entry(segment: SegmentInput) -> ChunkEntry:
    refs = segment.refs if isinstance(segment.refs, dict) else {}
    frames = refs.get("frames") or []
    dialogue = tuple(
        dict(item)
        for item in (refs.get("dialogue") or [])
        if isinstance(item, dict) and str(item.get("text") or "").strip()
    )
    frame_ids = tuple(
        str(item.get("id") or "").strip()
        for item in frames
        if isinstance(item, dict) and str(item.get("id") or "").strip()
    ) if isinstance(frames, list) else ()
    return ChunkEntry(
        timestamp="",
        chunk_id=segment.chunk_id,
        session_id=segment.session_id,
        start_ms=int(segment.start_ms or 0),
        end_ms=int(segment.end_ms or segment.timestamp_ms or 0),
        people=tuple(segment.people),
        summary_source=segment.summary_source,
        summary=compose_chunk_summary(
            dialogue=dialogue,
            semantic_summary=segment.summary,
        ),
        semantic_summary=str(segment.summary or "").strip(),
        uncertainty=tuple(segment.uncertainty),
        dialogue=dialogue,
        consolidated=False,
        source_chunk_ids=(segment.chunk_id,),
        media_spans=tuple(segment_media_spans(segment)),
        frame_ids=frame_ids,
        merge_action="new",
        segment_history=tuple(segment_history(segment)),
    )


def _env_bool(name: str, default: bool) -> bool:
    raw = str(os.environ.get(name, "1" if default else "0") or "").strip().lower()
    return raw not in {"0", "false", "no", "off", "disabled"}


# ── Factory ──


def _create_default_store(root: Path) -> MilvusMemoryStore:
    return MilvusMemoryStore(root_path=root)


# ── Query resolution ──


def _resolve_people_from_query(query: dict[str, Any] | None, explicit: list[str] | None) -> list[str]:
    if explicit:
        return [pid for pid in explicit if pid]
    if not query:
        return []
    explicit_people = query.get("people") if isinstance(query, dict) else None
    if isinstance(explicit_people, list):
        return [str(pid).strip() for pid in explicit_people if str(pid or "").strip()]
    frames = query.get("visual_frames") if isinstance(query, dict) else None
    if not isinstance(frames, list):
        return []
    seen: set[str] = set()
    people: list[str] = []
    for frame in frames:
        faces = _extract_faces(frame)
        for face in faces:
            if not reliable_face(face):
                continue
            pid = str(face.get("person_id") or "").strip()
            if pid and pid not in seen:
                seen.add(pid)
                people.append(pid)
    return people


def _extract_faces(frame: Any) -> list[dict[str, Any]]:
    if isinstance(frame, dict):
        faces = frame.get("faces")
        return [f for f in faces if isinstance(f, dict)] if isinstance(faces, list) else []
    faces = getattr(frame, "faces", None)
    if not faces:
        return []
    result: list[dict[str, Any]] = []
    for face in faces:
        if hasattr(face, "model_dump"):
            dumped = face.model_dump(mode="python")
            if isinstance(dumped, dict):
                result.append(dumped)
        elif isinstance(face, dict):
            result.append(face)
    return result


