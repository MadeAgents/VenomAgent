# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from main_agent.contracts import BrainInput
from main_agent.runtime.content.memory.timeline import RuntimeEvent, RuntimeSegment, RuntimeSummary
from main_agent.memory.people.observations import collect_person_observations
from main_agent.memory.episodic.history import (
    CurrentSummaryRequiredError, IncompleteSummaryError, MissingSummaryEvidenceError, StaleSummaryContextError,
)
from utils.telemetry import record_span

from main_agent.memory.retrieval.context import MemoryContextProvider
from main_agent.memory.episodic.evidence import minimal_evidence
from main_agent.memory.contracts import MemoryBackendPort
from main_agent.memory.models import SegmentInput
from main_agent.memory.people.ingress import IdentityMemory
from .spool import MemorySpool
from main_agent.memory.episodic.summary import MemorySummarizer
from .timeout import consume_task_result, hard_timeout


logger = logging.getLogger(__name__)
_WRITE_FAILED = object()
_SEGMENT_MAX_ATTEMPTS = 3


def _person_annotation_segment(segment: RuntimeSegment) -> bool:
    return len(segment.events) == 1 and segment.events[0].kind == "person_observation"


class SegmentRetryExhaustedError(RuntimeError):
    """A segment has exhausted its bounded processing or persistence attempts."""


@dataclass
class _IdentityWrite:
    person_id: str
    identity: Any
    first_attempt: asyncio.Future[bool] | None = None
    generation: int = 0
    submission_id: str = ""


class MemoryService:
    """Consume Runtime content asynchronously and expose one shared view."""

    def __init__(
        self,
        backend: MemoryBackendPort,
        *,
        llm_client: Any | None = None,
        identity_service: Any | None = None,
        frame_store: Any | None = None,
        on_summary: Callable[[RuntimeSummary], Any] | None = None,
        queue_size: int = 8,
        store_timeout_sec: float = 15.0,
        search_timeout_sec: float = 15.0,
        write_retry_base_sec: float = 30.0,
        write_retry_max_sec: float = 300.0,
        close_drain_timeout_sec: float = 55.0,
        summary_max_age_sec: float = 0.0,
        spool_path: str | Path | None = None,
    ) -> None:
        self._backend = backend
        self._write_enabled = True
        self._note_writes = 0
        self._context = MemoryContextProvider(backend)
        from main_agent.memory.retrieval.search import MemorySearch
        self._tool_search = MemorySearch(backend)
        from main_agent.memory.retrieval.media import EvidenceMediaLoader
        self.media_loader = EvidenceMediaLoader(frame_store) if frame_store is not None else None
        from .visual_ingress import VisualIngressTracker
        self.visual_ingress = VisualIngressTracker()
        object_store = backend.object_store
        self.objects = None
        if object_store is not None:
            from main_agent.memory.objects.service import ObjectMemoryService
            self.objects = ObjectMemoryService(object_store, llm_client, frame_store)
        self._identity = IdentityMemory(identity_service)
        self._summarizer = MemorySummarizer(llm_client, frame_store=frame_store)
        self._summary_model_enabled = llm_client is not None
        self._on_summary = on_summary
        self._on_reconcile: Callable[..., Any] | None = None
        self._on_persisting: Callable[[str], Any] | None = None
        self._on_discard: Callable[[str], Any] | None = None
        self._persisting_segment_id = ""
        self._summary_context_tasks: dict[str, asyncio.Task] = {}
        self._segment_retries: dict[str, asyncio.Task] = {}
        self._event_sink: Callable[[dict[str, Any]], Any] | None = None
        self._store_timeout = max(0.05, store_timeout_sec)
        self._search_timeout = max(0.05, search_timeout_sec)
        self._write_retry_base = max(0.05, write_retry_base_sec)
        self._write_retry_max = max(self._write_retry_base, write_retry_max_sec)
        self._close_drain_timeout = max(1.0, close_drain_timeout_sec)
        self._summary_max_age_ms = max(0, int(summary_max_age_sec * 1000))
        self._write_failures = 0
        self._write_retry_at = 0.0
        self._write_task: asyncio.Task[Any] | None = None
        self._write_lock = asyncio.Lock()
        self._identity_write_task: asyncio.Task[Any] | None = None
        self._identity_failures = 0
        self._identity_retry_at = 0.0
        self._identity_writes: asyncio.Queue[_IdentityWrite] = asyncio.Queue()
        self._identity_generations: dict[str, int] = {}
        self._identity_worker: asyncio.Task[None] | None = None
        self._identity_current: _IdentityWrite | None = None
        self._revoked_identity_submissions: set[str] = set()
        self._known_identity_submissions: set[str] = set()
        self._search_task: asyncio.Task[Any] | None = None
        # Runtime ingress must never silently discard sealed evidence. The
        # configured size is an observability threshold; the durable spool
        # retains queued and persisting segments until commit or explicit discard.
        self._queue_warning_size = max(1, queue_size)
        self._segments: asyncio.Queue[RuntimeSegment] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._spool = MemorySpool(spool_path)
        object_spool_path = Path(str(spool_path) + ".object-records") if spool_path is not None else None
        self._object_spool = MemorySpool(object_spool_path)
        self._object_segments_spooled: set[str] = set()
        self._object_contexts: dict[str, asyncio.Future] = {}
        self._recovery_loaded = False
        self._closed = False
        from .notes import NoteWriter
        self._notes = NoteWriter(backend, self.objects, self.take_note, frame_store,
                                 timeout_sec=min(10.0, self._store_timeout))

    async def save_note(self, arguments, context):
        if self._closed:
            return {"status": "failed", "persisted": False, "reason": "memory_service_closed"}
        if not self._write_enabled:
            self._reject_write("save_note")
            return {"status": "rejected", "persisted": False, "reason": "memory_read_only"}
        self._note_writes += 1
        try:
            return await self._notes.write(arguments, context)
        finally:
            self._note_writes -= 1

    def set_write_enabled(self, enabled: bool) -> None:
        """Session-local write gate; callers drain accepted work before changing it."""
        if not enabled and (self._note_writes or self._segment_retries or self._identity_current is not None
                            or not self._segments.empty() or not self._identity_writes.empty()
                            or self._write_pending() or self._identity_write_pending()):
            raise RuntimeError("memory writes are still pending; drain before changing policy")
        self._write_enabled = bool(enabled)

    def _reject_write(self, operation: str, **details: Any) -> None:
        self._emit({"kind": "memory_write_rejected", "operation": operation,
                    "reason": "memory_read_only", **details})

    def set_summary_sink(self, sink: Callable[[RuntimeSummary], Any] | None) -> None:
        self._on_summary = sink

    def set_reconcile_sink(self, sink: Callable[..., Any] | None) -> None:
        self._on_reconcile = sink

    def set_persisting_sink(self, sink: Callable[[str], Any]) -> None:
        self._on_persisting = sink

    def set_discard_sink(self, sink: Callable[[str], Any]) -> None:
        self._on_discard = sink

    def set_event_sink(self, sink: Callable[[dict[str, Any]], Any] | None) -> None:
        self._event_sink = sink
        self._identity.set_event_sink(sink)
        if self.objects is not None:
            self.objects.set_event_sink(sink)

    def set_identity_service(self, service: Any | None) -> None:
        self._identity.set_service(service)

    def start(self) -> asyncio.Task[None]:
        self._load_recovered_work()
        ready = getattr(self.objects.store, "ready", None) if self.objects and self._write_enabled else None
        if ready and not getattr(self, "_object_ready_task", None):
            self._object_ready_task = asyncio.create_task(ready(), name="object-store-ready")
            def ready_finished(task):
                if not task.cancelled() and task.exception():
                    error = task.exception()
                    logger.error("Object memory backend unavailable: %s", error, exc_info=error)
                    self._emit({"kind": "object_memory", "stage": "backend_unavailable",
                                "error_type": type(error).__name__, "error": str(error)})
            self._object_ready_task.add_done_callback(ready_finished)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self.run(), name="memory-service")
        self._ensure_identity_worker()
        return self._worker

    async def run(self) -> None:
        while not self._closed:
            segment = await self._segments.get()
            defer_error: Exception | None = None
            attempts = 0
            try:
                while not self._closed:
                    try:
                        if defer_error is not None:
                            self._defer_segment(segment, defer_error)
                            break
                        attempts += 1
                        if self._segment_summary_expired(segment):
                            self._warn_expired_segment(segment, stage="summary_queue")
                        await self._consume_segment(segment)
                        break
                    except asyncio.CancelledError:
                        raise
                    except StaleSummaryContextError as exc:
                        if attempts >= _SEGMENT_MAX_ATTEMPTS:
                            defer_error = SegmentRetryExhaustedError(str(exc))
                        continue
                    except (IncompleteSummaryError, MissingSummaryEvidenceError, SegmentRetryExhaustedError) as exc:
                        logger.error("Memory summary failed; deferring retained segment %s: %s", segment.id, exc)
                        defer_error = exc
                    except Exception as exc:
                        if defer_error is None and attempts >= _SEGMENT_MAX_ATTEMPTS:
                            defer_error = SegmentRetryExhaustedError(str(exc))
                            continue
                        logger.warning("Memory segment processing failed; retrying: %s", exc)
                        self._emit({
                            "kind": "segment_retrying",
                            "segment_id": segment.id,
                            "stage": "segment_processing",
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        })
                        await asyncio.sleep(self._write_retry_base)
            finally:
                self._segments.task_done()

    def _defer_segment(self, segment: RuntimeSegment, error: Exception) -> None:
        # Keep the durable source even after the bounded immediate attempts.
        # Release its scheduling slot, then retry without blocking newer work.
        context_task = self._summary_context_tasks.pop(segment.id, None)
        if context_task is not None and not context_task.done():
            context_task.cancel()
        if self._on_persisting is not None:
            self._on_persisting(segment.id)
        if segment.id not in self._segment_retries:
            async def retry() -> None:
                try:
                    await asyncio.sleep(self._write_retry_max)
                    if not self._closed:
                        self._segments.put_nowait(segment)
                finally:
                    self._segment_retries.pop(segment.id, None)
            self._segment_retries[segment.id] = asyncio.create_task(retry(), name="memory-segment-retry")
        # The object observer keeps waiting for this segment's context: a
        # deferred summary will prepare it on retry, rather than discarding it.
        self._emit({
            "kind": "segment_deferred",
            "reason": (
                "missing_summary_evidence" if isinstance(error, MissingSummaryEvidenceError)
                else "retry_exhausted" if isinstance(error, SegmentRetryExhaustedError)
                else "incomplete_summary"
            ),
            "stage": "segment_summary",
            "segment_id": segment.id,
            "session_id": segment.session_id,
            "start_ms": segment.start_ms,
            "end_ms": segment.end_ms,
            "event_count": len(segment.events),
            "error_type": type(error).__name__,
            "error": str(error)[:300],
            "evidence_retained": True,
        })

    def observe_input(self, observation: BrainInput, frames: tuple[BrainInput, ...]) -> None:
        if not self._write_enabled:
            return
        try:
            self._identity.observe(observation, frames)
        except Exception as exc:
            logger.warning(
                "Memory identity submission skipped: %s: %s",
                type(exc).__name__,
                str(exc)[:300],
            )

    def observe_visual_annotation(self, observation: BrainInput, frames: tuple = ()) -> None:
        """Journal late confirmed sightings without resampling or summarizing."""
        if self._closed or not self._write_enabled or observation.image is None:
            return
        from main_agent.contracts import VisualFrameInput
        frame = VisualFrameInput.model_validate(observation.image.value)
        event = RuntimeEvent(kind="frame", timestamp_ms=observation.timestamp_ms,
            session_id=observation.session_id, ref=observation.image.id,
            data={"frame": frame, "metadata": observation.metadata})
        observations = collect_person_observations((event,), session_id=observation.session_id)
        if not observations:
            return
        # No image bytes enter this supplementary receipt. Replays are safe:
        # the presence store only advances the original capture timestamp.
        receipt = hashlib.sha256(json.dumps(observations, sort_keys=True,
            ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()[:24]
        self.submit_segment(RuntimeSegment(id=f"person_observation_{receipt}",
            session_id=observation.session_id, start_ms=frame.source_ts, end_ms=frame.source_ts,
            events=(replace(event, kind="person_observation", data={"observations": observations}),)))

    def submit_segment(self, segment: RuntimeSegment) -> bool:
        """Offer memory work without ever blocking Runtime or Perception."""

        if self._closed:
            return False
        if not self._write_enabled:
            self._reject_write("submit_segment", segment_id=segment.id)
            if self._on_discard is not None:
                self._on_discard(segment.id)
            return True  # Explicit discard, rather than a retryable storage failure.
        # Discard the previous summary backlog before journaling new work.
        # start() must not mistake a freshly submitted row for recovered work.
        self._load_recovered_work()
        spooled = self._spool.put_segment(segment)
        if self._spool.snapshot()["enabled"] and not spooled:
            self._emit({
                "kind": "segment_spool_failed",
                "segment_id": segment.id,
            })
        self._register_object_segment(segment)
        self._segments.put_nowait(segment)
        if self._segments.qsize() > self._queue_warning_size:
            self._emit({
                "kind": "segment_queue_backlog",
                "segment_id": segment.id,
                "queue_depth": self._segments.qsize(),
                "warning_size": self._queue_warning_size,
            })
        return True

    async def view(self, query: dict[str, Any]) -> Any:
        return await self._context.view(query)

    @property
    def timeout_sec(self) -> float:
        """Explicit tool-search budget, also used by the tool registry."""
        return self._tool_search.timeout_sec

    async def search(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Public entity/time retrieval boundary for both brain tools."""
        if self._closed:
            raise RuntimeError("memory service is closed")
        return await self._tool_search.search(arguments)

    async def search_for_brain(self, intent: dict[str, Any]) -> Any:
        if self._search_task is not None and not self._search_task.done():
            raise RuntimeError("memory search unavailable while a previous call is stopping")
        task = asyncio.create_task(self._backend.search_for_brain(intent), name="memory-search")
        self._search_task = task
        try:
            done, _ = await asyncio.wait({task}, timeout=self._search_timeout)
            if task not in done:
                task.cancel()
                task.add_done_callback(self._release_search)
                raise asyncio.TimeoutError(
                    f"memory search timed out after {self._search_timeout:g}s"
                )
            return task.result()
        except asyncio.CancelledError:
            task.cancel()
            task.add_done_callback(self._release_search)
            raise
        finally:
            if task.done() and self._search_task is task:
                self._search_task = None

    async def take_note(self, text: str) -> int:
        """Synchronously persist one user-requested long-term fact."""
        if not self._write_enabled:
            self._reject_write("take_note")
            raise PermissionError("memory_read_only")
        note = str(text or "").strip()
        if not note:
            raise ValueError("take_note text must not be empty")
        self._note_writes += 1
        try:
            added = int(await hard_timeout(self._backend.take_note(note), self._store_timeout))
        finally:
            self._note_writes -= 1
        if added > 0:
            self._emit({"kind": "facts_committed", "added_count": added})
        return added

    async def read_person_identity(self, person_id: str) -> Any:
        try:
            return await hard_timeout(
                self._backend.read_person_identity(person_id),
                self._store_timeout,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Person identity read failed without affecting Brain: %s: %s",
                type(exc).__name__,
                str(exc)[:300],
            )
            return None

    async def upsert_person_identity(
        self,
        person_id: str,
        identity: Any,
        *,
        submission_id: str = "",
    ) -> bool:
        if self._closed:
            return False
        if not self._write_enabled:
            self._reject_write("upsert_person_identity", person_id=person_id)
            return False
        clean_person_id = str(person_id or "").strip()
        if not clean_person_id:
            return False
        self._load_recovered_work()
        clean_submission_id = str(submission_id or "").strip()
        if clean_submission_id in self._revoked_identity_submissions:
            return False
        if clean_submission_id:
            self._known_identity_submissions.add(clean_submission_id)
        self._spool.put_identity(
            clean_person_id,
            identity,
            submission_id=clean_submission_id,
        )
        generation = self._identity_generations.get(clean_person_id, 0) + 1
        self._identity_generations[clean_person_id] = generation
        first_attempt = asyncio.get_running_loop().create_future()
        self._identity_writes.put_nowait(_IdentityWrite(
            person_id=clean_person_id,
            identity=identity,
            first_attempt=first_attempt,
            generation=generation,
            submission_id=clean_submission_id,
        ))
        self._ensure_identity_worker()
        # During cooldown the durable request remains queued, but callers keep
        # the old non-blocking contract and learn that it was not stored yet.
        if time.monotonic() < self._identity_retry_at:
            if not first_attempt.done():
                first_attempt.set_result(False)
            return False
        return bool(await first_attempt)

    def revoke_identity_submission(
        self,
        *,
        session_id: str,
        speech_event_id: str,
    ) -> None:
        if not self._write_enabled:
            self._reject_write("revoke_identity_submission")
            return
        prefix = f"{str(session_id or 'default')}:{str(speech_event_id or '')}:"
        if not speech_event_id:
            return
        matching = {
            submission_id
            for submission_id in self._known_identity_submissions
            if submission_id.startswith(prefix)
        }
        self._revoked_identity_submissions.update(item for item in matching if item)
        self._spool.revoke_identity_submission(
            session_id=session_id,
            speech_event_id=speech_event_id,
        )
        self._emit({
            "kind": "person_identity_submission_revoked",
            "session_id": str(session_id or "default"),
            "speech_event_id": str(speech_event_id or ""),
            "request_count": len(matching),
        })

    def health_snapshot(self) -> dict[str, Any]:
        retry_after = max(0.0, self._write_retry_at - time.monotonic())
        return {
            "write_enabled": self._write_enabled,
            "write_available": self._write_enabled and not self._closed and retry_after <= 0 and not self._write_pending(),
            "segment_write_available": self._write_enabled and not self._closed,
            "write_failures": self._write_failures,
            "write_retry_after_sec": round(retry_after, 3),
            "write_inflight": self._write_pending(),
            "segment_queue_depth": self._segments.qsize(),
            "segment_persisting_count": int(bool(self._persisting_segment_id)),
            "identity_write_available": (
                self._write_enabled and not self._closed and time.monotonic() >= self._identity_retry_at
                and not self._identity_write_pending()
            ),
            "identity_write_failures": self._identity_failures,
            "identity_retry_after_sec": round(
                max(0.0, self._identity_retry_at - time.monotonic()), 3
            ),
            "identity_queue_depth": self._identity_writes.qsize(),
            "spool": self._spool.snapshot(),
            "object_spool": self._object_spool.snapshot(),
        }

    async def close(self) -> None:
        if self._closed:
            return
        retries = tuple(self._segment_retries.values())
        for task in retries:
            task.cancel()
        if retries:
            await asyncio.gather(*retries, return_exceptions=True)
        self._segment_retries.clear()
        if self.objects is not None:
            await self.objects.close()
        for context in self._object_contexts.values():
            if not context.done():
                context.cancel()
        self._object_contexts.clear()
        if self._worker is not None:
            try:
                await asyncio.wait_for(
                    self._segments.join(),
                    timeout=self._close_drain_timeout,
                )
            except asyncio.TimeoutError:
                pass
        if self._identity_worker is not None:
            try:
                await asyncio.wait_for(self._identity_writes.join(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
        self._closed = True
        if self._worker is not None:
            self._worker.cancel()
            try:
                await hard_timeout(self._worker, 1.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        self._worker = None
        context_tasks = tuple(self._summary_context_tasks.values())
        for task in context_tasks:
            task.cancel()
        if context_tasks:
            for task in context_tasks:
                task.add_done_callback(consume_task_result)
            await asyncio.wait(context_tasks, timeout=1.0)
        self._summary_context_tasks.clear()
        if self._identity_worker is not None:
            self._identity_worker.cancel()
            with suppress(asyncio.CancelledError, asyncio.TimeoutError):
                await hard_timeout(self._identity_worker, 1.0)
        self._identity_worker = None
        if self._write_task is not None and not self._write_task.done():
            self._write_task.cancel()
            self._write_task.add_done_callback(consume_task_result)
        if self._search_task is not None and not self._search_task.done():
            self._search_task.cancel()
            self._search_task.add_done_callback(consume_task_result)
        if self._identity_write_task is not None and not self._identity_write_task.done():
            self._identity_write_task.cancel()
            self._identity_write_task.add_done_callback(consume_task_result)

    async def drain(self) -> None:
        """Wait for queued durable work without stopping memory workers."""

        if self._closed:
            return
        if self._worker is None or self._worker.done():
            self.start()
        await self._segments.join()
        await self._identity_writes.join()
        if self.objects is not None:
            await self.objects.drain()

    async def _consume_segment(self, segment: RuntimeSegment) -> None:
        if _person_annotation_segment(segment):
            written = await self._write(lambda: self._backend.record_person_observations(
                segment.events[0].data["observations"], session_id=segment.session_id),
                operation="person_observation", default=_WRITE_FAILED)
            if written is _WRITE_FAILED:
                raise RuntimeError("person observation write failed")
            self._spool.complete_segment(segment.id)
            return
        preliminary = minimal_evidence(segment)
        dialogue = [dict(item) for item in preliminary.dialogue]
        if dialogue:
            journaled = await self._write(
                lambda: self._backend.ingest_dialogue(
                    session_id=segment.session_id,
                    chunk_id=segment.id,
                    dialogue=dialogue,
                ),
                operation="dialogue_ingest",
                default=_WRITE_FAILED,
            )
            if journaled is _WRITE_FAILED:
                raise RuntimeError("dialogue journal failed")
        self._start_summary_context(segment)
        try:
            prior_memory, people_context = await asyncio.shield(
                self._summary_context_tasks[segment.id],
            )
        except Exception:
            # Keep successful snapshots frozen, but do not poison the serial
            # worker forever by awaiting the same failed Task on every retry.
            self._summary_context_tasks.pop(segment.id, None)
            raise
        object_context = self._object_contexts.get(segment.id)
        if object_context is not None and not object_context.done():
            object_context.set_result(deepcopy((prior_memory, people_context)))
        summary = await self._summarizer.summarize(
            segment, prior_memory=prior_memory, people_context=people_context,
        )
        self._require_model_summary(summary)
        # Keep this update in flight through publication. The next batch takes
        # its predecessor snapshot only after this batch has been committed.
        try:
            try:
                await self._persist_summary(segment, summary)
            except CurrentSummaryRequiredError as exc:
                # Rejected merges cannot become a new event with cumulative old facts.
                # Regenerate the one summary from current evidence; there is no second field.
                summary = await self._summarizer.summarize(
                    segment, prior_memory="",
                    people_context={**people_context, "__summary_new_reason__": str(exc)},
                )
                self._require_model_summary(summary)
                await self._persist_summary(segment, summary)
        except StaleSummaryContextError:
            self._summary_context_tasks.pop(segment.id, None)
            self._emit({"kind": "segment_retrying", "segment_id": segment.id,
                        "stage": "summary_regeneration", "reason": "summary_base_changed"})
            raise

    def _require_model_summary(self, summary: RuntimeSummary) -> None:
        if (self._summary_model_enabled and summary.source != "memory"
                and not summary.refs.get("summary_empty")):
            # Apply the remote failure-retention rule to regenerated summaries too.
            detail = summary.refs.get("summary_error") or "empty or invalid model response"
            raise IncompleteSummaryError(f"formal interaction summary unavailable: {detail}")

    async def _persist_summary(
        self,
        segment: RuntimeSegment,
        summary: RuntimeSummary,
    ) -> None:
        self._persisting_segment_id = segment.id
        try:
            if self._segment_summary_expired(segment):
                self._warn_expired_segment(segment, stage="summary_persistence")
            payload = {
                "chunk_id": summary.segment_id,
                "timestamp_ms": summary.end_ms,
                "session_id": summary.session_id,
                "start_ms": summary.start_ms,
                "end_ms": summary.end_ms,
                "summary_source": "brain" if summary.source == "memory" else "brain_fallback",
                "people": list(summary.refs.get("people") or ()),
                "summary": summary.text,
                "uncertainty": list(summary.uncertainty),
                "refs": summary.refs,
            }
            persist_started = time.perf_counter()
            persisted = False
            try:
                result = await self._persist_segment(payload, segment_id=segment.id)
                persisted = True
            finally:
                record_span(
                    "summary.memory_persist",
                    (time.perf_counter() - persist_started) * 1000,
                    blocking=False,
                    status="completed" if persisted else "error",
                    attributes={"summary_id": segment.id},
                )
            publish_attempt = 0
            while not self._closed:
                publish_attempt += 1
                try:
                    await hard_timeout(self._publish_persisted_summary(summary, result), self._store_timeout)
                    self._spool.complete_segment(segment.id)
                    self._summary_context_tasks.pop(segment.id, None)
                    break
                except MissingSummaryEvidenceError:
                    raise
                except Exception as exc:
                    if publish_attempt >= _SEGMENT_MAX_ATTEMPTS:
                        raise SegmentRetryExhaustedError(f"summary_publish: {exc}") from exc
                    self._emit({
                        "kind": "segment_retrying", "stage": "summary_publish",
                        "segment_id": segment.id, "error": str(exc)[:300],
                    })
                    await asyncio.sleep(self._write_retry_base)
        finally:
            self._persisting_segment_id = ""

    def _segment_summary_expired(self, segment: RuntimeSegment) -> bool:
        if self._summary_max_age_ms <= 0:
            return False
        end_ms = int(segment.end_ms or 0)
        if end_ms <= 0:
            return False
        return int(time.time() * 1000) - end_ms >= self._summary_max_age_ms

    def _warn_expired_segment(
        self,
        segment: RuntimeSegment,
        *,
        stage: str,
    ) -> None:
        age_ms = max(0, int(time.time() * 1000) - int(segment.end_ms or 0))
        self._emit({
            "kind": "segment_overdue",
            "stage": stage,
            "reason": "summary_max_age_exceeded",
            "segment_id": segment.id,
            "segment_end_ms": int(segment.end_ms or 0),
            "age_ms": age_ms,
            "summary_max_age_ms": self._summary_max_age_ms,
            "evidence_retained": True,
        })

    def _register_object_segment(self, segment: RuntimeSegment, *, recovered: bool = False,
                                 independent_context: bool = False) -> None:
        if not self._write_enabled:
            self._reject_write("object_segment", segment_id=segment.id)
            return
        if _person_annotation_segment(segment):
            return
        if self.objects is None or not callable(getattr(self.objects, "register_segment", None)):
            return
        from main_agent.runtime.content.memory.projection import USER_EVENT_KINDS, project_timeline
        if not any(event.kind in USER_EVENT_KINDS or (
            event.kind == "frame" and event.data.get("frame") is not None
        ) for event in project_timeline(segment.events, audience="summary")):
            return
        # Keep the same complete evidence as summary, including original dialogue.
        if recovered:
            self._object_segments_spooled.add(segment.id)

        def ensure_durable() -> bool | None:
            if segment.id in self._object_segments_spooled:
                return True
            durable = self._object_spool.share_segment(self._spool, segment)
            if durable:
                self._object_segments_spooled.add(segment.id)
            else:
                self._emit({
                    "kind": "object_segment_spool_failed",
                    "segment_id": segment.id,
                    "durable": False,
                    "spool_enabled": self._object_spool.snapshot()["enabled"],
                })
                if not self._object_spool.snapshot()["enabled"]:
                    return None  # Explicitly configured memory-only mode.
            return durable

        def complete() -> None:
            self._object_spool.complete_segment(segment.id)
            self._object_segments_spooled.discard(segment.id)
            self._object_contexts.pop(segment.id, None)

        # Retain evidence before event memory can acknowledge its own journal.
        # Object completion acknowledges only after selected records are stored.
        # Neither consumer waits for the other's model or SQLite transaction.
        ensure_durable()
        try:
            if segment.id not in self._object_contexts:
                if independent_context:
                    evidence = minimal_evidence(segment)
                    context = asyncio.create_task(self._prior_memory_context(segment,
                        people=evidence.people, identity_observations=evidence.identity_observations))
                else:
                    # Prepare at the head of the summary queue, after the
                    # preceding summary commits, then share the frozen snapshot.
                    context = asyncio.get_running_loop().create_future()
                context.add_done_callback(consume_task_result)
                self._object_contexts[segment.id] = context
            self.objects.register_segment(segment, on_complete=complete, before_register=ensure_durable,
                                          context_task=self._object_contexts[segment.id])
        except Exception:
            logger.exception("Object segment registration failed: %s", segment.id)

    def _load_recovered_work(self) -> None:
        if self._recovery_loaded or not self._write_enabled:
            return
        discarded = self._spool.discard_pending_segments()
        self._recovery_loaded = True
        if discarded:
            self._emit({"kind": "summary_backlog_discarded", "count": discarded,
                        "reason": "previous_process"})
        object_segments = self._object_spool.recovered_segments()
        for segment in object_segments:
            self._register_object_segment(segment, recovered=True,
                                          independent_context=True)
        for person_id, identity, submission_id in self._spool.recovered_identities():
            generation = self._identity_generations.get(person_id, 0) + 1
            self._identity_generations[person_id] = generation
            if submission_id:
                self._known_identity_submissions.add(submission_id)
            self._identity_writes.put_nowait(_IdentityWrite(
                person_id,
                identity,
                generation=generation,
                submission_id=submission_id,
            ))

    def _ensure_identity_worker(self) -> None:
        self._load_recovered_work()
        if self._identity_worker is None or self._identity_worker.done():
            self._identity_worker = asyncio.create_task(
                self._run_identity_writes(),
                name="memory-identity-writes",
            )

    async def _run_identity_writes(self) -> None:
        while not self._closed:
            request = await self._identity_writes.get()
            self._identity_current = request
            try:
                if self._identity_request_revoked(request):
                    if request.first_attempt is not None and not request.first_attempt.done():
                        request.first_attempt.set_result(False)
                    continue
                if request.generation != self._identity_generations.get(
                    request.person_id
                ):
                    if (
                        request.first_attempt is not None
                        and not request.first_attempt.done()
                    ):
                        request.first_attempt.set_result(False)
                    continue
                delay = max(0.0, self._identity_retry_at - time.monotonic())
                if delay:
                    await asyncio.sleep(delay)
                if request.generation != self._identity_generations.get(
                    request.person_id
                ) or self._identity_request_revoked(request):
                    continue
                stored = await self._write_identity_once(request)
                if request.first_attempt is not None and not request.first_attempt.done():
                    request.first_attempt.set_result(stored)
                if stored:
                    self._spool.complete_identity(request.person_id, request.identity)
                    projected = await self._identity.project_persisted_identity(
                        request.person_id,
                        request.identity,
                        submission_id=request.submission_id,
                    )
                    self._emit({
                        "kind": "person_identity_persisted",
                        "person_id": request.person_id,
                        "submission_id": request.submission_id,
                        "face_display_name_projected": projected,
                    })
                elif not self._closed and not self._identity_request_revoked(request):
                    self._identity_writes.put_nowait(_IdentityWrite(
                        request.person_id,
                        request.identity,
                        generation=request.generation,
                        submission_id=request.submission_id,
                    ))
            except asyncio.CancelledError:
                if request.first_attempt is not None and not request.first_attempt.done():
                    request.first_attempt.set_result(False)
                raise
            finally:
                if self._identity_current is request:
                    self._identity_current = None
                self._identity_writes.task_done()

    async def _write_identity_once(self, request: _IdentityWrite) -> bool:
        if self._identity_request_revoked(request):
            return False
        task = asyncio.create_task(
            self._backend.upsert_person_identity(request.person_id, request.identity),
            name="memory-write:person_identity_upsert",
        )
        self._identity_write_task = task
        try:
            done, _ = await asyncio.wait({task}, timeout=self._store_timeout)
            if task not in done:
                task.cancel()
                task.add_done_callback(self._release_identity_write)
                raise asyncio.TimeoutError(
                    f"timed out after {self._store_timeout:g}s"
                )
            stored = bool(task.result())
            if self._identity_request_revoked(request):
                return False
            if not stored:
                raise RuntimeError("identity store rejected update")
        except asyncio.CancelledError:
            task.cancel()
            task.add_done_callback(self._release_identity_write)
            raise
        except Exception as exc:
            self._trip_identity_breaker(exc, request.person_id)
            return False
        finally:
            if task.done() and self._identity_write_task is task:
                self._identity_write_task = None
        was_degraded = self._identity_failures > 0
        self._identity_failures = 0
        self._identity_retry_at = 0.0
        if was_degraded:
            self._emit({
                "kind": "identity_write_restored",
                "person_id": request.person_id,
            })
        return True

    def _identity_request_revoked(self, request: _IdentityWrite) -> bool:
        return bool(
            request.submission_id
            and request.submission_id in self._revoked_identity_submissions
        )

    def _trip_identity_breaker(self, exc: BaseException, person_id: str) -> None:
        self._identity_failures += 1
        cooldown = min(
            self._write_retry_max,
            self._write_retry_base * (2 ** min(self._identity_failures - 1, 8)),
        )
        self._identity_retry_at = time.monotonic() + cooldown
        self._emit({
            "kind": "identity_write_retrying",
            "person_id": person_id,
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
            "retry_after_sec": cooldown,
        })

    def _identity_write_pending(self) -> bool:
        return (
            self._identity_write_task is not None
            and not self._identity_write_task.done()
        )

    def _release_identity_write(self, task: asyncio.Task[Any]) -> None:
        consume_task_result(task)
        if self._identity_write_task is task:
            self._identity_write_task = None

    def _start_summary_context(self, segment: RuntimeSegment) -> None:
        """Take a current predecessor snapshot when processing starts."""
        if segment.id in self._summary_context_tasks:
            return
        evidence = minimal_evidence(segment)
        self._summary_context_tasks[segment.id] = asyncio.create_task(
            self._prior_memory_context(
                segment, people=evidence.people,
                identity_observations=evidence.identity_observations,
            ),
            name=f"summary-context:{segment.id}",
        )

    async def _prior_memory_context(
        self,
        segment: RuntimeSegment,
        *,
        people: tuple[str, ...] = (),
        identity_observations: tuple[dict[str, Any], ...] = (),
    ) -> tuple[str, dict[str, Any]]:
        try:
            raw = await hard_timeout(self._backend.retrieve_for_brain({
                "session_id": segment.session_id,
                "now_ms": segment.end_ms,
                "people": list(people),
                "identity_observations": [dict(item) for item in identity_observations],
                "trigger": {"kind": "segment_summary", "ts_ms": segment.end_ms},
            }), min(5.0, self._search_timeout))
        except Exception:
            raw = {}
        people_context = raw.get("people_context") if isinstance(raw, dict) else None
        people_context = dict(people_context) if isinstance(people_context, dict) else {}
        if isinstance(raw, dict) and "face_identity_map" in raw:
            people_context["__face_identity_map__"] = dict(raw.get("face_identity_map") or {})
        for face_id, subject_id in (raw.get("identity_map") or {}).items():
            if subject_id in people_context:
                people_context[face_id] = {
                    **people_context[subject_id], "subject_id": subject_id,
                }
        previous = await hard_timeout(self._backend.read_summary_predecessor({
            "chunk_id": segment.id, "session_id": segment.session_id,
            "start_ms": segment.start_ms, "end_ms": segment.end_ms,
        }), min(5.0, self._search_timeout))
        people_context["__summary_base__"] = {
            "chunk_id": str((previous or {}).get("chunk_id") or ""),
            "revision": int((previous or {}).get("revision") or 0),
        }
        if previous is None:
            return "", people_context
        text = str(previous.get("semantic_summary") or previous.get("summary") or "").strip()
        return text, people_context

    async def _persist_segment(self, payload: dict[str, Any], *, segment_id: str) -> Any:
        attempt = 0
        while not self._closed:
            attempt += 1
            result = await self._write(
                lambda: self._backend.ingest_segment_summary(SegmentInput.from_dict(payload)),
                operation="segment_ingest",
                default=_WRITE_FAILED,
            )
            if result is not _WRITE_FAILED:
                self._emit({
                    "kind": "segment_persisted",
                    "segment_id": segment_id,
                    "attempt": attempt,
                })
                return result
            if attempt >= _SEGMENT_MAX_ATTEMPTS:
                raise SegmentRetryExhaustedError(
                    f"segment_ingest failed after {_SEGMENT_MAX_ATTEMPTS} attempts"
                )
            delay = min(
                self._write_retry_max,
                self._write_retry_base * (2 ** min(attempt - 1, 8)),
            )
            self._emit({
                "kind": "segment_retrying",
                "segment_id": segment_id,
                "attempt": attempt,
                "retry_after_sec": delay,
            })
            await asyncio.sleep(delay)
        raise asyncio.CancelledError

    async def _publish_persisted_summary(self, summary: RuntimeSummary, result: Any) -> None:
        action = str(getattr(result, "action", "new") or "new")
        trace = {
            "monitor_llm_call_id": summary.refs.get("monitor_llm_call_id", ""),
            "summary_error": summary.refs.get("summary_error", ""),
            "source_segment_id": summary.segment_id,
            "source_start_ms": summary.start_ms,
            "source_end_ms": summary.end_ms,
            "source_event_ids": list(summary.refs.get("event_ids") or ()),
            "requested_action": (summary.refs.get("chunk_merge") or {}).get("action", ""),
            "applied_action": action,
            "merge_reason": str(getattr(result, "reason", "") or ""),
            "memory_persisted": True,
        }
        summary = replace(summary, refs={**summary.refs, **trace})
        chunks = tuple(getattr(result, "canonical_chunks", ()) or ())
        canonical = tuple(_runtime_summary_from_chunk(chunk, action=action) for chunk in chunks)
        canonical = tuple(
            replace(item, refs={**item.refs, **trace})
            for item in canonical if item is not None
        )
        summary = replace(summary, refs={
            **summary.refs,
            "canonical_summaries": [{
                "summary_id": item.segment_id,
                "summary": item.text,
                "start_ms": item.start_ms,
                "end_ms": item.end_ms,
                "uncertainty": list(item.uncertainty),
                "source_chunk_ids": list(item.refs.get("source_chunk_ids") or ()),
            } for item in canonical],
        })
        if action == "new" and canonical:
            summary = replace(summary, refs={
                **summary.refs,
                "revision": canonical[0].refs.get("revision", 1),
                "segment_history": canonical[0].refs.get("segment_history") or (),
            })
        corrected_new = action == "new" and canonical and (
            (summary.refs.get("chunk_merge") or {}).get("action") in {"extend", "merge", "split"}
        )
        evidence_only = bool(summary.refs.get("summary_empty")) and not canonical
        if ((action != "new" and canonical) or corrected_new or evidence_only) and callable(self._on_reconcile):
            remove_ids = {
                summary.segment_id,
                *tuple(getattr(result, "absorbed_chunk_ids", ()) or ()),
                *(
                    source_id
                    for chunk in chunks
                    for source_id in tuple(getattr(chunk, "source_chunk_ids", ()) or ())
                ),
            }
            value = self._on_reconcile(
                canonical,
                remove_segment_ids=remove_ids,
                completed_segment_id=summary.segment_id,
                source_summary=summary,
            )
        else:
            published = summary
            if corrected_new:
                published = replace(canonical[0], refs={
                    **summary.refs, **canonical[0].refs, "model_summary": summary.text,
                })
            value = self._on_summary(published) if callable(self._on_summary) else None
        if hasattr(value, "__await__"):
            await value

    async def _write(
        self,
        factory: Callable[[], Any],
        *,
        operation: str,
        default: Any = None,
    ) -> Any:
        if not self._write_enabled:
            self._reject_write(operation)
            return default
        if not await self._wait_for_previous_write():
            return default
        async with self._write_lock:
            if not await self._wait_for_previous_write():
                return default
            task = asyncio.create_task(factory(), name=f"memory-write:{operation}")
            self._write_task = task
            try:
                done, _ = await asyncio.wait({task}, timeout=self._store_timeout)
                if task not in done:
                    task.cancel()
                    task.add_done_callback(self._release_write)
                    self._trip_write_breaker(
                        operation,
                        asyncio.TimeoutError(
                            f"timed out after {self._store_timeout:g}s"
                        ),
                    )
                    return default
                result = task.result()
            except asyncio.CancelledError:
                task.cancel()
                task.add_done_callback(self._release_write)
                raise
            except (StaleSummaryContextError, MissingSummaryEvidenceError):
                raise
            except Exception as exc:
                self._trip_write_breaker(operation, exc)
                return default
            finally:
                if task.done() and self._write_task is task:
                    self._write_task = None
        was_degraded = self._write_failures > 0 or self._write_retry_at > 0
        self._write_failures = 0
        self._write_retry_at = 0.0
        if was_degraded:
            self._emit({"kind": "write_restored", **self.health_snapshot()})
        return result

    async def _wait_for_previous_write(self) -> bool:
        task = self._write_task
        if task is None or task.done():
            return True
        # Do not overlap an unknown commit, or let its delayed cancellation
        # hold the serial summary worker forever. Its owner consumes the result.
        if task.cancelling():
            return False
        done, _ = await asyncio.wait({task}, timeout=self._store_timeout)
        return bool(done)

    def _write_pending(self) -> bool:
        return self._write_task is not None and not self._write_task.done()

    def _release_write(self, task: asyncio.Task[Any]) -> None:
        consume_task_result(task)
        if self._write_task is task:
            self._write_task = None

    def _release_search(self, task: asyncio.Task[Any]) -> None:
        consume_task_result(task)
        if self._search_task is task:
            self._search_task = None

    def _trip_write_breaker(self, operation: str, exc: BaseException) -> None:
        self._write_failures += 1
        cooldown = min(
            self._write_retry_max,
            self._write_retry_base * (2 ** min(self._write_failures - 1, 8)),
        )
        self._write_retry_at = time.monotonic() + cooldown
        logger.warning(
            "Memory write disabled for %.1fs after %s failed; Brain continues without persistence: %s: %s",
            cooldown,
            operation,
            type(exc).__name__,
            str(exc)[:300],
        )
        self._emit({
            "kind": "write_degraded",
            "operation": operation,
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
            **self.health_snapshot(),
        })

    def _emit(self, payload: dict[str, Any]) -> None:
        if not callable(self._event_sink):
            return
        try:
            result = self._event_sink(dict(payload))
            if hasattr(result, "__await__"):
                task = asyncio.create_task(result)
                task.add_done_callback(consume_task_result)
        except Exception:
            pass


def _runtime_summary_from_chunk(chunk: Any, *, action: str) -> RuntimeSummary | None:
    chunk_id = str(getattr(chunk, "chunk_id", "") or "")
    text = str(getattr(chunk, "summary", "") or "").strip()
    if not chunk_id or not text:
        return None
    return RuntimeSummary(
        segment_id=chunk_id,
        session_id=str(getattr(chunk, "session_id", "") or "default"),
        start_ms=int(getattr(chunk, "start_ms", 0) or 0),
        end_ms=int(getattr(chunk, "end_ms", 0) or 0),
        text=text,
        source=str(getattr(chunk, "summary_source", "brain") or "brain"),
        uncertainty=tuple(getattr(chunk, "uncertainty", ()) or ()),
        refs={
            "semantic_summary": str(getattr(chunk, "semantic_summary", "") or ""),
            "dialogue": [dict(item) for item in getattr(chunk, "dialogue", ()) or ()],
            "source_chunk_ids": list(getattr(chunk, "source_chunk_ids", ()) or ()),
            "media_spans": [
                dict(item)
                for item in getattr(chunk, "media_spans", ()) or ()
                if isinstance(item, dict)
            ],
            "frame_ids": list(getattr(chunk, "frame_ids", ()) or ()),
            "merge_action": action,
            "revision": int(getattr(chunk, "revision", 1)),
            "segment_history": [dict(item) for item in getattr(chunk, "segment_history", ()) or ()],
        },
    )
