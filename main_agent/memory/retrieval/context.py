# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import replace
from typing import Any

from utils.timing import latency_span, memory_read_scope

from main_agent.memory.contracts import MemoryBackendPort, SharedMemoryView
from main_agent.memory.timeout import consume_task_result, hard_timeout


class MemoryContextProvider:
    """Build the same bounded memory view for every Brain caller."""

    def __init__(self, backend: MemoryBackendPort, *, timeout_sec: float = 5.0) -> None:
        self._backend = backend
        self._timeout = max(0.05, timeout_sec)
        self._inflight: asyncio.Task[dict[str, Any]] | None = None
        self._inflight_started = 0.0
        self._inflight_read_id = ""
        self._last_good: dict[str, SharedMemoryView] = {}
        self._last_good_at: dict[str, float] = {}

    async def view(self, query: dict[str, Any]) -> SharedMemoryView:
        with memory_read_scope() as read_id, latency_span(
            "brain.context.memory_view",
            session_id=str(query.get("session_id") or "default"),
            timeout_sec=self._timeout,
            visual_frame_count=len(query.get("visual_frames") or ()),
            identity_observation_count=len(query.get("identity_observations") or ()),
            input_id=str(query.get("input_id") or ""),
        ) as attributes:
            session_id = str(query.get("session_id") or "default")
            previous = self._last_good.get(session_id)
            age = time.monotonic() - self._last_good_at.get(session_id, float("-inf"))
            if query.get("prefer_cached") and previous is not None and age <= 10.0:
                attributes.update(memory_status="stale", reused_snapshot=True, snapshot_age_ms=round(age * 1000))
                return replace(previous, status="stale", diagnostic_read_id=read_id,
                               error="人物事件复用近期记忆快照；当前人物与任务以本轮观察和运行状态为准。")
            result = await self._view(query, attributes)
            if result.status not in {"failed", "stale"}:
                self._last_good[str(query.get("session_id") or "default")] = result
                self._last_good_at[session_id] = time.monotonic()
            attributes["memory_status"] = result.status
            if result.status == "failed":
                attributes["status"] = "failed"
            return replace(result, diagnostic_read_id=read_id)

    async def _view(self, query: dict[str, Any], attributes: dict[str, Any]) -> SharedMemoryView:
        # Do not queue more reads behind a backend call that ignored
        # cancellation. A failed memory view must not delay Brain inference.
        if self._inflight is not None and not self._inflight.done():
            attributes["fallback_reason"] = "previous_call_stopping"
            attributes["previous_call_age_ms"] = round((time.perf_counter() - self._inflight_started) * 1000, 3)
            attributes["previous_memory_read_id"] = self._inflight_read_id
            return await self._failed_view(
                query,
                "automatic memory retrieval is unavailable while a previous call is stopping",
            )
        task = asyncio.create_task(
            self._backend.retrieve_for_brain(query),
            name="memory-context-retrieve",
        )
        self._inflight = task
        wait_started = time.perf_counter()
        self._inflight_started = wait_started
        self._inflight_read_id = str(attributes.get("memory_read_id") or "")
        try:
            with latency_span("brain.context.memory_wait", timeout_sec=self._timeout) as wait_attributes:
                done, _ = await asyncio.wait({task}, timeout=self._timeout)
                wait_attributes["deadline_exceeded"] = task not in done
                wait_attributes["timeout_overshoot_ms"] = round(max(
                    0, time.perf_counter() - wait_started - self._timeout,
                ) * 1000, 3)
                if task not in done:
                    wait_attributes["status"] = "timeout"
            if task not in done:
                attributes["fallback_reason"] = "timeout"
                task.cancel()
                task.add_done_callback(self._release)
                return await self._failed_view(
                    query,
                    f"automatic memory retrieval timed out after {self._timeout:g}s",
                )
            raw = task.result()
        except asyncio.CancelledError:
            task.cancel()
            task.add_done_callback(self._release)
            raise
        except asyncio.TimeoutError:
            attributes["fallback_reason"] = "backend_timeout"
            return await self._failed_view(
                query,
                f"automatic memory retrieval timed out after {self._timeout:g}s",
            )
        except Exception as exc:
            attributes["fallback_reason"] = "backend_error"
            attributes["error_type"] = type(exc).__name__
            return await self._failed_view(
                query,
                str(exc) or type(exc).__name__,
            )
        finally:
            if task.done() and self._inflight is task:
                self._inflight = None
        return SharedMemoryView(
            text=str(raw.get("text") or "").strip(),
            people=dict(raw.get("people_context") or {}),
            identity_map=dict(raw.get("identity_map") or {}),
            face_identity_map=(
                dict(raw.get("face_identity_map") or {}) if "face_identity_map" in raw else None
            ),
            facts=tuple(str(item) for item in raw.get("general_facts") or ()),
            summaries=tuple(
                dict(item) for item in raw.get("recent_chunks") or () if isinstance(item, dict)
            ),
            summary_state=dict(raw.get("summary_state") or {}),
            recent_dialogue=tuple(
                dict(item)
                for item in raw.get("recent_dialogue") or ()
                if isinstance(item, dict)
            ),
        )

    def _release(self, task: asyncio.Task[dict[str, Any]]) -> None:
        consume_task_result(task)
        if self._inflight is task:
            self._inflight = None

    async def _failed_view(
        self,
        query: dict[str, Any],
        error: str,
    ) -> SharedMemoryView:
        session_id = str(query.get("session_id") or "default")
        previous = self._last_good.get(session_id)
        if previous is not None:
            # Preserve the complete facts/summary snapshot together. A partial
            # refresh must never retire chunks before its facts are visible.
            return replace(previous, status="stale", error=error)
        with latency_span("brain.context.memory_fallback", timeout_sec=min(1.0, self._timeout)) as attributes:
            try:
                dialogue = await hard_timeout(
                    self._backend.read_uncovered_dialogue(
                        session_id,
                        limit=100,
                        now_ms=int(query.get("now_ms") or 0),
                    ),
                    timeout_sec=min(1.0, self._timeout),
                )
            except Exception as exc:
                attributes["status"] = "timeout" if isinstance(exc, asyncio.TimeoutError) else "failed"
                attributes["error_type"] = type(exc).__name__
                dialogue = []
            attributes["dialogue_count"] = len(dialogue)
        return SharedMemoryView(
            recent_dialogue=tuple(dialogue),
            status="failed",
            error=error,
        )


