# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Segment observations share summary context; records keep explicit sources."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from types import SimpleNamespace

from providers.llm import LLMMessage
from main_agent.prompts.object_memory import render_object_memory_prompt
from main_agent.memory.objects.config import ObjectMemoryConfig
from main_agent.memory.storage.objects import async_object_store
from main_agent.memory.async_operations import AsyncOperations, consume_result
from utils.telemetry import record_llm_observation
from main_agent.memory.timeout import hard_timeout
from main_agent.memory.people.keys import is_person_id
from main_agent.memory.episodic.evidence import minimal_evidence
from main_agent.memory.episodic.summary import _summary_evidence_content
from main_agent.runtime.content.memory.projection import USER_EVENT_KINDS, project_timeline

logger = logging.getLogger(__name__)

class ObjectMemoryService:
    def __init__(self, store, llm, frame_store):
        store = async_object_store(store)
        self.store, self.config, self.llm, self.frame_store = store, store.config or ObjectMemoryConfig(), llm, frame_store
        self._jobs = {}
        self._lock = asyncio.Lock()
        self._operation_lock = asyncio.Lock()
        self._operations = AsyncOperations()
        self._closed = False
        self._event_sink = None
        self.last_result = {}

    def set_event_sink(self, sink):
        self._event_sink = sink

    def _emit(self, stage, **data):
        if self._event_sink:
            self._event_sink({"kind": "object_memory", "stage": stage, **data})

    @staticmethod
    def _segment_frames(segment):
        from copy import deepcopy
        from main_agent.runtime.content.memory.projection import project_timeline
        for event in project_timeline(segment.events, audience="summary"):
            if event.kind != "frame" or event.data.get("frame") is None:
                continue
            visual = event.data["frame"]
            value = visual if isinstance(visual, dict) else visual.model_dump()
            metadata = deepcopy(event.data.get("metadata") or {})
            fid = str(metadata.get("capture_id") or event.ref)
            metadata.setdefault("capture_id", fid)
            metadata.setdefault("location_context", {})
            url = event.data.get("object_image_url") or value.get("image_data_url", "")
            yield SimpleNamespace(input_id=fid, event_id=event.id, session_id=event.session_id,
                timestamp_ms=event.timestamp_ms, metadata=metadata,
                image=SimpleNamespace(id=fid, value={"raw_image_data_url": url,
                    "model_image_data_url": value.get("image_data_url", "")}))

    def register_segment(self, segment, on_complete=None, before_register=None, context_task=None):
        if self._closed:
            raise RuntimeError("object observer is closed")
        if segment.id in self._jobs:
            return
        if before_register is not None and before_register() is False:
            raise OSError("object segment was not durably retained")
        task = asyncio.create_task(self._process_segment(segment, on_complete, context_task), name="object-observer")
        self._jobs[segment.id] = task
        def finished(done):
            self._jobs.pop(segment.id, None)
            if not done.cancelled() and done.exception():
                error = done.exception()
                logger.error("Object segment %s failed: %s", segment.id, error, exc_info=error)
                self.last_result = {"status": "failed", "error_type": type(error).__name__, "error": str(error)}
                self._emit("failed", segment_id=segment.id, **self.last_result)
        task.add_done_callback(finished)

    async def _process_segment(self, segment, on_complete, context_task=None):
        return await self._operations.run("segments",
            lambda: self._process_segment_once(segment, on_complete, context_task), self._operation_timeout())

    def _operation_timeout(self):
        return self.config.model_timeout_sec + 4*self.config.storage_timeout_sec + self.config.query_timeout_sec

    async def _process_segment_once(self, segment, on_complete, context_task=None):
        async with self._lock:
            prior_memory, people_context = await asyncio.shield(context_task) if context_task is not None else ("", {})
            records = await self.process_segment(segment, prior_memory=prior_memory, people_context=people_context)
            self.last_result = {"status": "saved", "ids": records}
            if on_complete:
                on_complete()
            self._emit("saved", segment_id=segment.id, ids=records)

    async def process_segment(self, segment, *, prior_memory="", people_context=None):
        frames = {frame.event_id: frame for frame in self._segment_frames(segment)}
        evidence = minimal_evidence(segment)
        users = {event.id for event in project_timeline(segment.events, audience="summary")
                 if event.kind in USER_EVENT_KINDS and event.session_id == segment.session_id
                 and not (event.data.get("metadata") or {}).get("system_origin")}
        turns = sorted((turn for turn in evidence.dialogue if turn["event_id"] in users and turn["text"].strip()),
                       key=lambda turn: turn["ts_ms"])
        statements = {f"S{index+1}": turn for index, turn in enumerate(turns)}
        statement_refs = {turn["event_id"]: ref for ref, turn in statements.items()}
        content = await asyncio.to_thread(_summary_evidence_content, segment, evidence=evidence,
            prior_memory=prior_memory, people_context=people_context or {}, include_frame_refs=True,
            statement_refs=statement_refs, image_renderer=lambda event: self._model_url(frames[event.id]))
        people = people_context or {}
        known = {key for key in people if is_person_id(key)}
        known.update(value["subject_id"] for value in people.values()
                     if isinstance(value, dict) and isinstance(value.get("subject_id"), str))
        known.update((people.get("__face_identity_map__") or {}).values())
        return await self._incremental(content, frames, statements, known,
            session_id=segment.session_id, before_ms=segment.start_ms, segment_id=segment.id)

    async def _incremental(self, content, frames, statements, known, *, session_id, before_ms, segment_id, single_frame=False):
        return await self._operations.run("observation", lambda: self._incremental_once(
            content, frames, statements, known, session_id=session_id, before_ms=before_ms,
            segment_id=segment_id, single_frame=single_frame), self._operation_timeout())

    async def _incremental_once(self, content, frames, statements, known, *, session_id, before_ms, segment_id, single_frame=False):
        async with self._operation_lock:
            if self._closed:
                raise RuntimeError("object observer is closed")
            return await self._run_incremental(content, frames, statements, known,
                session_id=session_id, before_ms=before_ms, segment_id=segment_id, single_frame=single_frame)

    async def _run_incremental(self, content, frames, statements, known, *, session_id, before_ms, segment_id, single_frame=False):
        from main_agent.memory.objects.incremental import history_context, build_operations, commit_operations
        from main_agent.memory.objects.write_plan import ObjectWritePlan
        ready = getattr(self.store, "ready", None)
        if ready:
            await ready()
        journal = ObjectWritePlan(self.store, session_id, segment_id)
        saved = await asyncio.to_thread(journal.load)
        if saved is not None:
            if saved.get("complete"):
                records = await self.store.get_many(saved["ids"]) if saved["ids"] else {}
                if any(key not in records for key in saved["ids"]):
                    raise RuntimeError("object receipt belongs to missing records; check storage configuration")
                return saved["ids"]
            operations = journal.operations(saved)
        else:
            records, refs, truncated = await history_context(self, frames, session_id, before_ms)
            if any(row.get("location_backfill_allowed") for row in records):
                from .records import capture_location, has_coordinates
                located_refs = [ref for ref, frame in frames.items()
                    if has_coordinates(capture_location(frame, self.config.location_max_age_ms))]
                content = [*content, {"type": "text", "text":
                    "可补齐观察坐标的当前图片 frame_ref：" + "、".join(located_refs)
                    + "。缺坐标的历史物品只有在这些图片中确实再次被看到时，才能用 seen 补齐坐标。"}]
            payload = await self._observe(content, records=records, history_truncated=truncated, single_frame=single_frame)
            operations = await build_operations(self, payload, refs, frames, statements, known, session_id, segment_id)
            await asyncio.to_thread(journal.save, *operations)
        ids = await commit_operations(self, *operations)
        await asyncio.to_thread(journal.complete, ids)
        return ids

    def _model_url(self, frame):
        """Resize the original for objects without changing shared views or evidence."""
        value = frame.image.value
        raw = (value.get("raw_image_data_url") or value.get("image_data_url")) if isinstance(value, dict) else value
        if isinstance(value, dict) and value.get("object_model_image_data_url"):
            return value["object_model_image_data_url"]
        import cv2
        import numpy as np
        from main_agent.perception.config import load_perception_config
        from main_agent.perception.packager import _limit_image_size, _jpeg_data_url

        data = base64.b64decode(raw.split(",", 1)[1]) if isinstance(raw, str) else raw
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return raw
        image_config = load_perception_config().brain_image
        bounds = {key: value for key, value in {
            "max_width": self.config.image_max_width,
            "max_height": self.config.image_max_height,
        }.items() if value is not None}
        if bounds:
            image_config = type(image_config).model_validate({**image_config.model_dump(), **bounds})
        sized = _limit_image_size(image, image_config)
        result = raw if sized is image and isinstance(raw, str) else _jpeg_data_url(sized, quality=image_config.jpeg_quality)
        if isinstance(value, dict):
            value["object_model_image_data_url"] = result
        return result

    async def process_frame(self, frame):
        content = [{"type": "text", "text": "frame_ref=F1"},
                   {"type": "image_url", "image_url": {"url": self._model_url(frame)}}]
        return await self._incremental(content, {"F1": frame}, {}, set(),
            session_id=frame.session_id, before_ms=frame.timestamp_ms,
            segment_id="frame:" + str(frame.metadata.get("capture_source_id") or "") + ":" + frame.image.id,
            single_frame=True)

    async def _observe(self, content, *, records=(), history_truncated=False, single_frame=False):
        if self._closed:
            raise RuntimeError("object observer is closed")
        if self.llm is None:
            raise RuntimeError("object observation model unavailable")
        prompt = render_object_memory_prompt(records=records,
            history_truncated=history_truncated, single_frame=single_frame)
        messages = [
            LLMMessage(role="system", content=prompt["system"]),
            LLMMessage(role="user", content=[*content, {"type": "text", "text": prompt["task_user"]}])]
        started, response, error = time.perf_counter(), None, ""
        try:
            response = await hard_timeout(self.llm.chat(messages=messages,
                tools=[], tool_choice="none", temperature=0, max_tokens=3000, thinking=False,
                extra={"response_format": {"type": "json_object"}}), self.config.model_timeout_sec)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            record_llm_observation(component="memory", tag="object_observation", purpose="object_observation",
                messages=messages, response_text=getattr(response, "text", ""),
                tool_calls=getattr(response, "tool_calls", None), reasoning_text="",
                provider=getattr(response, "provider", ""), model=getattr(response, "model", ""),
                usage=dict(getattr(response, "usage", {}) or {}), latency_ms=(time.perf_counter()-started)*1000,
                ok=not error, error=error, span_name="memory.object_observation", span_blocking=False)
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        from main_agent.memory.objects.incremental import validate_response
        return validate_response(json.loads(text), self.config.object_limit)

    async def drain(self):
        if self._jobs:
            _, pending = await asyncio.wait(tuple(self._jobs.values()), timeout=self._operation_timeout())
            if pending:
                raise TimeoutError("object observation drain deadline exceeded")

    async def close(self):
        self._closed = True
        jobs = tuple(self._jobs.values())
        for task in jobs:
            task.cancel()
            task.add_done_callback(consume_result)
        if jobs:
            await asyncio.wait(jobs, timeout=1.0)
        await self._operations.close(timeout=1.0)
