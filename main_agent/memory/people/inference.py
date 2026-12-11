# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import time
from collections.abc import Sequence
from contextlib import AsyncExitStack
from typing import Any

import httpx

from main_agent.contracts import VisualFrameInput
from main_agent.perception.asr import AsrSignal
from main_agent.memory.people.keys import BINDING_STATUSES, is_person_id
from main_agent.memory.models import IdentityMemory, now_ms
from main_agent.memory.contracts import IdentityWriter
from main_agent.prompts import get_prompt_manager
from providers.vision.face_identity_config import face_identity_url
from utils.observer import NoOpTraceObserver, TraceObserver, emit_event


logger = logging.getLogger(__name__)


class PersonIdentityService:
    """Infer and persist identities for people already bound by FaceIdentity."""

    def __init__(
        self,
        *,
        llm_client: Any,
        memory: IdentityWriter,
        observer: TraceObserver | None = None,
    ) -> None:
        self._llm = llm_client
        self._memory = memory
        self._observer = observer or NoOpTraceObserver()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._person_locks: dict[str, asyncio.Lock] = {}
        self._closed = False

    def submit(
        self,
        *,
        signal: AsrSignal,
        frames: Sequence[VisualFrameInput],
    ) -> asyncio.Task[Any] | None:
        """Schedule one scene-level inference for all existing person bindings."""
        if self._closed or self._llm is None or signal.kind != "speech_final":
            return None
        scene = _bound_scene(frames)
        person_ids = tuple(sorted(scene["people"]))
        target_person_ids = tuple(scene["target_person_ids"])
        _emit_submission(self._observer, signal, frames=frames, scene=scene)
        if not person_ids:
            _emit_skip(
                self._observer,
                signal,
                reason="missing_person_id",
                scene=scene,
            )
            return None
        if not target_person_ids:
            _emit_skip(
                self._observer,
                signal,
                reason="no_target_person",
                scene=scene,
            )
            return None
        if not str(signal.text or "").strip():
            _emit_skip(
                self._observer,
                signal,
                reason="empty_asr_text",
                scene=scene,
            )
            return None
        task = asyncio.create_task(
            self._infer_scene_and_store(
                scene=scene,
                signal=signal,
                frames=tuple(frames),
            ),
            name=f"person-identity-scene-{signal.session_id}-{signal.timestamp_ms}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    async def wait_background_tasks(self) -> list[Any]:
        tasks = tuple(task for task in self._tasks if not task.done())
        if not tasks:
            return []
        return list(await asyncio.gather(*tasks, return_exceptions=True))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = tuple(task for task in self._tasks if not task.done())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        self._person_locks.clear()

    async def _infer_scene_and_store(
        self,
        *,
        scene: dict[str, Any],
        signal: AsrSignal,
        frames: tuple[VisualFrameInput, ...],
    ) -> None:
        started = time.perf_counter()
        person_ids = tuple(scene["target_person_ids"])
        common = _event_context(signal, scene=scene)
        emit_event(
            "memory",
            "person_identity_inference_started",
            common,
            observer=self._observer,
        )
        try:
            async with AsyncExitStack() as stack:
                for person_id in person_ids:
                    memory_key = scene.get("source_face_keys", {}).get(person_id, person_id)
                    lock = self._person_locks.setdefault(memory_key, asyncio.Lock())
                    await stack.enter_async_context(lock)
                current = {
                    person_id: await self._read_current(
                        scene.get("source_face_keys", {}).get(person_id, person_id)
                    )
                    for person_id in person_ids
                }
                current = {person_id: current[person_id] for person_id in person_ids}
                messages = _messages(
                    scene=scene,
                    signal=signal,
                    frames=frames,
                    current=current,
                )
                llm_started = time.perf_counter()
                try:
                    response = await _call_llm(self._llm, messages)
                except Exception as exc:
                    _record_identity_llm(
                        messages=messages,
                        response=None,
                        latency_ms=(time.perf_counter() - llm_started) * 1000,
                        error=str(exc),
                        person_ids=person_ids,
                    )
                    raise
                _record_identity_llm(
                    messages=messages,
                    response=response,
                    latency_ms=(time.perf_counter() - llm_started) * 1000,
                    error="",
                    person_ids=person_ids,
                )
                candidates = _parse_identity_updates(
                    str(getattr(response, "text", "") or ""),
                    allowed_person_ids=person_ids,
                )
                emit_event(
                    "memory",
                    "person_identity_inference_completed",
                    {
                        **common,
                        "latency_ms": round((time.perf_counter() - started) * 1000),
                        "inferred_person_ids": sorted(candidates),
                        "result_count": len(candidates),
                        "abstained": not candidates,
                    },
                    observer=self._observer,
                )
                if not candidates:
                    _emit_skip(
                        self._observer,
                        signal,
                        reason="model_abstained_or_invalid_result",
                        scene=scene,
                    )
                    return
                for person_id, candidate in candidates.items():
                    existing = current.get(person_id)
                    merged = _merge_identity(existing, candidate)
                    if merged is None:
                        _emit_skip(
                            self._observer,
                            signal,
                            reason="lower_confidence_conflict",
                            person_id=person_id,
                            scene=scene,
                        )
                        continue
                    submission_id = str(
                        signal.metadata.get("identity_submission_id") or ""
                    )
                    stored = await self._memory.upsert_person_identity(
                        scene.get("source_face_keys", {}).get(person_id, person_id),
                        merged,
                        submission_id=submission_id,
                    )
                    operation = _identity_operation(existing, merged)
                    payload = {
                        **common,
                        "person_id": person_id,
                        "source_face_key": scene.get("source_face_keys", {}).get(person_id, ""),
                        "name": merged.name,
                        "description": merged.description,
                        "confidence": merged.confidence,
                        "previous_confidence": (
                            existing.confidence if existing is not None else None
                        ),
                        "formed_at_ms": merged.formed_at_ms,
                        "operation": operation,
                        "stored": bool(stored),
                    }
                    emit_event(
                        "memory",
                        "person_identity_stored",
                        payload,
                        observer=self._observer,
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            emit_event(
                "memory",
                "person_identity_failed",
                {
                    **common,
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:300],
                },
                observer=self._observer,
            )
            raise

    async def _read_current(self, person_id: str) -> IdentityMemory | None:
        return await self._memory.read_person_identity(person_id)

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        try:
            task.result()
        except Exception:
            logger.exception("Fast person identity inference failed")

    def revoke_submission(self, *, session_id: str, speech_event_id: str) -> None:
        self._memory.revoke_identity_submission(
            session_id=str(session_id or "default"),
            speech_event_id=str(speech_event_id or ""),
        )

    async def project_persisted_identity(
        self,
        person_id: str,
        identity: Any,
        *,
        submission_id: str = "",
    ) -> bool:
        del submission_id
        name = str(getattr(identity, "name", "") or "").strip()
        if not name:
            return False
        return await _sync_face_display_name(person_id, name)


async def _sync_face_display_name(person_id: str, name: str) -> bool:
    person_id = str(person_id or "").strip()
    name = str(name or "").strip()
    normalized = name.casefold()
    if (
        not re.fullmatch(r"person_\d{4,}", person_id)
        or normalized in {
            "",
            "visitor",
            "unknown",
            "访客",
            "陌生人",
            person_id.casefold(),
            f"visitor {person_id}".casefold(),
            f"unknown {person_id}".casefold(),
        }
    ):
        return False
    base_url = face_identity_url().rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.patch(
                f"{base_url}/api/v1/identities/{person_id}",
                json={"display_name": name, "name_source": "agent_inferred"},
            )
            response.raise_for_status()
        return True
    except Exception:  # noqa: BLE001 -- identity is already stored
        logger.debug(
            "FaceIdentity name projection failed for %s",
            person_id,
            exc_info=True,
        )
        return False


def _bound_scene(frames: Sequence[VisualFrameInput]) -> dict[str, Any]:
    latest = max(frames, key=lambda frame: int(frame.source_ts or 0), default=None)
    latest_faces = latest.faces or [] if latest is not None else []
    candidate_person_ids = {
        str(face.person_id or "").strip()
        for face in latest_faces
        if is_person_id(str(face.person_id or "").strip())
        and str(face.identity_status or "").strip().lower() in BINDING_STATUSES
    }
    people: dict[str, list[dict[str, Any]]] = {}
    face_observation_count = 0
    unbound_face_count = sum(
        1
        for face in latest_faces
        if str(face.person_id or "").strip() not in candidate_person_ids
    )
    for frame in frames:
        for face in frame.faces or []:
            face_observation_count += 1
            person_id = str(face.person_id or "").strip()
            status = str(face.identity_status or "").strip().lower()
            if (
                person_id not in candidate_person_ids
                or status not in BINDING_STATUSES
            ):
                continue
            observation = face.model_dump(mode="python")
            observation["source_ts"] = int(frame.source_ts or 0)
            people.setdefault(person_id, []).append(observation)
    return {
        "people": people,
        "source_face_keys": {
            person_id: f"face:{next(iter(store_ids))}:{person_id}"
            for person_id, observations in people.items()
            if len(store_ids := {
                str(item.get("identity_store_id") or "")
                for item in observations
            }) == 1 and "" not in store_ids
        },
        "target_person_ids": tuple(
            sorted(
                set(people) - {
                    person_id for person_id, observations in people.items()
                    if len({str(item.get("identity_store_id") or "") for item in observations}) > 1
                }
            )
        ),
        "face_observation_count": face_observation_count,
        "unbound_face_count": unbound_face_count,
        "scene_mode": "multi_person" if len(people) > 1 else "single_person",
    }


def _messages(
    *,
    scene: dict[str, Any],
    signal: AsrSignal,
    frames: tuple[VisualFrameInput, ...],
    current: dict[str, IdentityMemory | None],
) -> list[dict[str, Any]]:
    scene_people = {
        person_id: observations
        for person_id, observations in scene["people"].items()
    }
    current_payload = {
        person_id: (
            {
                "name": identity.name,
                "description": identity.description,
                "confidence": identity.confidence,
                "formed_at_ms": identity.formed_at_ms,
            }
            if identity is not None
            else None
        )
        for person_id, identity in current.items()
    }
    rendered = get_prompt_manager().render(
        "person_identity",
        file="person_identity.yaml",
        transcript=str(signal.text or "").strip(),
        scene_mode=scene["scene_mode"],
        people_json=json.dumps(scene_people, ensure_ascii=False, sort_keys=True),
        unbound_face_count=scene["unbound_face_count"],
        current_json=json.dumps(current_payload, ensure_ascii=False, sort_keys=True),
    )
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": str(rendered.get("user") or "").strip(),
    }]
    for frame in frames[:3]:
        image_url = str(frame.image_data_url or "").strip()
        if image_url:
            content.append({"type": "image_url", "image_url": {"url": image_url}})
    return [
        {"role": "system", "content": str(rendered.get("system") or "").strip()},
        {"role": "user", "content": content},
    ]


async def _call_llm(llm_client: Any, messages: list[dict[str, Any]]) -> Any:
    chat = getattr(llm_client, "chat", None)
    if not callable(chat):
        raise TypeError("llm_client must provide chat()")
    kwargs: dict[str, Any] = {
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 600,
        "thinking": False,
    }
    try:
        parameters = inspect.signature(chat).parameters
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if not accepts_kwargs:
            kwargs = {key: value for key, value in kwargs.items() if key in parameters}
    except (TypeError, ValueError):
        kwargs.pop("thinking", None)
    return await chat(**kwargs)


def _record_identity_llm(
    *,
    messages: list[dict[str, Any]],
    response: Any | None,
    latency_ms: float,
    error: str,
    person_ids: Sequence[str],
) -> None:
    try:
        from utils.telemetry import record_llm_observation

        record_llm_observation(
            component="memory",
            tag="person_identity",
            purpose="person_identity",
            messages=list(messages),
            response_text=str(getattr(response, "text", "") or ""),
            tool_calls=getattr(response, "tool_calls", None),
            reasoning_text=str(getattr(response, "reasoning_content", "") or ""),
            provider=str(getattr(response, "provider", "") or ""),
            model=str(getattr(response, "model", "") or ""),
            latency_ms=latency_ms,
            usage=dict(getattr(response, "usage", {}) or {}),
            ok=not error,
            error=error,
            context_manifest={"person_ids": list(person_ids)},
            span_name="llm.person_identity",
            span_blocking=False,
            span_attributes={"person_count": len(person_ids)},
        )
    except Exception:
        logger.debug("Failed to record person identity LLM telemetry", exc_info=True)


def _parse_identity_updates(
    text: str,
    *,
    allowed_person_ids: Sequence[str],
) -> dict[str, IdentityMemory]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match is None:
            return {}
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    if not isinstance(payload, dict):
        return {}
    raw_updates = payload.get("identities")
    allowed = tuple(dict.fromkeys(str(item) for item in allowed_person_ids))
    if not isinstance(raw_updates, list):
        return {}
    updates: dict[str, IdentityMemory] = {}
    allowed_set = set(allowed)
    timestamp = now_ms()
    for item in raw_updates:
        if not isinstance(item, dict):
            continue
        person_id = str(item.get("person_id") or "").strip()
        if person_id not in allowed_set or person_id in updates:
            continue
        name = str(item.get("name") or "").strip()
        description = str(item.get("description") or "").strip()
        if not name and not description:
            continue
        try:
            confidence = max(0.0, min(1.0, float(item.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            continue
        if confidence <= 0:
            continue
        updates[person_id] = IdentityMemory(
            name=name,
            description=description,
            confidence=confidence,
            formed_at_ms=timestamp,
        )
    return updates


def _merge_identity(
    current: IdentityMemory | None,
    candidate: IdentityMemory,
) -> IdentityMemory | None:
    if current is None:
        return candidate
    # A reliable self-introduction or direct correction may update the name.
    name = candidate.name or current.name
    description = candidate.description or current.description
    same_content = name == current.name and description == current.description
    if not same_content and candidate.confidence < current.confidence:
        return None
    return IdentityMemory(
        name=name,
        description=description,
        confidence=candidate.confidence,
        formed_at_ms=current.formed_at_ms if same_content else candidate.formed_at_ms,
    )


def _identity_operation(
    current: IdentityMemory | None,
    identity: IdentityMemory,
) -> str:
    if current is None:
        return "created"
    if current.name == identity.name and current.description == identity.description:
        return "confidence_refreshed"
    return "updated"


def _event_context(
    signal: AsrSignal,
    *,
    scene: dict[str, Any],
) -> dict[str, Any]:
    person_ids = sorted(scene["people"])
    return {
        "session_id": signal.session_id,
        "start_ms": int(signal.start_timestamp_ms or signal.timestamp_ms),
        "end_ms": int(signal.end_timestamp_ms or signal.timestamp_ms),
        "evidence_mode": "image_asr_face_v1",
        "scene_mode": scene["scene_mode"],
        "candidate_person_ids": person_ids,
        "candidate_person_count": len(person_ids),
        "face_observation_count": int(scene["face_observation_count"]),
        "unbound_face_count": int(scene["unbound_face_count"]),
        "asr_text_length": len(str(signal.text or "").strip()),
        "audio_included": False,
    }


def _emit_submission(
    observer: TraceObserver,
    signal: AsrSignal,
    *,
    frames: Sequence[VisualFrameInput],
    scene: dict[str, Any],
) -> None:
    emit_event(
        "memory",
        "person_identity_submission_received",
        {
            **_event_context(signal, scene=scene),
            "frame_count": len(frames),
            "image_count": sum(
                1 for frame in frames if str(frame.image_data_url or "").strip()
            ),
        },
        observer=observer,
    )


def _emit_skip(
    observer: TraceObserver,
    signal: AsrSignal,
    *,
    reason: str,
    person_id: str = "",
    scene: dict[str, Any] | None = None,
) -> None:
    context = (
        _event_context(signal, scene=scene)
        if scene is not None
        else {
            "session_id": signal.session_id,
            "start_ms": int(signal.start_timestamp_ms or signal.timestamp_ms),
            "end_ms": int(signal.end_timestamp_ms or signal.timestamp_ms),
        }
    )
    emit_event(
        "memory",
        "person_identity_skipped",
        {
            **context,
            "reason": reason,
            "person_id": person_id,
        },
        observer=observer,
    )
