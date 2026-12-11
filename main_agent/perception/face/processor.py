# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from main_agent.perception.frame import ImageFrameRef
from providers.vision import FaceIdentityClient, FaceIdentityStreamClient
from providers.vision.face_identity_stream import FACE_RESULT_TIMEOUT_SEC
from utils.observer import NoOpTraceObserver, TraceObserver, emit_event

logger = logging.getLogger(__name__)


class _DisabledFaceClient:
    """Stand-in used when no FaceIdentity service is configured.

    Every offered frame completes at once as ``unavailable`` through the same
    callback the stream client uses, so the rest of the frame pipeline is
    unchanged and nothing dials a service that is not there.
    """

    def __init__(self) -> None:
        self._on_result: Any | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    def set_result_callback(self, callback: Any | None) -> None:
        self._on_result = callback

    def offer_frame(self, image: bytes, *, session_id: str, source_ts: int, context: Any = None) -> int:
        callback = self._on_result
        if callback is not None and context is not None:
            task = asyncio.get_running_loop().create_task(self._complete(callback, int(source_ts), context))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return 0

    async def _complete(self, callback: Any, source_ts: int, context: Any) -> None:
        result = callback({
            "type": "face_result", "frame_id": 0, "source_ts": source_ts, "faces": [],
            "face_status": "unavailable", "annotation_age_ms": 0,
            "error_type": "FaceIdentityDisabled", "error": "FaceIdentity is not enabled",
        }, context)
        if asyncio.iscoroutine(result):
            await result

    async def close(self) -> None:
        for task in tuple(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)


def _default_client(on_result: Any) -> Any:
    from config import face_identity_enabled

    if not face_identity_enabled():
        logger.info("FaceIdentity is not enabled; frames continue without face annotations")
        return _DisabledFaceClient()
    return FaceIdentityStreamClient(on_result=on_result)


class FaceProcessor:
    """Sample frames, resolve faces, and retain only lightweight annotations."""

    def __init__(
        self,
        *,
        client: FaceIdentityClient | FaceIdentityStreamClient | None = None,
        observer: TraceObserver | None = None,
        on_overlay_callback: Any | None = None,
        on_completion_callback: Any | None = None,
    ) -> None:
        self._client = client or _default_client(self._accept_stream_result)
        self._observer = observer or NoOpTraceObserver()
        self._on_overlay_callback = on_overlay_callback
        self._on_completion_callback = on_completion_callback
        self._pending: asyncio.Task[None] | None = None
        self._offer_tasks: set[asyncio.Task[None]] = set()
        self._encoding_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-input")
        self._pending_overlay: dict[str, Any] | None = None
        self._overlay_task: asyncio.Task[None] | None = None
        self._closed = False
        self._status_by_session: dict[str, dict[str, Any]] = {}
        set_result_callback = getattr(self._client, "set_result_callback", None)
        if callable(set_result_callback):
            set_result_callback(self._accept_stream_result)

    def set_overlay_callback(self, callback: Any | None) -> None:
        self._on_overlay_callback = callback

    def set_completion_callback(self, callback: Any | None) -> None:
        self._on_completion_callback = callback

    def schedule(self, frame: ImageFrameRef) -> asyncio.Task[None] | None:
        if self._closed:
            return None
        frame.metadata["_visual_face_offered_at"] = time.perf_counter()
        if callable(getattr(self._client, "offer_frame", None)):
            task = asyncio.create_task(
                self._offer_stream_frame(frame),
                name=f"face-stream-offer-{frame.timestamp_ms}",
            )
            self._offer_tasks.add(task)
            task.add_done_callback(self._offer_tasks.discard)
            return task
        if self._pending is not None and not self._pending.done():
            emit_event(
                "perception",
                "face_detect_skip",
                {
                    "session_id": frame.session_id,
                    "source_ts": frame.timestamp_ms,
                    "reason": "pending_task",
                },
                observer=self._observer,
            )
            return None
        self._pending = asyncio.create_task(
            self._detect(frame),
            name=f"face-detect-{frame.timestamp_ms}",
        )
        return self._pending

    async def close(self) -> None:
        self._closed = True
        self._pending_overlay = None
        if self._overlay_task is not None:
            self._overlay_task.cancel()
            await asyncio.gather(self._overlay_task, return_exceptions=True)
        for task in tuple(self._offer_tasks):
            task.cancel()
        if self._offer_tasks:
            await asyncio.gather(*tuple(self._offer_tasks), return_exceptions=True)
        self._offer_tasks.clear()
        if self._pending is not None and not self._pending.done():
            self._pending.cancel()
            await asyncio.gather(self._pending, return_exceptions=True)
        await self._client.close()
        self._encoding_executor.shutdown(wait=False, cancel_futures=True)

    async def drain(self) -> None:
        """Wait for locally scheduled face work without closing the client."""

        while True:
            tasks = tuple(
                task for task in self._offer_tasks if not task.done()
            )
            if self._pending is not None and not self._pending.done():
                tasks = (*tasks, self._pending)
            if not tasks:
                return
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _offer_stream_frame(self, frame: ImageFrameRef) -> None:
        remaining = FACE_RESULT_TIMEOUT_SEC - (time.perf_counter() - frame.metadata["_visual_face_offered_at"])
        try:
            async with asyncio.timeout(max(0, remaining)):
                jpeg = await asyncio.get_running_loop().run_in_executor(self._encoding_executor, frame.prepare_visual)
        except TimeoutError:
            await self._emit_completion(frame, {"source_ts": frame.timestamp_ms,
                "face_status": "unavailable", "faces": [], "error_type": "TimeoutError"})
            return
        if not jpeg:
            await self._emit_completion(frame, {"source_ts": frame.timestamp_ms,
                "face_status": "unavailable", "faces": []})
            return
        offer_frame = getattr(self._client, "offer_frame")
        offer_frame(
            jpeg,
            session_id=frame.session_id,
            source_ts=frame.timestamp_ms,
            context=frame,
        )

    async def _accept_stream_result(
        self,
        result: dict[str, Any],
        context: Any,
    ) -> None:
        if self._closed or not isinstance(context, ImageFrameRef):
            return
        received_at = float(result.get("_client_received_at") or time.perf_counter())
        offered_at = float(context.metadata.get("_visual_face_offered_at") or received_at)
        if (result.get("face_status") != "unavailable"
                and received_at - offered_at > FACE_RESULT_TIMEOUT_SEC):
            await self._emit_completion(context, {"source_ts": context.timestamp_ms,
                "face_status": "unavailable", "faces": [], "error_type": "TimeoutError"})
            return
        if int(result.get("source_ts", context.timestamp_ms)) != context.timestamp_ms:
            return
        timings = result.get("timings") or {}
        latency_ms = timings.get("client_elapsed_ms", timings.get("total_ms"))
        await self._deliver_result(
            context,
            result,
            jpeg_len=len(context.jpeg_bytes()),
            latency_ms=(
                round(float(latency_ms))
                if isinstance(latency_ms, (int, float))
                else None
            ),
        )

    async def _detect(self, frame: ImageFrameRef) -> None:
        started_at = time.perf_counter()
        try:
            remaining = FACE_RESULT_TIMEOUT_SEC - (started_at - frame.metadata["_visual_face_offered_at"])
            async with asyncio.timeout(max(0, remaining)):
                jpeg = await asyncio.get_running_loop().run_in_executor(self._encoding_executor, frame.prepare_visual)
                if not jpeg:
                    return
                resolve_result = getattr(
                    self._client,
                    "resolve_frame_result",
                    None,
                )
                if callable(resolve_result):
                    result = await resolve_result(
                        frame.jpeg_data_url(),
                        session_id=frame.session_id,
                        source_ts=frame.timestamp_ms,
                        return_face_image=False,
                    )
                    faces = [
                        face
                        for face in result.get("faces") or []
                        if isinstance(face, dict)
                    ]
                    face_status = str(
                        result.get("face_status")
                        or ("fresh" if faces else "empty")
                    )
                    annotation_age_ms = int(
                        result.get("annotation_age_ms") or 0
                    )
                    timings = dict(result.get("timings") or {})
                else:
                    faces = await self._client.resolve_frame(
                        frame.jpeg_data_url(),
                        session_id=frame.session_id,
                        source_ts=frame.timestamp_ms,
                        return_face_image=False,
                    )
                    face_status = "fresh" if faces else "empty"
                    annotation_age_ms = 0
                    timings = {}
            await self._deliver_result(
                frame,
                {
                    "faces": faces,
                    "face_status": face_status,
                    "annotation_age_ms": annotation_age_ms,
                    "timings": timings,
                },
                jpeg_len=len(jpeg),
                latency_ms=round((time.perf_counter() - started_at) * 1000),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error_type = type(exc).__name__
            transition = self._record_face_status(
                session_id=frame.session_id,
                source_ts=frame.timestamp_ms,
                face_status="unavailable",
                reason=_face_error_category(error_type),
            )
            await self._emit_completion(
                frame,
                {
                    "session_id": frame.session_id,
                    "source_ts": frame.timestamp_ms,
                    "image_size": [],
                    "face_status": "unavailable",
                    "annotation_age_ms": 0,
                    "faces": [],
                    "error_type": error_type,
                    "error": str(exc)[:300],
                },
            )
            emit_event(
                "perception",
                "face_detect_error",
                {
                    "session_id": frame.session_id,
                    "source_ts": frame.timestamp_ms,
                    "face_status": "unavailable",
                    "error_category": _face_error_category(error_type),
                    "error_type": error_type,
                    "error": str(exc)[:300],
                    **transition,
                },
                observer=self._observer,
            )
            logger.exception("FaceIdentity detection failed")
        finally:
            self._pending = None

    async def _deliver_result(
        self,
        frame: ImageFrameRef,
        result: dict[str, Any],
        *,
        jpeg_len: int,
        latency_ms: int | None,
    ) -> None:
        faces = [
            face for face in result.get("faces") or [] if isinstance(face, dict)
        ]
        face_status = str(
            result.get("face_status") or ("fresh" if faces else "empty")
        )
        annotation_age_ms = int(result.get("annotation_age_ms") or 0)
        image_size = frame.image_size()
        annotation = {
            "session_id": frame.session_id,
            "source_ts": frame.timestamp_ms,
            "image_size": image_size,
            "face_status": face_status,
            "annotation_age_ms": annotation_age_ms,
            "faces": [_overlay_face(face) for face in faces],
            "timings": dict(result.get("timings") or {}),
            "latency_ms": latency_ms,
            "dropped_before_processing": int(
                result.get("dropped_before_processing") or 0
            ),
        }
        if face_status == "unavailable":
            annotation["error_type"] = str(
                result.get("error_type") or "FaceIdentityUnavailable"
            )
            annotation["error"] = str(result.get("error") or "")[:300]
        # Apply capture metadata before any slow UI or presence notification.
        await self._emit_completion(frame, annotation)
        self._pending_overlay = annotation
        if self._overlay_task is None or self._overlay_task.done():
            self._overlay_task = asyncio.create_task(self._emit_pending_overlays(), name="face-overlays")
        transition = self._record_face_status(
            session_id=frame.session_id,
            source_ts=frame.timestamp_ms,
            face_status=face_status,
            reason=(
                "face_identity_unavailable"
                if face_status == "unavailable"
                else "tracker_hold"
                if face_status == "tracked"
                else "detection_empty"
                if face_status == "empty"
                else "detection_fresh"
            ),
        )
        emit_event(
            "perception",
            "face_identity_resolve",
            {
                "session_id": frame.session_id,
                "source_ts": frame.timestamp_ms,
                "latency_ms": latency_ms,
                "image_size": image_size,
                "image_bytes": jpeg_len,
                "faces": len(faces),
                "face_count": len(faces),
                "track_ids": [
                    face.get("track_id")
                    for face in faces
                    if face.get("track_id") is not None
                ],
                "face_status": face_status,
                "annotation_age_ms": annotation_age_ms,
                "dropped_before_processing": int(
                    result.get("dropped_before_processing") or 0
                ),
                **transition,
            },
            observer=self._observer,
        )

    async def _emit_pending_overlays(self) -> None:
        while not self._closed and self._pending_overlay is not None:
            annotation, self._pending_overlay = self._pending_overlay, None
            try:
                await self._emit_overlay(annotation)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Face overlay notification failed")

    async def _emit_overlay(self, annotation: dict[str, Any]) -> None:
        callback = self._on_overlay_callback
        if callback is not None:
            try:
                result = callback(annotation)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.debug("face overlay callback failed", exc_info=True)
        self._observer.emit("perception", "face_overlay", annotation)

    async def _emit_completion(
        self,
        frame: ImageFrameRef,
        annotation: dict[str, Any],
    ) -> None:
        callback = self._on_completion_callback
        if callback is None:
            return
        try:
            result = callback(frame, annotation)
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            logger.debug("face completion callback failed", exc_info=True)

    def _record_face_status(
        self,
        *,
        session_id: str,
        source_ts: int,
        face_status: str,
        reason: str,
    ) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        state = self._status_by_session.setdefault(
            session_id,
            {
                "status": "",
                "unavailable_since_ms": 0,
                "consecutive_failures": 0,
            },
        )
        previous = str(state["status"])
        changed = previous != face_status
        if face_status == "unavailable":
            if previous != "unavailable":
                state["unavailable_since_ms"] = now_ms
                state["consecutive_failures"] = 0
            state["consecutive_failures"] += 1
        elif previous == "unavailable":
            emit_event(
                "perception",
                "face_status_recovered",
                {
                    "session_id": session_id,
                    "source_ts": source_ts,
                    "previous_face_status": previous,
                    "face_status": face_status,
                    "downtime_ms": max(
                        0,
                        now_ms - int(state["unavailable_since_ms"] or now_ms),
                    ),
                    "consecutive_failures": int(
                        state["consecutive_failures"]
                    ),
                },
                observer=self._observer,
            )
            state["unavailable_since_ms"] = 0
            state["consecutive_failures"] = 0
        if changed:
            emit_event(
                "perception",
                "face_status_changed",
                {
                    "session_id": session_id,
                    "source_ts": source_ts,
                    "previous_face_status": previous,
                    "face_status": face_status,
                    "reason": reason,
                },
                observer=self._observer,
            )
        state["status"] = face_status
        return {
            "previous_face_status": previous,
            "status_changed": changed,
            "consecutive_failures": int(state["consecutive_failures"]),
        }


def _overlay_face(face: dict[str, Any]) -> dict[str, Any]:
    bbox = face.get("bbox")
    return {
        "track_id": face.get("track_id"),
        "bbox": bbox if isinstance(bbox, list) else [],
        "person_id": str(face.get("person_id") or ""),
        "track_generation": str(face.get('track_generation') or ''),
        "identity_revision": int(face.get("identity_revision") or 0),
        "identity_store_id": str(face.get("identity_store_id") or ""),
        "display_name": str(face.get("display_name") or ""),
        "identity_status": str(face.get("identity_status") or ""),
        "identity_reason": str(face.get("identity_reason") or ""),
        "identity_conflict_with_track_id": face.get("identity_conflict_with_track_id"),
        "identity_misses": int(face.get("identity_misses") or 0),
        "identity_evidence_age_ms": face.get("identity_evidence_age_ms"),
        "confidence": face.get("confidence"),
        "quality_score": face.get("quality_score") or face.get("best_face_quality_score"),
        "detection_score": face.get("detection_score"),
        "face_status": str(face.get("face_status") or "fresh"),
        "annotation_age_ms": int(face.get("annotation_age_ms") or 0),
    }


def _face_error_category(error_type: str) -> str:
    lowered = error_type.lower()
    if "timeout" in lowered:
        return "timeout"
    if "connect" in lowered or "network" in lowered:
        return "connection"
    if "http" in lowered:
        return "http"
    return "service"
