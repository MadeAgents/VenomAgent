# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Explicit raw/annotated image selection shared by visual consumers."""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any, Literal
from weakref import WeakKeyDictionary, ref

import cv2
import numpy as np

from main_agent.contracts import VisualFaceInput


IDENTITY_ANNOTATION_VERSION = 3
ImageVariant = Literal["raw", "annotated"]
ImageResolution = Literal["resized", "original"]
_RENDER_CACHE_LIMIT = 32 * 1024 * 1024
_render_cache: OrderedDict[tuple, FrameImage] = OrderedDict()
_render_cache_bytes = 0
_render_cache_lock = threading.Lock()
_render_inflight: dict[tuple, Future] = {}
_render_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="visual-render")
_render_limits: WeakKeyDictionary = WeakKeyDictionary()
_prepared_images: ContextVar[dict | None] = ContextVar("prepared_visual_images", default=None)


@dataclass(frozen=True)
class FrameImage:
    url: str
    uuid: str
    variant: ImageVariant


def frame_image(
    frame: Any, *, variant: ImageVariant, resolution: ImageResolution = "resized",
) -> FrameImage:
    """Select an image without substituting annotated pixels for raw evidence.

    Live frames carry names with explicit uncertainty for candidates. Older
    frames are rendered once per immutable image/face snapshot in a bounded
    compatibility cache. Subject lookup results never alter image pixels.
    """
    if variant not in {"raw", "annotated"}:
        raise ValueError(f"Unknown frame image variant: {variant}")
    if resolution not in {"resized", "original"}:
        raise ValueError(f"Unknown frame image resolution: {resolution}")
    raw = str(_value(frame, "image_data_url") or "").strip()
    if _value(frame, "original_size"):
        return _capture_image(frame, raw, variant, resolution)
    if variant == "raw":
        uuid = str(_value(frame, "image_uuid") or "") if raw else ""
        return FrameImage(raw, uuid or _image_uuid(raw), variant)
    if (_value(frame, "annotation_version") or 0) >= 2:
        annotated = str(_value(frame, "annotated_image_data_url") or "").strip()
        url = annotated or raw
        uuid = str(_value(frame, "annotated_image_uuid" if annotated else "image_uuid") or "") if url else ""
        return FrameImage(url, uuid or _image_uuid(url), variant)
    faces = [
        face.model_dump(mode="json") if isinstance(face, VisualFaceInput) else face
        for face in (_value(frame, "faces") or ())
    ]
    url = _legacy_annotation(raw, json.dumps(faces, sort_keys=True))
    return FrameImage(url, _image_uuid(url), variant)


async def prepare_frame_images(frames: Any, *, resolution: ImageResolution = "resized") -> None:
    """Prepare and pin images for this context's synchronous formatting."""
    captures = tuple(frame for frame in frames if frame is not None and _value(frame, "original_size"))
    if not captures:
        _prepared_images.set(None)
        return
    def prepare() -> dict:
        prepared = {}
        for frame in captures:
            raw = str(_value(frame, "image_data_url") or "").strip()
            for variant in ("raw", "annotated"):
                key = _capture_key(frame, raw, variant, resolution)
                if key not in prepared:
                    prepared[key] = frame_image(frame, variant=variant, resolution=resolution)
        return prepared
    _prepared_images.set(await _render_off_loop(prepare))


async def frame_image_async(
    frame: Any, *, variant: ImageVariant, resolution: ImageResolution = "resized",
) -> FrameImage:
    return await _render_off_loop(partial(frame_image, frame, variant=variant, resolution=resolution))


async def _render_off_loop(render):
    loop = asyncio.get_running_loop()
    limit_ref = _render_limits.get(loop)
    limit = limit_ref() if limit_ref is not None else None
    if limit is None:
        limit = asyncio.Semaphore(2)
        _render_limits[loop] = ref(limit)
    # Apply backpressure before executor submission; its work queue stays bounded.
    await limit.acquire()
    try:
        future = loop.run_in_executor(_render_executor, render)
    except BaseException:
        limit.release()
        raise
    def finished(result):
        limit.release()
        if not result.cancelled():
            result.exception()
    future.add_done_callback(finished)
    # Cancellation must not free a slot while its thread is still rendering.
    return await asyncio.shield(future)


def _capture_key(frame: Any, raw: str, variant: ImageVariant, resolution: ImageResolution) -> tuple:
    raw_uuid = str(_value(frame, "image_uuid") or "") or _image_uuid(raw)
    faces = [face.model_dump(mode="json") if isinstance(face, VisualFaceInput) else face
             for face in (_value(frame, "faces") or ())] if variant == "annotated" else []
    original = tuple(_value(frame, "original_size") or ())
    target = original if resolution == "original" else tuple(_value(frame, "resized_size") or original)
    quality = 90 if resolution == "original" else int(_value(frame, "jpeg_quality") or 85)
    return (raw_uuid, _value(frame, "annotation_version"), original, target, resolution,
            json.dumps(faces, sort_keys=True), quality)


def _capture_image(frame: Any, raw: str, variant: ImageVariant, resolution: ImageResolution) -> FrameImage:
    key = _capture_key(frame, raw, variant, resolution)
    raw_uuid, _, original, target, _, faces_json, quality = key
    if target == original and faces_json == "[]":
        return FrameImage(raw, raw_uuid, variant)
    prepared = _prepared_images.get()
    if prepared is not None and key in prepared:
        result = prepared[key]
        return FrameImage(result.url, result.uuid, variant)
    with _render_cache_lock:
        cached = _render_cache.get(key)
        if cached is not None:
            _render_cache.move_to_end(key)
            return FrameImage(cached.url, cached.uuid, variant)
        pending = _render_inflight.get(key)
        owner = pending is None
        if owner:
            pending = _render_inflight[key] = Future()
    if not owner:
        result = pending.result()
        return FrameImage(result.url, result.uuid, variant)
    try:
        result = _render_capture(raw, raw_uuid, original, target, faces_json, resolution, quality, variant)
        global _render_cache_bytes
        if result.url and len(result.url) <= _RENDER_CACHE_LIMIT:
            with _render_cache_lock:
                _render_cache[key] = result
                _render_cache_bytes += len(result.url)
                while _render_cache_bytes > _RENDER_CACHE_LIMIT:
                    _, old = _render_cache.popitem(last=False)
                    _render_cache_bytes -= len(old.url)
        pending.set_result(result)
        return result
    except BaseException as exc:
        pending.set_exception(exc)
        raise
    finally:
        with _render_cache_lock:
            _render_inflight.pop(key, None)


def _render_capture(raw, raw_uuid, original, target, faces_json, resolution, quality, variant) -> FrameImage:
    if not raw.startswith("data:image/jpeg;base64,"):
        return FrameImage(raw, raw_uuid, variant)
    from main_agent.perception.packager import _jpeg_data_url, _render_annotations
    try:
        pixels = cv2.imdecode(np.frombuffer(base64.b64decode(raw.partition(",")[2], validate=True),
                                          dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or (pixels.shape[1], pixels.shape[0]) != original:
            return FrameImage("", "", variant)
        if target != original:
            pixels = cv2.resize(pixels, target, interpolation=cv2.INTER_AREA)
    except (ValueError, TypeError, OverflowError, binascii.Error, cv2.error):
        return FrameImage("", "", variant)
    try:
        scaled_faces = [VisualFaceInput.model_validate(face) for face in json.loads(faces_json)]
        if resolution == "original":
            scaled_faces = [face.model_copy(update={"bbox": list(face.original_bbox)}) for face in scaled_faces]
        url = (_render_annotations(pixels, scaled_faces, quality=quality, confirmed_only=True,
                                   include_candidates=True, include_unknown=True, name_only=True)
               if scaled_faces else _jpeg_data_url(pixels, quality=quality))
    except (ValueError, TypeError, OverflowError, binascii.Error, cv2.error):
        url = _jpeg_data_url(pixels, quality=quality)
    return FrameImage(url, _image_uuid(url), variant)


@lru_cache(maxsize=128)
def _legacy_annotation(raw: str, faces_json: str) -> str:
    if not raw.startswith("data:image/jpeg;base64,"):
        return raw
    faces = json.loads(faces_json)
    if not faces:
        return raw
    from main_agent.perception.packager import render_annotated_frame

    try:
        image = cv2.imdecode(
            np.frombuffer(base64.b64decode(raw.partition(",")[2], validate=True), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            return raw
        return render_annotated_frame(
            image, [VisualFaceInput.model_validate(face) for face in faces],
            original_resolution=True, confirmed_only=True, name_only=True,
            include_candidates=True,
        )
    except (ValueError, TypeError, binascii.Error, cv2.error):
        return raw


def _image_uuid(url: str) -> str:
    return "sha256:" + hashlib.sha256(url.encode("ascii", errors="ignore")).hexdigest() if url else ""


def _value(item: Any, key: str) -> Any:
    return item.get(key) if isinstance(item, dict) else getattr(item, key, None)
