# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from main_agent.contracts import VisualFaceInput, VisualFrameInput
from main_agent.perception.config import BrainImageConfig
from main_agent.perception.frame import ImageFrameRef
from main_agent.perception.visual_images import IDENTITY_ANNOTATION_VERSION
from utils.media_encoding import numpy_to_base64_jpeg


def build_visual_frame(
    frame: ImageFrameRef,
    *,
    annotation: dict[str, Any] | None = None,
    image_config: BrainImageConfig | None = None,
) -> VisualFrameInput | None:
    jpeg = frame.jpeg_bytes()
    if not jpeg:
        return None
    config = image_config or BrainImageConfig()
    original_size = frame.image_size()
    if len(original_size) != 2:
        return None
    resized_size = _limited_image_size(*original_size, config)
    image_data_url = frame.jpeg_data_url()
    source_faces = _visual_faces(
        annotation.get("faces") if isinstance(annotation, dict) else []
    )
    scale_x = resized_size[0] / original_size[0]
    scale_y = resized_size[1] / original_size[1]
    faces = [face.model_copy(update={
        "original_bbox": list(face.bbox),
        "bbox": [value * (scale_x if index % 2 == 0 else scale_y)
                 for index, value in enumerate(face.bbox)],
    }) for face in source_faces]
    return VisualFrameInput(
        source_ts=frame.timestamp_ms,
        offset_ms=0,
        image_data_url=image_data_url,
        image_uuid=frame.image_uuid(),
        annotation_version=IDENTITY_ANNOTATION_VERSION,
        original_size=original_size,
        resized_size=list(resized_size),
        jpeg_quality=config.jpeg_quality,
        face_status=str(
            annotation.get("face_status") or ("fresh" if faces else "empty")
        ) if isinstance(annotation, dict) else "empty",
        annotation_age_ms=int(
            annotation.get("annotation_age_ms") or 0
        ) if isinstance(annotation, dict) else 0,
        faces=faces,
    )


def render_annotated_frame(
    image: np.ndarray,
    faces: list[VisualFaceInput],
    *,
    image_config: BrainImageConfig | None = None,
    original_resolution: bool = False,
    subject_ids: Mapping[str, str] | None = None,
    confirmed_only: bool = False,
    include_candidates: bool = False,
    name_only: bool = False,
) -> str:
    config = image_config or BrainImageConfig()
    brain_image = image if original_resolution else _limit_image_size(image, config)
    scaled_faces = _scale_faces_for_image(faces, image, brain_image)
    return _render_annotations(
        brain_image, scaled_faces, quality=90 if original_resolution else config.jpeg_quality,
        subject_ids=subject_ids, confirmed_only=confirmed_only,
        include_candidates=include_candidates, name_only=name_only,
    )


def _render_annotations(
    image: np.ndarray, faces: list[VisualFaceInput], *, quality: int,
    subject_ids: Mapping[str, str] | None = None, confirmed_only: bool = False,
    include_candidates: bool = False, name_only: bool = False,
    include_unknown: bool = False,
) -> str:
    """Draw only after pixels and boxes have reached their final resolution."""
    canvas = image.copy()
    allowed_statuses = {"confirmed"}
    if include_candidates and subject_ids is None:
        allowed_statuses.add("candidate")
    if include_unknown:
        allowed_statuses.add("unknown")
    for face in faces:
        if subject_ids is not None or confirmed_only:
            if (
                face.identity_status not in allowed_statuses
                or face.face_status != "fresh"
                or face.annotation_age_ms != 0
            ):
                continue
            if subject_ids is not None:
                face_key = f"face:{face.identity_store_id}:{face.person_id}"
                if not subject_ids.get(face_key):
                    continue
        bbox = [float(value) for value in (face.bbox or [])[:4]]
        if len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(round(value)) for value in bbox]
        height, width = canvas.shape[:2]
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        color = _status_color(face.identity_status)
        label = ("未知" if include_unknown and face.identity_status == "unknown"
                 else _face_label(face, subject_ids=subject_ids, name_only=name_only))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        if label:
            _draw_label(canvas, label, x1, y1, color)
    return _jpeg_data_url(canvas, quality=quality)


def _limit_image_size(
    image: np.ndarray,
    config: BrainImageConfig,
) -> np.ndarray:
    height, width = image.shape[:2]
    target = _limited_image_size(width, height, config)
    if target == (width, height):
        return image
    return cv2.resize(image, target, interpolation=cv2.INTER_AREA)


def _limited_image_size(width: int, height: int, config: BrainImageConfig) -> tuple[int, int]:
    max_width, max_height = config.max_width, config.max_height
    # Match landscape bounds to portrait frames without changing aspect ratio.
    if height > width and max_width > max_height:
        max_width, max_height = max_height, max_width
    scale = min(
        1.0,
        max_width / max(1, width),
        max_height / max(1, height),
    )
    if scale >= 1.0:
        return width, height
    return (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )


def _jpeg_data_url(image: np.ndarray, *, quality: int) -> str:
    encoded = numpy_to_base64_jpeg(image, quality=quality)
    return f"data:image/jpeg;base64,{encoded}" if encoded else ""


def _scale_faces_for_image(
    faces: list[VisualFaceInput],
    source: np.ndarray | None,
    target: np.ndarray | None,
) -> list[VisualFaceInput]:
    if source is None or target is None or source.shape[:2] == target.shape[:2]:
        return faces
    source_height, source_width = source.shape[:2]
    target_height, target_width = target.shape[:2]
    scale_x = target_width / max(1, source_width)
    scale_y = target_height / max(1, source_height)
    return [
        face.model_copy(update={
            "bbox": [
                value * (scale_x if index % 2 == 0 else scale_y)
                for index, value in enumerate(face.bbox)
            ]
        })
        for face in faces
    ]


def _visual_faces(value: Any) -> list[VisualFaceInput]:
    if not isinstance(value, list):
        return []
    return [
        VisualFaceInput(
            bbox=_bbox(item.get("bbox")),
            person_id=str(item.get("person_id") or ""),
            display_name=str(item.get("display_name") or ""),
            track_generation=str(item.get('track_generation') or ''),
            identity_revision=int(item.get('identity_revision') or 0),
            identity_store_id=str(item.get('identity_store_id') or ''),
            track_id=_optional_int(item.get("track_id")),
            identity_status=str(item.get("identity_status") or ""),
            identity_reason=str(item.get("identity_reason") or ""),
            confidence=_optional_float(item.get("confidence")),
            quality_score=_optional_float(item.get("quality_score")),
            detection_score=_optional_float(item.get("detection_score")),
            face_status=str(item.get("face_status") or "fresh"),
            annotation_age_ms=max(
                0,
                int(item.get("annotation_age_ms") or 0),
            ),
        )
        for item in value
        if isinstance(item, dict)
        and str(item.get("face_status") or "fresh") != "tracked"
    ]


def _draw_label(
    canvas: np.ndarray,
    label: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    if any(ord(char) > 127 for char in label):
        font = _annotation_font()
        if font is not None:
            _draw_unicode_label(canvas, label, x, y, color, font)
            return
    font, scale, thickness, padding = cv2.FONT_HERSHEY_SIMPLEX, 0.24, 1, 1
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
    height, width = canvas.shape[:2]
    label_x = max(0, min(x, width - text_width - padding * 2))
    label_y = y - text_height - baseline - padding * 2
    if label_y < 0:
        label_y = min(height - text_height - baseline - padding * 2, y + padding)
    cv2.rectangle(
        canvas,
        (label_x, max(0, label_y)),
        (
            min(width - 1, label_x + text_width + padding * 2),
            min(height - 1, label_y + text_height + baseline + padding * 2),
        ),
        color,
        -1,
    )
    cv2.putText(
        canvas,
        label,
        (label_x + padding, min(height - 1, label_y + padding + text_height)),
        font,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def _face_label(
    face: VisualFaceInput, *, subject_ids: Mapping[str, str] | None = None,
    name_only: bool = False,
) -> str:
    person_id = str(face.person_id or "").strip()
    name = _renderable_face_name(face.display_name, person_id)
    if subject_ids is not None:
        face_key = f"face:{face.identity_store_id}:{person_id}"
        subject_id = str(subject_ids.get(face_key) or "")
        if face.identity_status == "confirmed" and subject_id:
            return name
        return ""
    if face.identity_status == "candidate":
        return f"{name}（待确认）" if name else "待确认"
    if name_only:
        return name
    if name and person_id:
        return f"{name}|{person_id}"
    if name or person_id:
        return name or person_id
    return f"track {face.track_id}" if face.track_id is not None else "unknown"


def _renderable_face_name(value: str, person_id: str) -> str:
    name = str(value or "").strip()
    normalized = name.casefold()
    placeholders = {
        "",
        "visitor",
        "unknown",
        "访客",
        "陌生人",
        "待确认",
        person_id.casefold(),
        f"visitor {person_id}".casefold(),
        f"unknown {person_id}".casefold(),
    }
    return "" if normalized in placeholders else name


@lru_cache(maxsize=1)
def _annotation_font() -> ImageFont.FreeTypeFont | None:
    candidates = [
        os.environ.get("FACE_ANNOTATION_FONT", ""),
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for value in candidates:
        path = Path(value) if value else None
        if path is None or not path.is_file():
            continue
        try:
            return ImageFont.truetype(str(path), 8)
        except OSError:
            continue
    return None


def _draw_unicode_label(
    canvas: np.ndarray,
    label: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font: ImageFont.FreeTypeFont,
) -> None:
    padding = 1
    left, top, right, bottom = font.getbbox(label)
    text_width = max(1, right - left)
    text_height = max(1, bottom - top)
    patch_width = text_width + padding * 2
    patch_height = text_height + padding * 2
    height, width = canvas.shape[:2]
    label_x = max(0, min(x, max(0, width - patch_width)))
    label_y = y - patch_height
    if label_y < 0:
        label_y = min(max(0, height - patch_height), y + padding)

    rgb_color = (int(color[2]), int(color[1]), int(color[0]))
    patch = Image.new("RGB", (patch_width, patch_height), rgb_color)
    draw = ImageDraw.Draw(patch)
    draw.text(
        (padding - left, padding - top),
        label,
        font=font,
        fill=(0, 0, 0),
    )
    visible_width = min(patch_width, width - label_x)
    visible_height = min(patch_height, height - label_y)
    if visible_width <= 0 or visible_height <= 0:
        return
    patch_bgr = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)
    canvas[
        label_y : label_y + visible_height,
        label_x : label_x + visible_width,
    ] = patch_bgr[:visible_height, :visible_width]


def _status_color(status: str) -> tuple[int, int, int]:
    return {
        "confirmed": (80, 220, 120),
        "candidate": (255, 170, 70),
        "conflict": (220, 60, 60),
        "error": (140, 140, 140),
    }.get(str(status or "").lower(), (80, 210, 255))


def _bbox(value: Any) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return []
    try:
        box = [float(item or 0.0) for item in value[:4]]
    except (TypeError, ValueError, OverflowError):
        return []
    return box if all(math.isfinite(item) for item in box) else []


def _optional_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
