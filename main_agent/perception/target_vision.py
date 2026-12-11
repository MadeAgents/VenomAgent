# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Device-independent current-frame target visibility and image comparison."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import time
from typing import Any

VISION_MAX_TOKENS = 256
VISION_MIN_CONFIDENCE = 0.55
VISION_SUSPECT_CONFIDENCE = 0.30
VISION_TIMEOUT_SEC = 12.0
# 局部裁剪复核暂时停用；保留下面的实现，便于需要时单独恢复。
CROP_REFINEMENT_ENABLED = False
# water-ui 1080P is 1920x1080; only this skill's VL uses that long edge.
# Brain still packages frames at perception BrainImageConfig (640x480).
JPEG_MAX_EDGE = 1920
FRAME_STATIC_MAX_DELTA = 0.045
REFINE_PAD = 0.18
REFINE_MIN_PAD = 0.04
REFINE_MAX_CROP_AREA = 0.88
REFINE_MIN_SEC = 1.4
QWEN_BBOX_SCALE = 1000.0
QWEN_BBOX_RULES = (
    "bbox 使用 Qwen3-VL grounding 统一相对坐标：[x1,y1,x2,y2]，整数 0 到 1000，"
    "不是像素，也不是 0-1。换算：pixel_x=x/1000*图片宽，pixel_y=y/1000*图片高。"
    "原点左上，x 向右、y 向下，x1<x2 且 y1<y2。"
)


async def target_visible(
    target: str,
    *,
    jpeg: bytes | None,
    llm_client: Any | None,
    timeout_sec: float | None = None,
    preserve_resolution: bool = False,
    image_observer: Any | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Return whether ``target`` is in the current frame, plus evidence."""

    if llm_client is None:
        return False, {"source": "unavailable"}
    if not jpeg:
        return False, {"source": "no_frame"}
    chat = getattr(llm_client, "chat", None)
    if not callable(chat):
        return False, {"source": "unavailable"}
    compact = jpeg if preserve_resolution else _jpeg_downscale(jpeg, JPEG_MAX_EDGE)
    if image_observer is not None:
        image_observer("main", compact)
    vision_timeout = VISION_TIMEOUT_SEC
    if timeout_sec is not None:
        vision_timeout = max(1.0, min(VISION_TIMEOUT_SEC, float(timeout_sec)))
    deadline = time.monotonic() + vision_timeout
    visible, evidence, box = await _vl_bbox_from_jpeg(
        compact,
        target,
        chat=chat,
        timeout_sec=vision_timeout,
        tight=False,
    )
    if not visible or box is None:
        return visible, evidence
    if not CROP_REFINEMENT_ENABLED:
        return visible, evidence
    remaining = deadline - time.monotonic()
    window = _padded_crop_window(box)
    if should_skip_crop_refine(window, remaining_sec=remaining):
        evidence["refine"] = "skipped"
        return visible, evidence
    crop = _jpeg_crop_window(compact, window)
    if not crop:
        evidence["refine"] = "skipped"
        return visible, evidence
    if image_observer is not None:
        image_observer("crop", crop)
    refine_visible, refine_evidence, local_box = await _vl_bbox_from_jpeg(
        crop,
        target,
        chat=chat,
        timeout_sec=max(1.0, deadline - time.monotonic()),
        tight=True,
    )
    if not refine_visible or local_box is None:
        evidence["refine"] = "kept_coarse"
        return visible, evidence
    mapped_box = parse_bbox(_map_local_box_to_frame(local_box, window))
    if mapped_box is None:
        evidence["refine"] = "map_rejected"
        return visible, evidence
    evidence = {
        **evidence,
        "confidence": refine_evidence.get("confidence", evidence.get("confidence")),
        "reason": str(refine_evidence.get("reason") or evidence.get("reason") or "")[:80],
        "clear": bool(evidence.get("clear")) or bool(refine_evidence.get("clear")),
        "bbox": list(mapped_box),
        "refine": "applied",
    }
    return True, evidence


async def _vl_bbox_from_jpeg(
    jpeg: bytes,
    target: str,
    *,
    chat: Any,
    timeout_sec: float,
    tight: bool,
) -> tuple[bool, dict[str, Any], tuple[float, float, float, float] | None]:
    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    if tight:
        user_text = (
            f"这是同一个目标“{target}”的局部裁剪图。"
            "只需要重新确定目标 bbox；原判断不构成姓名确认，不能补全缺失身份。"
            "框必须紧贴指定目标的可见边缘，不要把桌面、缝、相邻物体或背景框进去。"
        )
        tight_hint = (
            "这是从整图裁出的特写。只重新确定同一个目标的 bbox，"
            "不得凭原判断补全缺失的人物身份。"
        )
    else:
        user_text = (
            f"框出目标物体或人物“{target}”。"
            "画面里有多个符合描述的物体时，只框最完整的一个；人物身份不明确时不要猜选。"
        )
        tight_hint = ""
    messages = [
        {
            "role": "system",
            "content": (
                "你是机器人视觉定位器。只判断当前图片，不推测。"
                "按姓名或特定身份找人时，只采用对应人脸上的系统已确认身份标注；"
                "无姓名标注、标记待确认、标注冲突、同名或对应不明时不能认定为目标。"
                "工位、名牌、屏幕文字、相貌、衣着和目标名称本身不证明身份。"
                "已确认标注是其他人时不得替代目标；缺少身份依据时 visible=false，reason 写身份未确认，"
                "这不表示目标一定不在场。按外观或位置找人可依据可见特征定位，但不推断姓名。"
                "输出严格 JSON："
                '{"visible":true或false,"clear":true或false,'
                '"bbox":[x1,y1,x2,y2],"confidence":0到1,"reason":"短语"}。'
                f"{QWEN_BBOX_RULES}"
                f"{tight_hint}"
                "visible 表示目标出现在画面中，哪怕比较远、相对模糊。"
                "看不见时 visible 和 clear 都为 false，bbox 为 [0,0,0,0]。"
            ),
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    kwargs: dict[str, Any] = {
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": VISION_MAX_TOKENS,
    }
    try:
        parameters = inspect.signature(chat).parameters
        if "thinking" in parameters:
            kwargs["thinking"] = False
        response = await asyncio.wait_for(chat(**kwargs), timeout=max(1.0, float(timeout_sec)))
    except Exception as exc:
        return False, {"source": "vl_error", "error": str(exc)[:160]}, None
    text = str(getattr(response, "text", "") or "").strip()
    payload = json_object(text)
    if not payload:
        return False, {"source": "vl_unparsed", "raw_text": text[:200]}, None
    box = parse_bbox(payload.get("bbox"))
    confidence = parse_confidence(payload.get("confidence"))
    visible = (
        strict_bool(payload.get("visible"))
        and confidence >= VISION_MIN_CONFIDENCE
        and box is not None
    )
    evidence = {
        "source": "vl",
        "visible": visible,
        "clear": visible and strict_bool(payload.get("clear")),
        "confidence": confidence,
        "reason": str(payload.get("reason") or "")[:80],
        "bbox": list(box) if box is not None else None,
    }
    if box is None and strict_bool(payload.get("visible")):
        evidence["bbox_rejected"] = True
    return visible, evidence, box if visible else None


def parse_confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def strict_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def json_object(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            payload = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return {}
    return payload if isinstance(payload, dict) else {}


def parse_bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        numbers = [float(item) for item in value[:4]]
    except (TypeError, ValueError):
        return None
    if any(item != item for item in numbers):
        return None
    peak = max(abs(item) for item in numbers)
    if peak <= 1.5:
        pass
    elif peak <= QWEN_BBOX_SCALE + 0.5:
        numbers = [item / QWEN_BBOX_SCALE for item in numbers]
    else:
        return None
    x1, x2 = sorted((numbers[0], numbers[2]))
    y1, y2 = sorted((numbers[1], numbers[3]))
    x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
    x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
    if (x2 - x1) <= 0.01 or (y2 - y1) <= 0.01:
        return None
    return x1, y1, x2, y2


def _padded_crop_window(
    box: tuple[float, float, float, float],
    pad: float = REFINE_PAD,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    width = max(0.01, x2 - x1)
    height = max(0.01, y2 - y1)
    pad_x = max(REFINE_MIN_PAD, width * pad)
    pad_y = max(REFINE_MIN_PAD, height * pad)
    return (
        max(0.0, x1 - pad_x),
        max(0.0, y1 - pad_y),
        min(1.0, x2 + pad_x),
        min(1.0, y2 + pad_y),
    )


def _map_local_box_to_frame(
    local: tuple[float, float, float, float],
    window: tuple[float, float, float, float],
) -> list[float]:
    wx1, wy1, wx2, wy2 = window
    span_x = wx2 - wx1
    span_y = wy2 - wy1
    return [
        wx1 + local[0] * span_x,
        wy1 + local[1] * span_y,
        wx1 + local[2] * span_x,
        wy1 + local[3] * span_y,
    ]


def _crop_window_area(window: tuple[float, float, float, float]) -> float:
    return max(0.0, window[2] - window[0]) * max(0.0, window[3] - window[1])


def should_skip_crop_refine(
    window: tuple[float, float, float, float],
    *,
    remaining_sec: float,
    max_crop_area: float = REFINE_MAX_CROP_AREA,
    min_sec: float = REFINE_MIN_SEC,
) -> bool:
    return remaining_sec < min_sec or _crop_window_area(window) >= max_crop_area


def _jpeg_crop_window(
    jpeg: bytes,
    window: tuple[float, float, float, float],
) -> bytes | None:
    try:
        import io
        from PIL import Image
    except Exception:
        return None
    try:
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        width, height = image.size
        if width <= 1 or height <= 0:
            return None
        x1, y1, x2, y2 = window
        left = max(0, min(width - 1, int(x1 * width)))
        top = max(0, min(height - 1, int(y1 * height)))
        right = max(left + 1, min(width, int(x2 * width)))
        bottom = max(top + 1, min(height, int(y2 * height)))
        if right - left < 8 or bottom - top < 8:
            return None
        cropped = image.crop((left, top, right, bottom))
        buffer = io.BytesIO()
        cropped.save(buffer, format="JPEG", quality=80)
        return buffer.getvalue()
    except Exception:
        return None


def frames_are_static(frames: list[bytes]) -> bool:
    if len(frames) < 2:
        return False
    if all(frame == frames[0] for frame in frames[1:]):
        return True
    signatures = [_frame_signature(frame) for frame in frames]
    if any(item is None or len(item) == 0 for item in signatures):
        return False
    first = signatures[0]
    if first is None:
        return False
    total = 0.0
    count = 0
    for other in signatures[1:]:
        if other is None or len(other) != len(first):
            return False
        total += sum(abs(a - b) for a, b in zip(first, other, strict=False))
        count += len(first)
    if count <= 0:
        return False
    return (total / count) / 255.0 <= FRAME_STATIC_MAX_DELTA


def _frame_signature(jpeg: bytes) -> bytes | None:
    try:
        import io
        from PIL import Image
    except Exception:
        return None
    try:
        image = Image.open(io.BytesIO(jpeg)).convert("L").resize(
            (32, 32), Image.Resampling.BILINEAR
        )
        return image.tobytes()
    except Exception:
        return None


def _jpeg_downscale(jpeg: bytes, max_edge: int) -> bytes:
    try:
        import io
        from PIL import Image
    except Exception:
        return jpeg
    try:
        image = Image.open(io.BytesIO(jpeg))
        image = image.convert("RGB")
        width, height = image.size
        longest = max(width, height)
        if longest > max_edge:
            scale = max_edge / float(longest)
            image = image.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.BILINEAR,
            )
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=70)
        return buffer.getvalue()
    except Exception:
        return jpeg
