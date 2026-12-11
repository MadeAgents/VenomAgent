# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Current-frame target check. The tool itself judges the frame; it does not move."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from main_agent.contracts.search import SearchFrameError, SearchVisionProvider
from main_agent.perception.target_vision import frames_are_static, target_visible
from utils.observer import emit_event

from main_agent.tools.contracts import InvocationContext, ToolCall, ToolSpec

PHASE_LOOKING = "正在看当前画面"
PHASE_VISIBLE = "看到目标了"
PHASE_ABSENT = "当前画面没有目标"

_PIXEL_KEYS = frozenset(
    {
        "jpeg",
        "image",
        "image_bytes",
        "face_image",
        "image_data_url",
        "image_url",
        "data_url",
        "annotated_image_data_url",
        "thumbnail",
        "frames",
        "faces",
        "face_results",
    }
)

LOOK_TARGET_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "look_target",
        "description": (
            "在当前画面里找现场的人或物品：判断这一帧有没有指定目标，看见时给出 bbox。"
            "只回答“现在看不看得到”，不移动身体，也不把结果存进记忆。"
            "只在视角已经调整完、身体停稳之后调用。"
            "outcome=visible 且带有 bbox 只表示视觉定位成功，不能单独证明人物姓名；"
            "寻找指定身份须另核对系统已确认的人脸身份。not_visible 表示本帧未确认目标，"
            "可能是不可见或身份依据不足，不证明目标不在场；"
            "调用失败不是没找到。frame_changed 为 false 表示画面几乎没变，"
            "不能当作已经换了视角；此时 not_visible 与上次结论相同，不要连续再 look_target，"
            "先用当前身体已有的转向工具原地左右转动改变视角，禁止前后移动。目标不在画面中央时，"
            "只用原地转向对准，再调用一次确认。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "人或物品的名字或短描述。把“这个、那个”改写成具体对象。",
                },
                "target_kind": {
                    "type": "string",
                    "enum": ["person", "object"],
                    "description": "物品填 object，人填 person。",
                },
            },
            "required": ["target", "target_kind"],
            "additionalProperties": False,
        },
    },
}


class LookTarget:
    """Runtime state for the look_target tool."""

    def __init__(
        self,
        *,
        frame_provider: Callable[[], Any] | None = None,
        vision_provider: SearchVisionProvider | None = None,
        frame_wait_sec: float = 2.0,
        frame_max_age_sec: float = 1.0,
        recent_frame: Callable[[], tuple[bytes, float] | None] | None = None,
        recent_frame_max_age_sec: float = 15.0,
    ) -> None:
        self._frame_provider = frame_provider
        self._vision_provider = vision_provider
        self._frame_wait_sec = frame_wait_sec
        self._frame_max_age_sec = frame_max_age_sec
        self._recent_frame = recent_frame
        self._recent_frame_max_age_sec = recent_frame_max_age_sec
        self._llm_client: Any | None = None
        self._progress: Callable[[str], Any] | None = None
        self._busy = False
        self._previous_jpeg: bytes | None = None

    def bind(
        self,
        *,
        frame_provider: Callable[[], Any] | None = None,
        llm_client: Any | None = None,
        vision_provider: SearchVisionProvider | None = None,
        progress: Callable[[str], Any] | None = None,
        recent_frame: Callable[[], tuple[bytes, float] | None] | None = None,
    ) -> None:
        if frame_provider is not None:
            self._frame_provider = frame_provider
        if vision_provider is not None:
            self._vision_provider = vision_provider
        if llm_client is not None:
            self._llm_client = llm_client
        if progress is not None:
            self._progress = progress
        if recent_frame is not None:
            self._recent_frame = recent_frame

    async def judge(self, call: ToolCall, context: InvocationContext) -> dict[str, Any]:
        target = str(call.arguments.get("target") or "").strip()
        kind = str(call.arguments.get("target_kind") or "").strip()
        if not target:
            raise RuntimeError("target_required")
        if kind not in {"person", "object"}:
            raise RuntimeError("target_kind_required")
        if self._busy:
            raise RuntimeError("look_busy")
        self._busy = True
        status = "failed"
        error = ""
        details: dict[str, Any] = {"target": target, "target_kind": kind, "visible": False}
        try:
            self._note(PHASE_LOOKING)
            jpeg, frame_origin = await self._current_jpeg()
            details["frame"] = frame_origin
            frame_changed = True
            if jpeg and self._previous_jpeg is not None:
                frame_changed = not frames_are_static([self._previous_jpeg, jpeg])
            if jpeg:
                self._previous_jpeg = jpeg
            details["frame_changed"] = frame_changed
            visible, look = await target_visible(
                target,
                jpeg=jpeg,
                llm_client=self._llm_client,
                preserve_resolution=True,
            )
            details.update({
                "visible": bool(visible),
                "source": look.get("source"),
                "confidence": look.get("confidence"),
                "reason": look.get("reason") or "",
                "clear": bool(look.get("clear")),
                "bbox": look.get("bbox") if visible else None,
                "refine": look.get("refine"),
            })
            self._publish(call, context, jpeg, look)
            if look.get("source") != "vl":
                error = str(look.get("error") or look.get("source") or "vl_error")
                details["outcome"] = error
                raise RuntimeError(error)
            status = "completed"
            details["outcome"] = "visible" if visible else "not_visible"
            if not frame_changed and not visible:
                details["reason"] = (
                    str(details.get("reason") or "")
                    + "；本帧与上次查询画面几乎相同，重复 look_target 不会得到新结果——"
                    "先用转向或移动改变视角，再查询。"
                ).lstrip("；")
            self._note(PHASE_VISIBLE if visible else PHASE_ABSENT)
            return _public_details(details)
        except asyncio.CancelledError:
            status, error = "cancelled", "cancelled"
            raise
        except SearchFrameError as exc:
            error = str(exc) or "no_frame"
            details["outcome"] = error
            raise RuntimeError(error) from exc
        except RuntimeError:
            if not error:
                error = "look_failed"
            raise
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            details["outcome"] = "error"
            raise RuntimeError(error) from exc
        finally:
            self._busy = False
            emit_event("agent", "look_finished", {
                "call_id": call.id,
                "tool_name": call.name,
                "session_id": context.session_id,
                "target": target,
                "status": status,
                "error": error,
                "details": _public_details(details),
            })

    async def _current_jpeg(self) -> tuple[bytes | None, str]:
        recent = self._recent_frame
        if callable(recent):
            item = recent()
            if item is not None:
                jpeg, stamp = item
                if jpeg and time.perf_counter() - float(stamp) <= self._recent_frame_max_age_sec:
                    return bytes(jpeg), "reused"
        provider = self._vision_provider
        if provider is not None:
            frame = await provider.next_frame(
                after=provider.mark(),
                require_faces=False,
                timeout_sec=self._frame_wait_sec,
                max_age_sec=self._frame_max_age_sec,
                render_annotations=True,
            )
            blob = frame.jpeg or frame.raw_jpeg
            return (bytes(blob) if blob else None), "fresh"
        raw = self._frame_provider() if callable(self._frame_provider) else None
        if isinstance(raw, (bytes, bytearray, memoryview)) and raw:
            return bytes(raw), "fresh"
        if isinstance(raw, dict):
            blob = raw.get("jpeg") or raw.get("data")
            if isinstance(blob, (bytes, bytearray, memoryview)) and blob:
                return bytes(blob), "fresh"
        return None, "none"

    def _note(self, text: str) -> None:
        writer = self._progress
        if not callable(writer):
            return
        try:
            writer(str(text))
        except Exception:
            return

    def _publish(
        self,
        call: ToolCall,
        context: InvocationContext,
        jpeg: bytes | None,
        look: dict[str, Any],
    ) -> None:
        media_id = ""
        if jpeg:
            try:
                from utils.telemetry import get_monitor

                media_id = str(get_monitor().store_media_bytes(jpeg) or "")
            except Exception:
                pass
        emit_event("agent", "vl_overlay", {
            "call_id": call.id,
            "tool_name": call.name,
            "session_id": context.session_id,
            "target": str(call.arguments.get("target") or ""),
            "source": "look_target",
            "stage": "look",
            "media_id": media_id,
            "has_frame": bool(jpeg),
            "bbox": look.get("bbox"),
            "visible": bool(look.get("visible")),
            "confidence": look.get("confidence"),
            "reason": str(look.get("reason") or ""),
            "vision_source": str(look.get("source") or ""),
            "error": str(look.get("error") or ""),
        })


def look_target_tool(runtime: LookTarget) -> ToolSpec:
    async def look_target(call: ToolCall, context: InvocationContext) -> Any:
        return await runtime.judge(call, context)

    return ToolSpec(
        "look_target",
        LOOK_TARGET_SCHEMA,
        look_target,
        frozenset({"task"}),
        timeout_sec=20.0,
        effect="read",
    )


def _public_details(details: dict[str, Any]) -> dict[str, Any]:
    sanitized = _json_safe(details)
    return sanitized if isinstance(sanitized, dict) else {}


def _json_safe(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None
    if isinstance(value, dict):
        return {
            key: _json_safe(item)
            for key, item in value.items()
            if key not in _PIXEL_KEYS and not isinstance(item, (bytes, bytearray, memoryview))
        }
    if isinstance(value, list):
        return [
            _json_safe(item)
            for item in value
            if not isinstance(item, (bytes, bytearray, memoryview))
        ]
    if isinstance(value, str) and value.startswith(("data:image", "/9j/", "\xff\xd8")):
        return None
    return value
