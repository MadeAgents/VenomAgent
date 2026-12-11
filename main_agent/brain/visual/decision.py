# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Visual model inference and bounded, validated fact output."""
from __future__ import annotations

import asyncio
import time

from main_agent.perception.visual_images import frame_image_async
from main_agent.prompts import compose_system, visual_system

from .context import MAX_CONTEXT_CHARS

MAX_EVENT_CHARS = 96


class VisualDecisionEngine:
    def __init__(self, client):
        self.client = client
        self._functional_prompt = visual_system()

    @staticmethod
    async def image(sample, *, max_side=384):
        frame = dict(sample.image.value)
        width, height = frame.get("original_size") or frame.get("resized_size") or (384, 288)
        scale = min(1.0, max_side / max(width, height))
        frame.update(resized_size=[max(1, round(width * scale)), max(1, round(height * scale))], jpeg_quality=75)
        image = await frame_image_async(frame, variant="raw")
        if not image.url:
            raise ValueError("Visual event has no capture image")
        return {"type": "image_url", "image_url": {
            "url": image.url, "detail": "high" if max_side > 384 else "low"}}

    async def recognize(self, frames, focus, history=(), *, image, max_side=384,
                        historical=(), record=None, on_record=None, agent_prompt=""):
        started = time.perf_counter()
        if not frames:
            raise ValueError("Visual event has no buffered frames")
        frames = tuple(sorted({frame.image.id: frame for frame in frames}.values(),
                              key=lambda frame: frame.timestamp_ms))[-2:]
        current_ids = {frame.image.id for frame in frames}
        historical = tuple(sorted({frame.image.id: frame for frame in historical
            if frame.image.id not in current_ids}.values(), key=lambda frame: frame.timestamp_ms))[-2:]
        evidence = (*historical, *frames)
        images = await asyncio.gather(*(image(frame, max_side=max_side) for frame in evidence))
        image_prep_ms = (time.perf_counter() - started) * 1000
        context = focus[:MAX_CONTEXT_CHARS]
        now = time.monotonic()
        history_blocks = []
        for heading, items in (
            ("此前已报告事实（关注切换不清除物理事件历史）", history),
        ):
            if items:
                history_blocks.append(heading + "：\n" + "\n".join(
                    f"-{max(0, int(now - event.recorded_at))}s前：{event.text}" for event in items))
        history_text = "\n".join(history_blocks)
        manifest = {"session_id": frames[-1].session_id, "frames": [
            {"ref": frame.image.id, "timestamp_ms": frame.timestamp_ms,
             "source_id": str(frame.metadata.get("capture_source_id") or ""),
             "role": "history" if index < len(historical) else "current"}
            for index, frame in enumerate(evidence)]}
        content = [{"type": "text", "text": context or "观察有互动意义的显著事件"}]
        content.append({"type": "text", "text": (
            "历史是有界采样，不是连续录像。缺失历史、采样间隙或换镜头不能证明目标消失或新出现。"
            + ("\n本轮没有跨轮历史图片，不能据此判定再次出现。" if not historical else ""))})
        for info, pixels in zip(manifest["frames"], images, strict=True):
            content.extend([{"type": "text", "text": (
                f"{'历史证据' if info['role'] == 'history' else '当前采样'} "
                f"时间戳={info['timestamp_ms']}ms 镜头={info['source_id'] or 'default'} 引用={info['ref']}。")}, pixels])
        if history_text:
            content.append({"type": "text", "text": history_text})
        messages = [
            {"role": "system", "content": compose_system(self._functional_prompt, agent_prompt)},
            {"role": "user", "content": content},
        ]
        response, error = None, None
        model_started = time.perf_counter()
        try:
            response = await self.client.chat(messages, temperature=0, max_tokens=160, thinking=False)
        except BaseException as exc:
            error = exc
            raise
        finally:
            model_ms = (time.perf_counter() - model_started) * 1000
            metrics = {"image_prep_ms": round(image_prep_ms, 2), "model_ms": round(model_ms, 2),
                       "history_frame_refs": [frame.image.id for frame in historical]}
            if record is not None:
                metrics["call_id"] = record(messages=messages, response=response, duration_ms=model_ms,
                    manifest=manifest, error=error, model=getattr(self.client, "model", ""))
            if on_record is not None:
                on_record(metrics)
        raw_text = str(response.text or "").strip()
        text = ""
        event_name = "visual.scene_event"
        for prefix, topic in (("+intent ", "visual.user_intent"), ("+scene ", "visual.scene_event")):
            if raw_text.startswith(prefix):
                text, event_name = raw_text[len(prefix):].strip().rstrip("。"), topic
                break
        choices = getattr((response.raw or {}).get("response"), "choices", ())
        valid = (0 < len(text) <= MAX_EVENT_CHARS and "\n" not in text
                 and not text.startswith(("{", "[", "<", "`"))
                 and not (choices and choices[0].finish_reason == "length"))
        return {**metrics, "text": text if valid else "", "raw_text": raw_text, "event_name": event_name,
                "outcome": "event" if valid else "silent" if raw_text == "-" else "invalid",
                "latency_ms": (time.perf_counter() - started) * 1000,
                "context_chars": len(context) + len(history_text), "frame_count": len(evidence),
                "event_history_count": len(history), "usage": response.usage or {}}
