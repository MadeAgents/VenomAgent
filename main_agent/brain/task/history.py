# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bound task history without splitting native tool call/result exchanges."""
from __future__ import annotations

import json
import asyncio
import logging
from dataclasses import replace
from typing import Any

from providers.llm import LLMMessage
from main_agent.prompts import task_history_summary

logger = logging.getLogger(__name__)


async def summarize_history(
    llm: Any, *, task: str, state: str, previous: str,
    messages: list[LLMMessage], max_chars: int, timeout_sec: float,
) -> str:
    records = "\n".join(
        f"{message.role}: {clip(text_of(message), 6000)}" for message in messages
        if text_of(message)
    )
    records = clip(records, 24_000)
    records += f"\n[这批记录含 {len(image_urls(messages))} 张历史图片，按原顺序附在下方]"
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": task_history_summary(
            "user", task=task, state=state, previous=previous or "无",
            records=records, max_chars=max_chars,
        ),
    }]
    last_call = "无关联工具调用"
    for message in messages:
        if message.tool_calls:
            last_call = ", ".join(
                f"{call['function']['name']} ({call['id']})" for call in message.tool_calls
            )
        if not isinstance(message.content, list):
            continue
        pictures = [item for item in message.content if isinstance(item, dict) and item.get("type") == "image_url"]
        if pictures:
            content.append({
                "type": "text",
                "text": f"历史观察，前序工具：{last_call}\n{clip(text_of(message), 1000)}",
            })
            content.extend(pictures)
    async with asyncio.timeout(timeout_sec):
        response = await llm.chat(
            messages=[
                LLMMessage(role="system", content=task_history_summary("system", max_chars=max_chars)),
                LLMMessage(role="user", content=content),
            ],
            temperature=0.1, max_tokens=4096, thinking=False,
        )
    text = str(getattr(response, "text", "") or "").strip()
    if not text or getattr(response, "tool_calls", None):
        raise ValueError("Invalid task history summary response")
    return clip(text, max_chars)


def text_of(message: LLMMessage) -> str:
    content = message.content
    text = content if isinstance(content, str) else "\n".join(
        str(item.get("text", "")) for item in (content or ())
        if isinstance(item, dict) and item.get("type") == "text"
    )
    if message.tool_calls:
        text += "\n" + json.dumps(message.tool_calls, ensure_ascii=False)
    return text


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n[内容已节选，省略中间部分]\n"
    room = max(0, limit - len(marker))
    head = room * 2 // 3
    return text[:head] + marker + (text[-(room - head):] if room > head else "")


def limit_text(message: LLMMessage, limit: int) -> LLMMessage:
    if isinstance(message.content, str):
        return replace(message, content=clip(message.content, limit))
    # Only used for text-only memory and status panels, never image messages.
    return replace(message, content=[{"type": "text", "text": clip(text_of(message), limit)}])


def image_urls(messages: list[LLMMessage]) -> list[str]:
    return [
        item["image_url"]["url"]
        for message in messages if isinstance(message.content, list)
        for item in message.content
        if isinstance(item, dict) and item.get("type") == "image_url"
    ]


def compact(
    messages: list[LLMMessage], pinned: int, summary: str, *,
    max_turns: int, max_chars: int, max_images: int, summary_chars: int,
) -> tuple[list[LLMMessage], str, int]:
    prefix = messages[:pinned]
    # Each assistant call starts an indivisible exchange including its result
    # and following observations/supplements, up to the next assistant call.
    groups: list[list[LLMMessage]] = []
    for message in messages[pinned:]:
        if not groups or message.role == "assistant":
            groups.append([])
        groups[-1].append(message)
    removed = 0
    while groups:
        retained = prefix + [message for group in groups for message in group]
        if (len(groups) <= max_turns
                and sum(len(text_of(m)) for m in retained) <= max_chars
                and len(image_urls(retained)) <= max_images):
            break
        group = groups.pop(0)
        removed += 1
        # Extract evidence from actual messages, never infer image contents.
        record = "\n".join(
            f"{message.role}: {clip(text_of(message), 1000)}" for message in group
            if text_of(message)
        )
        pictures = len(image_urls(group))
        if pictures:
            record += f"\n[该轮 {pictures} 张历史图片已移除，视觉细节未被推断或保留]"
        entry = clip(record, min(2000, summary_chars))
        summary = "\n\n".join(part for part in (summary, entry) if part)
        if len(summary) > summary_chars:
            marker = "[更早摘要已省略]\n"
            summary = marker + summary[-(summary_chars - len(marker)):]
    retained = prefix + [message for group in groups for message in group]
    if (sum(len(text_of(m)) for m in retained) > max_chars
            or len(image_urls(retained)) > max_images):
        raise ValueError("Task 初始上下文超过历史预算，无法在保留初始指令的情况下压缩")
    return retained, summary, removed
