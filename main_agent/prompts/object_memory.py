# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Render the object extraction task through the shared YAML prompt manager."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .manager import get_prompt_manager


OBJECT_MEMORY_PROMPT_FILE = "object_memory.yaml"


def render_object_history(records):
    """Compact comparison context, without storage IDs or repeated input text."""
    lines = []
    previous_day = None
    for row in records:
        timestamp = row.get("timestamp_ms")
        if timestamp is not None:
            observed = datetime.fromtimestamp(timestamp / 1000, timezone(timedelta(hours=8)))
            day = observed.strftime("%Y-%m-%d")
            clock = observed.strftime("%H:%M:%S")
            if observed.microsecond:
                clock += f".{observed.microsecond // 1000:03d}"
            if day != previous_day:
                lines.append(day)
                previous_day = day
        else:
            clock = "时间未知"
        source = {"visual": "观察", "user_statement": "用户告知"}.get(row.get("source_kind"), "来源未知")
        description = " ".join(str(row.get("description") or row.get("category") or "未描述物品").split())
        label = f"{row['ref']}｜{'、'.join(row.get('origins') or [])}｜最近看到 " if row.get("ref") else ""
        parts = [f"- {label}[{clock}] {source}：{description}"]
        if row.get("location_text"):
            parts.append("位置：" + " ".join(str(row["location_text"]).split()))
        name, subject = row.get("owner_name"), row.get("owner_subject_id")
        if name or subject:
            owner = f"{name}（{subject}）" if name and subject and name != subject else name or subject
            parts.append(f"归属声明：{owner}")
        lines.append("；".join(parts))
        if row.get("ref"):
            lines.append("历史观察缺少坐标；若当前确实再次看到同一物品，可引用有有效定位的当前图片输出 seen 补齐坐标。"
                         if row.get("location_backfill_allowed") else
                         "若当前确实再次看到且无变化，可输出 seen 引用。" if row.get("refresh_allowed") else "无变化无需输出。")
    return "\n".join(lines) if lines else "无近期记录。"


def render_object_memory_prompt(*, records=(), history_truncated=False, single_frame=False):
    rendered = get_prompt_manager().render(
        "object_memory", file=OBJECT_MEMORY_PROMPT_FILE,
        history_text=render_object_history(records),
        history_truncated=history_truncated, single_frame=single_frame,
    )
    for key in ("system", "task_user"):
        if not isinstance(rendered.get(key), str) or not rendered[key].strip():
            raise ValueError(f"Object memory prompt requires non-empty {key}")
    return rendered
