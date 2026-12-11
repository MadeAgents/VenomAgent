# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Model-facing projection of the canonical entity/time search result."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json


_KINDS = {"object": "物品", "place": "地点物品", "person": "人物", "chunks": "历史片段"}
_STATUSES = {
    "ok": "找到记录", "no_match": "未找到相关记录", "partial": "结果不完整",
    "disabled": "记忆检索未启用", "error": "检索失败",
    "ambiguous": "人物身份有歧义，请先澄清", "unresolved": "未确认人物身份",
}
_BEIJING = timezone(timedelta(hours=8))


def _time(value):
    if value is None or value == "":
        return "时间未知"
    try:
        dt = (datetime.fromtimestamp(value / 1000, _BEIJING)
              if isinstance(value, (int, float)) else
              datetime.fromisoformat(str(value).replace("Z", "+00:00")))
        if dt.tzinfo is None:
            return str(value)
        text = dt.astimezone(_BEIJING).isoformat(sep=" ", timespec="milliseconds")
        return text.removesuffix("+08:00").removesuffix(".000")
    except (ValueError, TypeError, OverflowError, OSError):
        return str(value)


def _identity(value):
    name = value.get("matched_name") or value.get("name") or ""
    subject = value.get("subject_id") or ""
    return f"{name}（{subject}）" if name and subject and name != subject else name or subject or "未命名"


def _position(value, *, include_context=True):
    pose = value.get("observer_pose") or value.get("pose") or value
    x, y = pose.get("x_m", pose.get("x")), pose.get("y_m", pose.get("y"))
    if x is None or y is None:
        return ""
    parts = [f"x={x}, y={y} 米"]
    for key, label in (("map_id", "地图"), ("coordinate_frame", "坐标系")):
        if include_context and value.get(key):
            parts.append(f"{label}={value[key]}")
    return "；".join(parts)


def render_search_result(arguments, result):
    """Render canonical results and preserve error payloads for failed tools."""
    if not isinstance(result, dict):
        return str(result or "")
    kind = result.get("type")
    # Invalid requests have no type/data envelope.
    if kind not in _KINDS and not (result.get("status") == "error" and result.get("error_type")):
        return json.dumps(result, ensure_ascii=False, default=str, separators=(",", ":"))
    status = result.get("status", "ok")
    lines = [f"记忆检索｜{_KINDS.get(kind, '请求')}｜{_STATUSES.get(status, status)}"]
    query = next((arguments[key] for key in ("object", "person", "place", "query") if arguments.get(key)), None)
    if isinstance(query, dict):
        resolved = result.get("resolved") or query
        lines.append(f"查询位置：{_position(resolved)}；半径={resolved.get('radius_m', 1.5)} 米")
    elif query:
        lines.append(f"查询：{query}")
    window = result.get("time") or {}
    if window:
        lines.append(f"查询时间（北京时间，含起点、不含终点）：{_time(window['start']) if window.get('start') else '不限起点'} 至 {_time(window.get('end'))}")
    if status == "error":
        lines.append(f"错误：{result.get('error') or '检索未完成'}")
        return "\n".join(lines)
    if status == "disabled":
        return "\n".join(lines)
    resolved = result.get("resolved") or {}
    if kind == "person":
        if status in {"ambiguous", "unresolved"}:
            lines.append("不要混用不同人的记忆。")
            lines.extend(f"候选：{_identity(row)}" for row in resolved.get("candidates") or [] if isinstance(row, dict))
            return "\n".join(lines)
        lines.append(f"身份：{_identity(resolved)}" + ("；同音姓名匹配" if resolved.get("match_type") == "homophone" else ""))
    data = result.get("data") or {}
    if kind in {"object", "place"}:
        _objects(lines, data.get("objects") or [])
    else:
        if kind == "person":
            memories = data.get("memories") or []
            lines.append(f"人物事实（{len(memories)}条，不受查询时间限制）：")
            for index, memory in enumerate(memories, 1):
                lines.append(f"{index}. {memory.get('text') or '内容为空'}")
                evidence = memory.get("evidence") or []
                dates = list(dict.fromkeys(f"{_time(row.get('start'))} 至 {_time(row.get('end'))}" for row in evidence))
                lines.append("   来源片段时间（北京时间，非事实发生时间）：" + "；".join(dates) if dates else "   来源时间未知。")
        _chunks(lines, data.get("chunks") or [])
    if status == "partial":
        lines.append("本次检索未完整完成，不能据此排除其他记录。")
    if result.get("truncated"):
        lines.append("仅展示部分命中；可缩小时间范围或细化查询。")
    if result.get("instruction"):
        lines.append("说明：" + str(result["instruction"]))
    return "\n".join(lines)


def _objects(lines, objects):
    lines.append(f"历史物品记录（{len(objects)}条，时间均为北京时间）：")
    locations = [location for row in objects for location in (
        (row.get("source") or {}).get("capture_location") or {},
        ((row.get("last_observation") or {}).get("capture_location") or {}) if row.get("last_seen_at_ms") else {},
    ) if _position(location)]
    contexts = {(location.get("map_id"), location.get("coordinate_frame")) for location in locations}
    shared_context = next(iter(contexts)) if len(contexts) == 1 else None
    if locations:
        lines.append("下文坐标均为当时机器人观察位置，不是物品精确坐标。")
    if shared_context and all(shared_context):
        lines.append(f"共同地图={shared_context[0]}；坐标系={shared_context[1]}")
    else:
        shared_context = None
    for index, row in enumerate(objects, 1):
        source = row.get("source") or {}
        source_kind = {"visual": "视觉观察", "user_statement": "用户告知"}.get(source.get("kind"), "历史记录")
        lines.append("")
        lines.append(f"{index}. {row.get('description') or row.get('category') or '未描述物品'}")
        facts = [f"类别：{row['category']}"] if row.get("category") else []
        owner = _identity({"name": row.get("owner_name"), "subject_id": row.get("owner_subject_id")})
        facts.append(f"所有者（用户声明）：{owner}" if row.get("owner_name") or row.get("owner_subject_id") else "所有者：未知")
        facts.append(f"来源：{source_kind}")
        if row.get("match"):
            facts.append("候选")
        lines.append("；".join(facts))
        timestamp, last_seen = row.get("timestamp_ms"), row.get("last_seen_at_ms")
        if last_seen and timestamp == last_seen:
            lines.append(f"记录时间/最近保存的视觉观察：{_time(timestamp)}")
        else:
            lines.append(f"记录时间：{_time(timestamp)}" +
                         (f"；最近保存的视觉观察：{_time(last_seen)}" if last_seen else ""))
        lines.append(f"地点：{row.get('location_text') or '未知'}")
        ownership = source.get("ownership") or {}
        statement = source.get("input_text") or ""
        if ownership.get("input_text"):
            lines.append(f"归属依据（{_time(ownership.get('timestamp_ms'))}）：{ownership['input_text']}")
        if statement and statement != ownership.get("input_text"):
            lines.append(f"用户原话：{statement}")
        observation = (row.get("last_observation") or {}) if last_seen else {}
        location = _position(source.get("capture_location") or {}, include_context=not shared_context)
        latest_location = _position(observation.get("capture_location") or {}, include_context=not shared_context)
        if location and location == latest_location:
            lines.append(f"采集/最近观察坐标：{location}")
        else:
            if location:
                lines.append(f"采集坐标：{location}")
            if latest_location:
                lines.append(f"最近观察坐标：{latest_location}")
        if row.get("distance_m") is not None:
            lines.append(f"观察位置距查询中心：{row['distance_m']:.2f} 米")
        references, latest_ref = row.get("image_refs") or [], observation.get("image_ref")
        if latest_ref and references == [latest_ref]:
            lines.append(f"历史图/最近观察图：{latest_ref}")
        else:
            if references:
                lines.append("历史图：" + "、".join(references))
            if latest_ref:
                lines.append(f"最近观察图：{latest_ref}")
        if row.get("id"):
            lines.append(f"ID：{row['id']}")


def _chunks(lines, chunks):
    from main_agent.memory.episodic.dialogue import render_chunk

    lines.append(f"历史片段（{len(chunks)}条，按检索返回顺序；时间为北京时间）：")
    for index, row in enumerate(chunks, 1):
        lines.append(f"{index}. {_time(row.get('start'))} 至 {_time(row.get('end'))}")
        if row.get("overlaps_boundary"):
            lines.append("   跨越查询时间边界，不保证片段内所有事件均在查询范围内。")
        if row.get("id"):
            lines.append(f"   片段引用：{row['id']}")
        # summary normally combines semantics/dialogue. Render those components
        # once, but retain legacy summaries when no separate semantics exist.
        content = render_chunk(row)
        summary = str(row.get("summary") or "").strip()
        if not row.get("semantic_summary") and row.get("dialogue") and summary:
            content = summary if content and content in summary else f"【摘要】\n{summary}\n{content}"
        lines.append(content or "内容为空")
