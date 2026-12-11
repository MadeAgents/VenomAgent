# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""A short Task Brain view of a robot search result.

The device result keeps its full scan trace for observability. This renderer
only changes the tool message sent to the model.
"""

from __future__ import annotations

from typing import Any


def render_robot_search_for_model(details: dict[str, Any]) -> str:
    target = str(details.get("target") or "目标")
    person_search = details.get("target_kind") == "person"
    kind = "寻人" if person_search else "寻物"
    outcome = str(details.get("outcome") or "")
    turns = [
        turn
        for round_item in details.get("rounds") or ()
        if isinstance(round_item, dict)
        for turn in round_item.get("turns") or ()
        if isinstance(turn, dict)
    ]
    scan_turns = [turn for turn in turns if turn.get("kind") == "scan"]
    lines = [f"{kind}目标：{target}"]
    if outcome == "found":
        lines.append("结果：已找到目标，机器人已停止。")
    elif outcome == "already_visible":
        lines.append("结果：目标在起始画面中，无需转向。")
    else:
        lines.append(f"结果：{outcome or '未完成'}。")

    if person_search and outcome == "found":
        identity = details.get("matched_identity") or {}
        if not isinstance(identity, dict):
            identity = {}
        name = str(identity.get("display_name") or "").strip()
        subject_id = str(details.get("subject_id") or "").strip()
        person_id = str(identity.get("person_id") or "").strip()
        label = name or "已确认候选人"
        if subject_id:
            label += f"（{subject_id}）"
        elif person_id:
            label += f"（person_id={person_id}；subject_id 未解析）"
        lines.append(f"找到的人：{label}。")
        reason = str(details.get("match_reason") or "").strip()
        if reason:
            lines.append(f"判断依据：{reason}")
    elif not person_search and outcome in {"found", "already_visible"}:
        look = details.get("opening_look") if outcome == "already_visible" else None
        if look is None:
            look = next(
                (turn.get("look") for turn in reversed(turns)
                 if isinstance(turn.get("look"), dict) and turn["look"].get("visible")),
                None,
            )
        if isinstance(look, dict):
            reason = str(look.get("reason") or "").strip()
            if reason:
                lines.append(f"视觉依据：{reason}")

    direction = "向左" if details.get("direction") == "left" else "向右"
    if scan_turns:
        degrees = sum(int(turn.get("applied_deg") or 0) for turn in scan_turns)
        lines.append(f"扫描过程：{direction}转动 {len(scan_turns)} 次，共 {degrees}°。")
    if person_search:
        others: list[str] = []
        for turn in turns:
            look = turn.get("look") or {}
            candidates = (look.get("candidates") or []) if isinstance(look, dict) else []
            for verdict in turn.get("person_decisions") or ():
                if not isinstance(verdict, dict) or verdict.get("decision") != "no_match":
                    continue
                face_key = str(verdict.get("face_key") or "")
                candidate = next((item for item in candidates if isinstance(item, dict)
                                  and face_key == f"face:{item.get('identity_store_id')}:{item.get('person_id')}"), None)
                name = str((candidate or {}).get("display_name") or "").strip()
                if name and name not in others:
                    others.append(name)
        if others:
            lines.append(f"已排除的其他人物：{'、'.join(others[:8])}。")
    aim = details.get("aim")
    if isinstance(aim, dict) and int(aim.get("angle_deg") or 0) > 0:
        aim_dir = "向左" if aim.get("direction") == 1 else "向右"
        lines.append(f"最终朝向：{aim_dir}微调 {int(aim['angle_deg'])}°。")
    return "\n".join(lines)


def render_robot_look_for_model(details: dict[str, Any]) -> str:
    target = str(details.get("target") or "目标")
    kind = "人" if details.get("target_kind") == "person" else "物品"
    outcome = str(details.get("outcome") or "")
    if outcome == "visible":
        lines = [f"当前画面有{kind}：{target}", f"bbox：{details.get('bbox')}"]
        reason = str(details.get("reason") or "").strip()
        if reason:
            lines.append(f"视觉依据：{reason}")
    elif outcome == "not_visible":
        lines = [f"当前画面没有{kind}：{target}"]
    else:
        lines = [f"这一帧没能判断{target}：{outcome or '未完成'}"]
    if details.get("frame_changed") is False:
        lines.append("画面和上一次判断几乎一样，不能当作已经换了视角。")
    return "\n".join(lines)
