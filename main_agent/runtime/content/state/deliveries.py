# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded task deliveries, separate from face-event receipt and speech timing."""
from __future__ import annotations

import unicodedata
from typing import Any

from main_agent.contracts.output import split_speech_text


def _identity_key(face: dict[str, Any]) -> str:
    person = str(face.get("person_id") or "")
    return f"{face.get('identity_store_id') or 'local'}:{person}" if person else ""


class OutputDeliveries:
    def __init__(self) -> None:
        self._items: dict[tuple[str, str, str], dict[str, Any]] = {}

    def reserve(self, call: Any, context: Any, task: Any) -> dict[str, Any]:
        delivery = call.arguments.get("delivery")
        if not isinstance(delivery, dict):
            raise ValueError("delivery requires task_id, recipient and content")
        task_id, recipient, content = (str(delivery.get(k) or "").strip()
                                       for k in ("task_id", "recipient", "content"))
        if not task_id or not recipient or not content:
            raise ValueError("delivery requires task_id, recipient and content")
        if task is None or task.id != task_id or task.session_id != context.session_id:
            raise ValueError("delivery must refer to this session's existing task")
        presence = context.decision_context.get("person_presence") or {}
        faces = presence.get("faces", ()) if presence.get("available") else ()
        matches = [f for f in faces if recipient in {
            str(f.get("display_name") or ""), str(f.get("person_id") or ""), _identity_key(f)}]
        if len(matches) != 1 or matches[0].get("identity_status") != "confirmed":
            raise ValueError("接收人身份尚未确认或不明确，请先核对身份，暂不正式转达。")
        person = matches[0]
        normalized = "".join(c for c in content if not c.isspace()
                             and not unicodedata.category(c).startswith("P"))
        if not normalized or not _identity_key(person):
            raise ValueError("delivery requires an identified recipient and meaningful content")
        key = (task_id, _identity_key(person), normalized)
        previous = self._items.get(key)
        if previous and previous["call_id"] == call.id:
            return previous
        if previous and previous["status"] in {"pending", "playing", "delivered"}:
            raise ValueError("同一接收人的这段内容正在播报或已经交付，不要重复转达。")
        # Execution may have finished before Interaction hands over its words.
        if task.state not in {"running", "paused", "completed"}:
            raise ValueError("delivery requires a started, non-cancelled task")
        if len(self._items) >= 128 and key not in self._items:
            oldest = next((k for k, v in self._items.items()
                           if v["status"] not in {"pending", "playing"}), None)
            if oldest is None:
                raise ValueError("too many pending task deliveries")
            self._items.pop(oldest)
        item = dict(task_id=task_id, recipient=str(person.get("display_name") or recipient),
                    person_key=key[1], content=content, text=split_speech_text(call.arguments.get("text"))[0],
                    session_id=context.session_id, turn_id=context.turn_id, call_id=call.id, speech_id="", status="pending")
        self._items[key] = item
        return item

    def failed(self, call_id: str) -> None:
        for item in self._items.values():
            if item["call_id"] == call_id and item["status"] in {"pending", "playing"}:
                item["status"] = "failed"

    def abandon_pending(self, turn_id: str) -> None:
        for item in self._items.values():
            if item["turn_id"] == turn_id and item["status"] == "pending":
                item["status"] = "failed"

    def note_output(self, *, turn_id: str, speech_id: str, status: str, text: str) -> tuple[str, ...]:
        changed = []
        for item in self._items.values():
            if item["turn_id"] != turn_id:
                continue
            if status in {"generating", "playing", "tail"}:
                if (text == item["text"] and (not item["speech_id"] or (
                        item["speech_id"].startswith("text:") and status == "generating"))
                        and item["status"] in {"pending", "playing"}):
                    item.update(speech_id=speech_id, status="playing")
            elif (item["speech_id"] and item["speech_id"] == speech_id
                  and item["status"] in {"pending", "playing"}):
                item["status"] = "delivered" if status == "finished" else status
                changed.append(item["task_id"])
        return tuple(dict.fromkeys(changed))

    def unfinished(self, task_id: str) -> bool:
        return any(v["task_id"] == task_id and v["status"] != "delivered"
                   for v in self._items.values())

    def snapshot(self, *, session_id: str) -> tuple[dict[str, str], ...]:
        return tuple({k: v[k] for k in ("task_id", "recipient", "content", "status")}
                     for v in [item for item in self._items.values() if item["session_id"] == session_id][-16:])
