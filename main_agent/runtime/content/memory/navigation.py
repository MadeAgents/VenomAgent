# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Recent navigation execution ranges, derived from actual control events."""

from __future__ import annotations

import ast
from collections import OrderedDict
from typing import Any


class NavigationHistory:
    def __init__(self, limit: int = 16) -> None:
        self._limit = max(1, limit)
        self._items: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()

    def observe(self, event: Any) -> None:
        data = event.data
        if event.kind == "task_state" and data.get("state") in {"paused", "cancelled", "failed", "completed"}:
            for (session, _), item in self._items.items():
                if session == event.session_id and item["task_id"] == event.ref and not item["end_ms"]:
                    item.update(end_ms=max(item["start_ms"], event.timestamp_ms), status=str(data["state"]))
            return
        if data.get("tool_name") != "robot_execute" or event.kind not in {"tool_started", "tool_completed"}:
            return
        call_id = str(data.get("call_id") or event.ref or "")
        if not call_id:
            return
        key = (event.session_id, call_id)
        if event.kind == "tool_started":
            targets = _navigation_targets(str((data.get("arguments") or {}).get("code") or ""))
            if targets is None or event.timestamp_ms <= 0:
                return
            self._items[key] = {
                "navigation_id": call_id, "session_id": event.session_id,
                "task_id": str(data.get("task_id") or ""), "targets": targets,
                "start_ms": event.timestamp_ms, "end_ms": 0, "status": "running",
                "granularity": "tool_execution",
            }
            while len(self._items) > self._limit:
                self._items.popitem(last=False)
        elif key in self._items:
            item = self._items[key]
            # This is an execution boundary, not proof of arrival or object location.
            if not item["end_ms"]:
                item["end_ms"] = max(item["start_ms"], event.timestamp_ms)
                item["status"] = str(data.get("status") or "unknown")

    def snapshot(self, *, session_id: str, now_ms: int = 0) -> tuple[dict[str, Any], ...]:
        rows = []
        for (session, _), stored in self._items.items():
            if session != session_id or (now_ms and stored["start_ms"] > now_ms):
                continue
            row = {**stored, "targets": list(stored["targets"])}
            if now_ms and (not row["end_ms"] or row["end_ms"] > now_ms):
                row.update(end_ms=now_ms, status="running")
            rows.append(row)
        return tuple(rows)


def _navigation_targets(code: str) -> list[str] | None:
    """Recognize SDK calls without executing code or treating a string as a call."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    targets = []
    found = False
    # Supported adapter code dispatches the SDK directly. Do not infer a trip
    # from an uncalled function, a conditional branch, or a quoted snippet.
    for statement in tree.body:
        node = statement.value if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr)) else None
        if isinstance(node, ast.Await):
            node = node.value
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "slam_nav"
                and node.func.attr == "navigate_to_and_wait"):
            continue
        found = True
        target = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg in {"target", "name", "point_name"}), None)
        if isinstance(target, ast.Constant) and isinstance(target.value, str):
            targets.append(target.value)
    return list(dict.fromkeys(targets)) if found else None
