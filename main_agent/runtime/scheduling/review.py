# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Runtime-owned review ingress and completion-relative inspection heartbeat."""

from __future__ import annotations

import asyncio
import ast
import math
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal
from uuid import uuid4

from main_agent.contracts import BrainInput


def review_data(source: BrainInput | None) -> dict[str, Any]:
    value = source.metadata.get("runtime_review") if source is not None else None
    return value if isinstance(value, dict) else {}


def review_causes(source: BrainInput | None, reason: str = "") -> tuple[str, ...]:
    data = review_data(source)
    return tuple(data.get("causes", ())) if data else (reason,)


def cause_priority(reason: str) -> int:
    if reason.startswith("state_review:"):
        return 80
    if reason == "recall_review":
        return 60
    if reason.startswith("task_review:"):
        cause = reason.split(":", 2)[-1]
        if cause.startswith(("terminal:", "plan_step_failed:", "plan_finished:")):
            return 55
        if cause in {"running_idle", "paused_idle"}:
            return 30
        return 50
    if reason == "mission_review:changed":
        return 45
    if reason == "heartbeat":
        return 10
    return 40


def protected_cause(reason: str) -> bool:
    if not reason.startswith("task_review:"):
        return False
    cause = reason.split(":", 2)[-1]
    return cause.startswith("terminal:") or cause == "state:paused"


def primary_cause(source: BrainInput | None, reason: str) -> str:
    causes = review_causes(source, reason)
    return max(causes, key=cause_priority) if causes else reason


def execution_action(tool: str, arguments: dict[str, Any]) -> str:
    if tool == "robot_execute":
        try:
            tree = ast.parse(str(arguments.get("code") or ""))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr in {"navigate_to_and_wait", "navigate_to"}):
                    target = node.args[0] if node.args else next((kw.value for kw in node.keywords
                        if kw.arg in {"target", "poi_id", "point_name"}), None)
                    if isinstance(target, ast.Constant) and isinstance(target.value, str):
                        return "前往 " + target.value[:80]
        except (SyntaxError, ValueError):
            pass
        return "执行设备动作"
    target = str(arguments.get("target") or arguments.get("target_text") or "")[:80]
    if tool == "look_target":
        return "查看" + ("：" + target if target else "当前画面")
    return str(arguments.get("action") or tool)[:80]


def review_reason_labels(data: dict[str, Any]) -> list[str]:
    """Concise facts shared by the model context and Monitor's new records."""
    labels = []
    for cause in data.get("causes", ()):
        facts = [event for event in data.get("events", ()) if event.get("cause") == cause]
        if cause.startswith("task_execution:"):
            labels.extend(f"工具开始：{event.get('action') or event['tool']}（{event['tool']}）"
                          for event in facts if event.get("tool"))
            if not any(event.get("tool") for event in facts):
                labels.append("工具执行更新：" + cause.partition(":")[2])
        elif cause == "heartbeat":
            domain = {"task": "任务", "mission": "Mission", "idle": "空闲"}.get(data.get("cadence"), "定时")
            interval = data.get("heartbeat_sec")
            labels.append(domain + "复检" + (f"（{interval:g} 秒）" if isinstance(interval, (int, float)) else ""))
        elif cause.startswith("task_review:"):
            detail = cause.split(":", 2)[-1]
            label = {"progress": "任务进展更新", "plan_created": "计划已生成", "plan_updated": "计划已更新",
                     "plan_step": "计划步骤更新", "running_idle": "运行任务复检", "paused_idle": "暂停任务复检",
                     "state:queued": "任务排队",
                     "state:running": "任务开始", "state:paused": "任务暂停",
                     "terminal:completed": "任务完成", "terminal:failed": "任务失败", "terminal:cancelled": "任务取消"}.get(detail)
            if detail.startswith("plan_step_failed:"):
                label = "计划步骤失败：第 " + detail.partition(":")[2] + " 步"
            elif detail.startswith("plan_finished:"):
                label = "计划步骤结束：" + detail.partition(":")[2]
            name = next((event.get("task_name") for event in facts if event.get("task_name")), "")
            labels.append((label or "任务状态更新：" + detail) + ("：" + name[:60] if name else ""))
        elif cause.startswith("state_review:"):
            _, key, state = cause.split(":", 2)
            labels.append({("visual", "degraded"): "画面超时", ("visual", "recovered"): "画面恢复",
                           ("device_link", "disconnected"): "设备连接断开", ("device_link", "recovered"): "设备连接恢复",
                           ("motion", "stopped"): "设备异常停止", ("runtime", "stopped"): "停止请求已处理"}.get((key, state), f"状态更新：{key} {state}"))
        else:
            labels.append({"memory_review:changed": "交互摘要更新", "mission_review:changed": "Mission 更新",
                           "recall_review": "暂存用户指令复检", "tool_results_ready": "交互工具结果返回",
                           "nav_stuck_review": "导航受阻"}.get(cause,
                           "提醒到期" if cause.startswith("reminder_review:") else
                           cause))
    return list(dict.fromkeys(labels))


class RuntimeReviewScheduler:
    """One ingress for endogenous events; no heartbeat backlog or catch-up.

    A request invalidates the old countdown. The interaction completion callback
    starts a *full* interval again, including for a review longer than an interval.
    Protected playback completion also restarts it after the floor is released.
    """

    def __init__(
        self,
        *,
        offer: Callable[[BrainInput], None],
        busy: Callable[[], bool],
        enabled: Callable[[], bool],
        checks: Callable[[], list[dict[str, Any]]],
        frame_refs: Callable[[str, int], list[str]],
        heartbeat_sec: float = 60.0,
        task_review_interval_sec: float = 10.0,
        active_mission_review_interval_sec: float = 30.0,
        cadence: Callable[[], Literal["idle", "mission", "task"]] = lambda: "idle",
        session_id: str = "default",
        clock: Callable[[], float] = time.monotonic,
        valid_cause: Callable[[str], bool] = lambda cause: True,
        execution_by_call: bool = False,
        pending_sources: Callable[[], tuple[BrainInput, ...]] = lambda: (),
        event_details: Callable[[str], dict[str, Any]] = lambda cause: {},
    ) -> None:
        configured = {
            "heartbeat_sec": heartbeat_sec,
            "task_review_interval_sec": task_review_interval_sec,
            "active_mission_review_interval_sec": active_mission_review_interval_sec,
        }
        for name, interval in configured.items():
            if not math.isfinite(interval) or interval <= 0:
                raise ValueError(f"{name} must be positive")
        self._intervals = {
            "idle": float(heartbeat_sec), "task": float(task_review_interval_sec),
            "mission": float(active_mission_review_interval_sec),
        }
        self._cadence = cadence
        self.heartbeat_cadence = cadence()
        self.heartbeat_sec = self._intervals[self.heartbeat_cadence]
        self.session_id = session_id
        self._offer = offer
        self._busy = busy
        self._enabled = enabled
        self._checks = checks
        self._frame_refs = frame_refs
        self._clock = clock
        self.valid_cause = valid_cause
        self._execution_by_call = execution_by_call
        self._pending_sources = pending_sources
        self._event_details = event_details
        self._execution_calls: dict[tuple[str, str], set[str]] = {}
        self._changed = asyncio.Event()
        self._closed = False
        self.generation = 0
        self.next_review_at = clock() + self.heartbeat_sec

    def reset(self) -> None:
        self.heartbeat_cadence = self._cadence()
        self.heartbeat_sec = self._intervals[self.heartbeat_cadence]
        self.generation += 1
        self.next_review_at = self._clock() + self.heartbeat_sec
        self._changed.set()

    def sync_cadence(self) -> None:
        """Switch the single countdown when unfinished Task/Mission presence changes."""
        if self._cadence() != self.heartbeat_cadence:
            self.reset()

    def forget_task(self, session_id: str, task_id: str) -> None:
        self._execution_calls.pop((session_id, task_id), None)

    def request(self, cause: str, source: BrainInput | None = None) -> None:
        if self._closed:
            return
        self.reset()
        event = source.metadata.get("review_event", {}) if source is not None else {}
        if self._execution_by_call and cause.startswith("task_execution:"):
            # Legacy text updates still restart quiet time, but only tool_started
            # carries the identity needed to submit an execution review.
            if not event.get("call_id"):
                return
            key = (source.session_id, str(event.get("task_id") or ""))
            seen = self._execution_calls.setdefault(key, set())
            if str(event["call_id"]) in seen:
                return
            seen.add(str(event["call_id"]))
        events = []
        for pending in self._pending_sources():
            data = review_data(pending)
            if (data.get("mode") == "event" and not any(protected_cause(c) for c in review_causes(pending))
                    and "tool_results_ready" not in review_causes(pending)):
                events.extend(data.get("events", ()))
        events.append({**self._event_details(cause), **event, "cause": cause})
        timestamp_ms = int(time.time() * 1000)
        source = source or BrainInput(
            input_id="review:" + uuid4().hex[:12], session_id=self.session_id,
            embodiment_id="runtime", timestamp_ms=timestamp_ms, trigger="manual",
            text=None, image=None, audio=None,
        )
        source = replace(source, metadata={
            **source.metadata,
            "system_origin": True,
            "runtime_review": {
                "mode": "event", "causes": [cause], "generation": self.generation,
                "events": events[-64:],
            },
        })
        self._offer(self.prepare(source))

    def prepare(self, source: BrainInput) -> BrainInput:
        """Refresh the visual anchor and checks at admission, keeping request data.

        A memory receipt/tool continuation keeps its original timestamp and frozen
        user evidence; its review clip has a separate current-time anchor.
        """
        data = review_data(source)
        anchor = int(time.time() * 1000)
        refreshed = {
            **data, "anchor_timestamp_ms": anchor,
            "heartbeat_sec": self.heartbeat_sec, "cadence": self.heartbeat_cadence,
            "checks": self._checks(),
            "frame_refs": self._frame_refs(source.session_id, anchor),
        }
        refreshed["reason_labels"] = review_reason_labels(refreshed)
        return replace(source, metadata={
            **source.metadata,
            "runtime_review": {
                **refreshed,
            },
        })

    def heartbeat(self) -> bool:
        """Try one due inspection. Busy ticks are discarded, never queued."""
        self.sync_cadence()
        if self._closed or self._clock() < self.next_review_at:
            return False
        if not self._enabled() or self._busy():
            self.next_review_at = self._clock() + self.heartbeat_sec
            return False
        self.reset()
        anchor = int(time.time() * 1000)
        source = BrainInput(
            input_id="review:" + uuid4().hex[:12], session_id=self.session_id,
            embodiment_id="runtime", timestamp_ms=anchor, trigger="manual",
            text=None, image=None, audio=None,
            metadata={"system_origin": True, "runtime_review": {
                "mode": "heartbeat", "causes": ["heartbeat"],
                "generation": self.generation,
            }},
        )
        self._offer(self.prepare(source))
        return True

    def stale(self, source: BrainInput | None) -> bool:
        data = review_data(source)
        return bool(data and data.get("mode") == "heartbeat"
                    and data.get("generation") != self.generation)

    async def run(self) -> None:
        self.reset()
        while not self._closed:
            self._changed.clear()
            delay = max(0.0, self.next_review_at - self._clock())
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=delay)
            except asyncio.TimeoutError:
                self.heartbeat()

    def close(self) -> None:
        self._closed = True
        self._changed.set()

    def snapshot(self) -> dict[str, Any]:
        return {
            "heartbeat_sec": self.heartbeat_sec,
            "heartbeat_cadence": self.heartbeat_cadence,
            "review_generation": self.generation,
            "heartbeat_remaining_sec": max(0.0, self.next_review_at - self._clock()),
        }
