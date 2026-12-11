# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


PlanStepStatus = Literal["pending", "in_progress", "done", "failed", "skipped"]
PLAN_TERMINAL_STEP_STATUSES = frozenset({"done", "failed", "skipped"})

MAX_PLAN_STEPS = 10


PlanListener = Callable[["Plan"], Any]


class PlanStateError(ValueError):
    """Raised when a plan mutation violates the plan state machine."""


_ALLOWED_STEP_TRANSITIONS: dict[PlanStepStatus, frozenset[PlanStepStatus]] = {
    # Simple or already-finished work may be recorded in one shot: pending
    # -> done spares the model a forced in_progress round trip it tends to
    # skip anyway (the failed one-shot then triggered plan_update loops).
    "pending": frozenset({"in_progress", "done", "skipped"}),
    "in_progress": frozenset({"done", "failed", "skipped", "pending"}),
    "done": frozenset({"pending"}),
    "failed": frozenset({"pending"}),
    "skipped": frozenset({"pending"}),
}


class PlanStepCreate(BaseModel):
    """One step of a plan as submitted by the task brain.

    Planning carries only the text; outcomes are recorded later via
    plan_step's note (the durable per-step result channel)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, max_length=200)


class PlanUpdateOp(BaseModel):
    """One patch operation for plan_update; ops apply in array order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["insert", "update", "remove"]
    step: int = Field(default=0, ge=0)
    after_step: int = Field(default=0, ge=0)
    text: str = Field(default="", max_length=200)
    steps: tuple[PlanStepCreate, ...] = ()


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=1, le=MAX_PLAN_STEPS)
    text: str = Field(min_length=1, max_length=200)
    status: PlanStepStatus = "pending"
    note: str = Field(default="", max_length=500)
    updated_at_ms: int = 0

    @property
    def terminal(self) -> bool:
        return self.status in PLAN_TERMINAL_STEP_STATUSES


class Plan(BaseModel):
    """The execution plan of one task; owned by Runtime, written by Task Brain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    revision: int = Field(default=1, ge=1)
    steps: tuple[PlanStep, ...] = Field(default_factory=tuple)
    created_at_ms: int = 0
    updated_at_ms: int = 0
    text: str = Field(default="", max_length=8000)

    @property
    def done_count(self) -> int:
        return sum(1 for step in self.steps if step.status == "done")

    @property
    def active_step(self) -> PlanStep | None:
        return next((step for step in self.steps if step.status == "in_progress"), None)

    @property
    def all_steps_terminal(self) -> bool:
        return bool(self.steps) and all(step.terminal for step in self.steps)

    def unfinished_count(self) -> int:
        return sum(1 for step in self.steps if not step.terminal)

    def summary(self) -> str:
        """Compact one-line progress, e.g. 计划 2/5：✔查茶几 ✔查沙发 ▶查卧室."""
        if self.text:
            return self.text
        marker = {
            "pending": "○",
            "in_progress": "▶",
            "done": "✔",
            "failed": "✗",
            "skipped": "—",
        }
        parts = [f"{marker[step.status]}{step.text}" for step in self.steps]
        return f"计划 {self.done_count}/{len(self.steps)}：" + " ".join(parts)


class PlanBoard:
    """Own plan state per task; plan policy stays in the Task Brain."""

    def __init__(self, *, max_plans: int = 16) -> None:
        self._plans: dict[str, Plan] = {}
        self._max_plans = max(1, int(max_plans))
        self._lock = asyncio.Lock()
        self._listeners: set[PlanListener] = set()
        self._revision = 0

    @property
    def revision(self) -> int:
        return self._revision

    def snapshot(self) -> tuple[Plan, ...]:
        return tuple(
            sorted(self._plans.values(), key=lambda plan: (plan.updated_at_ms, plan.id))
        )

    def get_for_task(self, task_id: str) -> Plan | None:
        return self._plans.get(str(task_id or "").strip())

    async def publish(self, task_id: str, text: str) -> Plan | None:
        """Optional Task Agent publication. Empty text removes shared content."""
        async with self._lock:
            previous = self.get_for_task(task_id)
            if not str(text or "").strip():
                self._plans.pop(task_id, None)
                if previous is not None:
                    await self._changed(previous.model_copy(update={"text": "", "steps": ()}))
                return None
            plan = Plan(id=previous.id if previous else f"plan_{uuid4().hex[:12]}", task_id=task_id,
                text=str(text).strip(), revision=previous.revision + 1 if previous else 1,
                created_at_ms=previous.created_at_ms if previous else _now_ms(), updated_at_ms=_now_ms())
            self._plans[task_id] = plan
            self._evict_overflow()
            await self._changed(plan)
            return plan

    def subscribe(self, listener: PlanListener) -> Callable[[], None]:
        self._listeners.add(listener)

        def unsubscribe() -> None:
            self._listeners.discard(listener)

        return unsubscribe

    async def create_for_task(
        self,
        task_id: str,
        steps: Sequence[Mapping[str, Any] | PlanStepCreate],
    ) -> Plan:
        """Create a plan for a task, or replace it wholesale (revision +1)."""
        task_id = str(task_id or "").strip()
        if not task_id:
            raise PlanStateError("Plan requires task_id")
        parsed = tuple(
            item if isinstance(item, PlanStepCreate) else PlanStepCreate.model_validate(item)
            for item in steps
        )
        if not 1 <= len(parsed) <= MAX_PLAN_STEPS:
            raise PlanStateError(f"Plan requires 1..{MAX_PLAN_STEPS} steps")
        now_ms = _now_ms()
        existing = self.get_for_task(task_id)
        plan = Plan(
            id=existing.id if existing is not None else f"plan_{uuid4().hex[:12]}",
            task_id=task_id,
            revision=(existing.revision + 1) if existing is not None else 1,
            steps=tuple(
                PlanStep(
                    index=position,
                    text=item.text.strip(),
                    note="",
                    updated_at_ms=now_ms,
                )
                for position, item in enumerate(parsed, start=1)
            ),
            created_at_ms=existing.created_at_ms if existing is not None else now_ms,
            updated_at_ms=now_ms,
        )
        async with self._lock:
            self._plans[task_id] = plan
            self._evict_overflow()
            await self._changed(plan)
        return plan

    async def set_step(
        self,
        task_id: str,
        step_index: int,
        status: PlanStepStatus,
        *,
        note: str = "",
    ) -> tuple[Plan, tuple[str, ...]]:
        """Advance one step; warnings describe side effects the model must see."""
        async with self._lock:
            plan = self._require(task_id)
            position = next(
                (index for index, item in enumerate(plan.steps) if item.index == int(step_index)),
                None,
            )
            if position is None:
                raise PlanStateError(
                    f"Unknown step {step_index}; plan has 1..{len(plan.steps)}"
                )
            step = plan.steps[position]
            if status not in _ALLOWED_STEP_TRANSITIONS[step.status]:
                raise PlanStateError(
                    f"Invalid step transition: {step.index} {step.status} -> {status}"
                )
            warnings: list[str] = []
            now_ms = _now_ms()
            steps = list(plan.steps)
            if status == "in_progress":
                for index, item in enumerate(steps):
                    if item.index != step.index and item.status == "in_progress":
                        steps[index] = item.model_copy(update={
                            "status": "pending",
                            "updated_at_ms": now_ms,
                        })
                        warnings.append(f"第 {item.index} 步仍在进行中，已回退为 pending")
            changes: dict[str, Any] = {"status": status, "updated_at_ms": now_ms}
            if note.strip():
                changes["note"] = note.strip()
            steps[position] = step.model_copy(update=changes)
            updated = Plan.model_validate(plan.model_copy(update={
                "steps": tuple(steps),
                "updated_at_ms": now_ms,
            }).model_dump())
            self._plans[plan.task_id] = updated
            await self._changed(updated)
            return updated, tuple(warnings)

    async def update_for_task(
        self,
        task_id: str,
        ops: Sequence[Mapping[str, Any] | PlanUpdateOp],
    ) -> Plan:
        """Patch a plan in place (revision +1); untouched steps keep their status."""
        parsed = tuple(
            item if isinstance(item, PlanUpdateOp) else PlanUpdateOp.model_validate(item)
            for item in ops
        )
        if not parsed:
            raise PlanStateError("plan_update requires at least one op")
        now_ms = _now_ms()
        async with self._lock:
            plan = self._require(task_id)
            # Ops mutate a working copy; the board only commits once every op
            # has applied, so an invalid op leaves the stored plan untouched.
            work: list[dict[str, Any]] = [
                {
                    "text": step.text,
                    "note": step.note,
                    "status": step.status,
                    "updated_at_ms": step.updated_at_ms,
                }
                for step in plan.steps
            ]
            for item in parsed:
                if item.op == "insert":
                    _apply_insert(work, item, now_ms)
                elif item.op == "update":
                    _apply_step_update(work, item, now_ms)
                else:
                    _apply_remove(work, item)
            if not 1 <= len(work) <= MAX_PLAN_STEPS:
                raise PlanStateError(f"updated plan requires 1..{MAX_PLAN_STEPS} steps")
            updated = Plan.model_validate(plan.model_copy(update={
                "steps": tuple(
                    PlanStep(
                        index=position,
                        text=str(row["text"]),
                        note=str(row["note"]),
                        status=row["status"],  # type: ignore[arg-type]
                        updated_at_ms=int(row["updated_at_ms"]),
                    )
                    for position, row in enumerate(work, start=1)
                ),
                "revision": plan.revision + 1,
                "updated_at_ms": now_ms,
            }).model_dump())
            self._plans[plan.task_id] = updated
            await self._changed(updated)
            return updated

    def _require(self, task_id: str) -> Plan:
        plan = self.get_for_task(task_id)
        if plan is None:
            raise PlanStateError(f"No plan for task: {task_id}")
        return plan

    def _evict_overflow(self) -> None:
        while len(self._plans) > self._max_plans:
            oldest = min(
                self._plans.values(),
                key=lambda plan: (plan.updated_at_ms, plan.id),
            )
            self._plans.pop(oldest.task_id, None)

    async def _changed(self, plan: Plan) -> None:
        self._revision += 1
        for listener in tuple(self._listeners):
            try:
                result = listener(plan)
                if asyncio.iscoroutine(result):
                    listener_task = asyncio.create_task(result)
                    listener_task.add_done_callback(_retrieve_listener_exception)
            except Exception:
                continue


def _now_ms() -> int:
    import time

    return int(time.time() * 1000)


def _step_index(work: list[dict[str, Any]], number: int, field: str) -> int:
    if not 1 <= number <= len(work):
        raise PlanStateError(f"{field} {number} is out of range; plan has 1..{len(work)}")
    return number - 1


def _new_step_rows(item: PlanUpdateOp, now_ms: int) -> list[dict[str, Any]]:
    return [
        {
            "text": new.text.strip(),
            "note": "",
            "status": "pending",
            "updated_at_ms": now_ms,
        }
        for new in item.steps
    ]


def _apply_insert(work: list[dict[str, Any]], item: PlanUpdateOp, now_ms: int) -> None:
    if not item.steps:
        raise PlanStateError("insert requires steps")
    position = (
        len(work)
        if item.after_step == 0
        else _step_index(work, item.after_step, "after_step") + 1
    )
    work[position:position] = _new_step_rows(item, now_ms)


def _apply_step_update(work: list[dict[str, Any]], item: PlanUpdateOp, now_ms: int) -> None:
    row = work[_step_index(work, item.step, "step")]
    if not item.text.strip():
        raise PlanStateError("update requires text")
    row["text"] = item.text.strip()
    row["updated_at_ms"] = now_ms


def _apply_remove(work: list[dict[str, Any]], item: PlanUpdateOp) -> None:
    work.pop(_step_index(work, item.step, "step"))


def _retrieve_listener_exception(task: asyncio.Task[Any]) -> None:
    if task.cancelled():
        return
    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass
