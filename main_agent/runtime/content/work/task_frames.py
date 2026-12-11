# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from main_agent.contracts import BrainInput, VisualFrameInput
from main_agent.perception.visual_images import frame_image

from main_agent.runtime.content.work.tasks import TaskBoard, TaskStateError

if TYPE_CHECKING:  # runtime content must not import the input zone at runtime
    from main_agent.runtime.content.perception.observations import ObservationHub


@dataclass(frozen=True)
class TaskFrameSnapshot:
    """Frames captured when a task was submitted; its fixed visual anchor."""

    frames: tuple[VisualFrameInput, ...]
    captured_at_ms: int
    session_id: str = "default"


class TaskFrameBoard:
    """Keep each task's submission-time frames for its lifetime on the board.

    The shared visual window rolls with the live stream, so what the user was
    pointing at would otherwise be gone by the time the task starts running.
    Snapshots hold image payloads and are dropped as soon as the task leaves
    the board.
    """

    def __init__(
        self,
        task_board: TaskBoard,
        observations: ObservationHub,
        *,
        max_frames: int = 3,
    ) -> None:
        self._tasks = task_board
        self._observations = observations
        self._max_frames = max(1, int(max_frames))
        self._snapshots: dict[str, TaskFrameSnapshot] = {}

    def capture(
        self,
        task_id: str,
        *,
        session_id: str = "",
    ) -> TaskFrameSnapshot | None:
        """Freeze the newest window frames as one task's start snapshot."""

        task = self._tasks.get(task_id)
        if task is None:
            raise TaskStateError(f"Unknown task: {task_id}")
        expected_session = str(session_id or task.session_id or "default")
        if expected_session == "default" and not session_id:
            candidate_sessions = {
                str(item.session_id or "default")
                for item in self._observations.visual_window()
                if str(item.session_id or "default") != "default"
            }
            if len(candidate_sessions) == 1:
                expected_session = next(iter(candidate_sessions))
        frames = tuple(
            frame
            for observation in self._observations.visual_window()
            for frame in (_frame_of(observation),)
            if str(observation.session_id or "default") == expected_session
            if frame is not None and _frame_url(frame)
        )[-self._max_frames:]
        if not frames:
            return None
        snapshot = TaskFrameSnapshot(
            frames=frames,
            captured_at_ms=int(time.time() * 1000),
            session_id=expected_session,
        )
        self._snapshots[task.id] = snapshot
        return snapshot

    def snapshot(self, task_id: str) -> TaskFrameSnapshot | None:
        return self._snapshots.get(str(task_id or "").strip())

    def drop(self, task_id: str) -> None:
        """Forget one snapshot, e.g. when its task leaves the board."""

        self._snapshots.pop(str(task_id or "").strip(), None)

    def snapshot_count(self) -> int:
        return len(self._snapshots)


def _frame_of(observation: BrainInput) -> VisualFrameInput | None:
    if observation.image is None or not isinstance(observation.image.value, dict):
        return None
    try:
        return VisualFrameInput.model_validate(observation.image.value)
    except Exception:
        return None


def _frame_url(frame: VisualFrameInput) -> str:
    return frame.image_data_url


def start_frame_refs(snapshot: TaskFrameSnapshot | None) -> list[str]:
    """Stable uuid refs for observability manifests."""

    if snapshot is None:
        return []
    refs: list[str] = []
    for frame in snapshot.frames:
        ref = frame_image(frame, variant="annotated", resolution="original").uuid
        if ref:
            refs.append(ref)
    return refs
