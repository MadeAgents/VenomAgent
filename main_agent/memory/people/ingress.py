# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from utils.time_range import event_time_label as _event_time_label

import asyncio
from typing import Any, Callable

from main_agent.contracts import BrainInput, VisualFrameInput
from main_agent.perception.asr import AsrSignal


class IdentityMemory:
    """Dispatch identity inference from session- and time-bounded evidence."""

    def __init__(
        self,
        service: Any | None,
        *,
        window_ms: int = 3_000,
        max_frames: int = 3,
        event_sink: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self._service = service
        self._window_ms = max(1, int(window_ms))
        self._max_frames = max(1, int(max_frames))
        self._event_sink = event_sink
        # A busy camera/session must not suppress evidence from another one.
        self._active: dict[str, tuple[str, Any]] = {}
        self._submission_generations: dict[str, int] = {}

    def set_service(self, service: Any | None) -> None:
        self._service = service

    def set_event_sink(
        self,
        sink: Callable[[dict[str, Any]], Any] | None,
    ) -> None:
        self._event_sink = sink

    def observe(
        self,
        observation: BrainInput,
        frames: tuple[BrainInput, ...],
    ) -> Any | None:
        if self._service is None or observation.trigger != "speech_final":
            return None
        text, fragments = _aggregated_transcript(observation)
        if not text:
            return None

        metadata = dict(observation.metadata)
        end_ms = int(metadata.get("end_timestamp_ms") or observation.timestamp_ms or 0)
        start_ms = max(0, end_ms - self._window_ms)
        event_id = str(observation.input_id or "")
        session_id = str(observation.session_id or "default")
        generation = self._submission_generations.get(session_id, 0) + 1
        self._submission_generations[session_id] = generation
        submission_id = f"{session_id}:{event_id or end_ms}:{generation}"
        superseded_event_id = str(metadata.get("superseded_event_id") or "")
        self._cancel_replaced_submission(
            session_id=session_id,
            replacement_event_id=event_id,
            superseded_event_id=superseded_event_id,
            fragment_count=len(fragments),
        )

        visual_frames = _recent_visual_frames(
            frames,
            session_id=observation.session_id,
            start_ms=start_ms,
            end_ms=end_ms,
            limit=self._max_frames,
        )
        self._emit({
            "kind": "person_identity_evidence_selected",
            "session_id": session_id,
            "speech_event_id": event_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "window_ms": self._window_ms,
            "frame_source": "runtime_visual_window",
            "frame_count": len(visual_frames),
            "frame_timestamps_ms": [
                int(frame.source_ts or 0) for frame in visual_frames
            ],
            "latest_person_ids": list(_latest_person_ids(visual_frames)),
            "asr_fragment_count": max(1, len(fragments)),
            "superseded_event_id": superseded_event_id,
        })

        submit = getattr(self._service, "submit", None)
        if not callable(submit):
            return None
        task = submit(
            signal=AsrSignal(
                kind="speech_final",
                session_id=observation.session_id,
                timestamp_ms=end_ms,
                start_timestamp_ms=start_ms,
                end_timestamp_ms=end_ms,
                text=text,
                audio=None,
                metadata={
                    **metadata,
                    "frame_source": "runtime_visual_window",
                    "asr_fragments": fragments,
                    "speech_event_id": event_id,
                    "identity_submission_id": submission_id,
                    "identity_submission_generation": generation,
                },
            ),
            frames=visual_frames,
        )
        if task is not None:
            self._active[session_id] = (event_id, task)
            add_done_callback = getattr(task, "add_done_callback", None)
            if callable(add_done_callback):
                add_done_callback(
                    lambda done, sid=session_id, eid=event_id: self._task_done(
                        sid, eid, done
                    )
                )
        return task

    def _cancel_replaced_submission(
        self,
        *,
        session_id: str,
        replacement_event_id: str,
        superseded_event_id: str,
        fragment_count: int,
    ) -> None:
        if not superseded_event_id:
            return
        # The inference task may already have completed after enqueueing a
        # durable write. Superseding its ASR event must revoke that write even
        # when there is no longer an active task to cancel.
        revoke = getattr(self._service, "revoke_submission", None)
        if callable(revoke):
            try:
                revoke(
                    session_id=session_id,
                    speech_event_id=superseded_event_id,
                )
            except Exception:
                pass
        active = self._active.get(session_id)
        if active is not None and active[0] == superseded_event_id:
            previous_event_id, task = active
            done = getattr(task, "done", None)
            if not (callable(done) and done()):
                cancel = getattr(task, "cancel", None)
                if callable(cancel):
                    cancel()
            self._active.pop(session_id, None)
        else:
            previous_event_id = superseded_event_id
        self._emit({
            "kind": "person_identity_submission_replaced",
            "session_id": session_id,
            "cancelled_event_id": previous_event_id,
            "replacement_event_id": replacement_event_id,
            "asr_fragment_count": max(1, int(fragment_count)),
        })

    def _task_done(self, session_id: str, event_id: str, task: Any) -> None:
        if self._active.get(session_id) == (event_id, task):
            self._active.pop(session_id, None)

    def _emit(self, payload: dict[str, Any]) -> None:
        if not callable(self._event_sink):
            return
        try:
            result = self._event_sink(dict(payload))
            if hasattr(result, "__await__"):
                task = asyncio.create_task(result)
                task.add_done_callback(_consume_task_result)
        except Exception:
            pass

    async def project_persisted_identity(
        self,
        person_id: str,
        identity: Any,
        *,
        submission_id: str = "",
    ) -> bool:
        if self._service is None:
            return False
        return await self._service.project_persisted_identity(
            person_id,
            identity,
            submission_id=submission_id,
        )


def _recent_visual_frames(
    observations: tuple[BrainInput, ...],
    *,
    session_id: str,
    start_ms: int,
    end_ms: int,
    limit: int,
) -> tuple[VisualFrameInput, ...]:
    candidates: list[tuple[int, VisualFrameInput]] = []
    for observation in observations:
        if observation.trigger != "frame" or observation.session_id != session_id:
            continue
        frame = _visual(observation)
        if frame is None:
            continue
        timestamp_ms = int(frame.source_ts or observation.timestamp_ms or 0)
        if start_ms <= timestamp_ms <= end_ms:
            candidates.append((timestamp_ms, frame))
    candidates.sort(key=lambda item: item[0])
    return tuple(frame for _timestamp_ms, frame in candidates[-max(1, int(limit)):])


def _aggregated_transcript(
    observation: BrainInput,
) -> tuple[str, tuple[dict[str, Any], ...]]:
    text = str(observation.text.value or "").strip() if observation.text else ""
    raw_fragments = observation.metadata.get("asr_fragments")
    if not isinstance(raw_fragments, (list, tuple)):
        return text, ()
    fragments: list[dict[str, Any]] = []
    for raw in raw_fragments:
        if isinstance(raw, dict):
            fragment = dict(raw)
            fragment_text = str(fragment.get("text") or "").strip()
        else:
            fragment_text = str(raw or "").strip()
            fragment = {"text": fragment_text}
        if not fragment_text:
            continue
        fragment["text"] = fragment_text
        fragments.append(fragment)
    if len(fragments) <= 1:
        return text or (fragments[0]["text"] if fragments else ""), tuple(fragments)

    lines = [
        f"【连续语音转写，共{len(fragments)}条】",
        "说明：以下是短时间内连续收到的 ASR 片段，按接收顺序排列，可能包含语音分段、旁人声音、背景噪声或误识别。",
    ]
    for index, fragment in enumerate(fragments, start=1):
        fragment_text = str(fragment.get("text") or "").strip()
        timestamp_ms = int(fragment.get("timestamp_ms") or 0)
        timestamp = f"[{_event_time_label(timestamp_ms)}] " if timestamp_ms else ""
        lines.append(f"- {timestamp}语音{index}：{fragment_text}")
    return "\n".join(lines), tuple(fragments)




def _latest_person_ids(frames: tuple[VisualFrameInput, ...]) -> tuple[str, ...]:
    if not frames:
        return ()
    return tuple(sorted({
        str(face.person_id or "").strip()
        for face in frames[-1].faces or []
        if str(face.person_id or "").strip()
    }))


def _visual(observation: BrainInput) -> VisualFrameInput | None:
    if observation.image is None or not isinstance(observation.image.value, dict):
        return None
    try:
        return VisualFrameInput.model_validate(observation.image.value)
    except Exception:
        return None


def _consume_task_result(task: asyncio.Task[Any]) -> None:
    try:
        task.result()
    except asyncio.CancelledError:
        pass
    except Exception:
        pass
