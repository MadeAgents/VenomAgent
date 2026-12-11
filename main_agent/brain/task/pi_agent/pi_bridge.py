# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import Callable
from typing import Any

from aiohttp import web

from main_agent.brain.context import frame_clock
from main_agent.brain.floorplan import floorplan_reference, render_floorplan
from main_agent.contracts import BrainInput, VisualFaceInput, VisualFrameInput
from main_agent.perception.visual_images import frame_image_async
from main_agent.runtime import ObservationHub, TaskBoard
from main_agent.runtime.execution.control import BrainOutput, RuntimeControl
from main_agent.tools import InvocationContext, ToolCall, ToolRegistry, ToolResult


_TASK_STATE_TOOLS = frozenset({
    "task_pause",
    "task_complete",
    "task_fail",
    "task_report",
    "catalog_list", "subscription_update", "event_register", "event_publish", "skill_search", "skill_load",
})

# Face results land in the visual window as an in-place annotation update
# roughly 0.3-2s after the frame itself, and that update never wakes the
# subscription mailbox. Waiting this long before settling for an unannotated
# frame lets the task brain see identity labels instead of anonymous people.
_RESULT_ANNOTATION_GRACE_SEC = 2.0
_RESULT_POLL_INTERVAL_SEC = 0.05


def _tracks_execution(name: str) -> bool:
    return name not in _TASK_STATE_TOOLS and name != "memory_search"


def _action_label(call: ToolCall) -> str:
    if call.name == "robot_execute":
        return str(call.arguments.get("code") or "").strip() or call.name
    return call.name


def _attaches_result_frame(
    name: str, *, tracked: bool, task_running: bool, paused: bool, frame_attached: bool,
) -> bool:
    # look_target judges the very frame the previous response already
    # attached; attaching another one only invites a redundant re-check.
    # Before any camera frame reached the model, look_target is the one
    # tool that actually looked at the scene, so it carries that first frame.
    return (
        tracked
        and name not in {"skill_search", "skill_load"}
        and (name != "look_target" or not frame_attached)
        and task_running
        and not paused
    )


def _content_text(result: ToolResult, *, call: ToolCall) -> str:
    content = result.content
    if call.name == "memory_search":
        # Share interaction's projection; raw tool evidence stays in the monitor.
        from main_agent.memory.retrieval.search_text import render_search_result
        return render_search_result(call.arguments, content)
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


class ResultFrameCache:
    """Latest frame attached to a tool response, for look_target to reuse."""

    def __init__(self) -> None:
        self._jpeg: bytes | None = None
        self._stamp: float = 0.0

    def store(self, jpeg: bytes) -> None:
        self._jpeg = bytes(jpeg)
        self._stamp = time.perf_counter()

    def take(self) -> tuple[bytes, float] | None:
        jpeg, stamp = self._jpeg, self._stamp
        self._jpeg = None
        self._stamp = 0.0
        if not jpeg or stamp <= 0.0:
            return None
        return jpeg, stamp


class PiBridgeServer:
    """Execute task-scoped tools for a pi subprocess over loopback HTTP."""

    def __init__(
        self,
        task_board: TaskBoard,
        registry: ToolRegistry,
        control: RuntimeControl,
        observations: ObservationHub | None = None,
        *,
        read,
        subscribe,
        visual_revision=None,
        wait_visual=None,
        subscribed_context=None,
        result_frame_timeout_sec: float = 3.0,
        observability: Any | None = None,
        input_context: Any | None = None,
        media_loader: Any | None = None,
        body_state_provider: Callable[[], str] | None = None,
        body_state_event: asyncio.Event | None = None,
        result_frames: ResultFrameCache | None = None,
        speaker_turn_policy: Any | None = None,
    ) -> None:
        self.task_board = task_board
        self.registry = registry
        self.control = control
        self.observations = observations or ObservationHub()
        self._read, self._subscribe = read, subscribe
        self._visual_revision, self._wait_visual = visual_revision, wait_visual
        self._subscribed_context = subscribed_context
        self.observability = observability
        self._input_context = input_context
        self._media_loader = media_loader
        self._body_state_provider = body_state_provider
        self._body_state_event = body_state_event
        self._result_frames = result_frames
        self._interrupt_reason = ""
        self._frame_attached = False
        self._speaker_turn_policy = speaker_turn_policy
        self.tool_latency_ms = 0.0
        self._result_frame_timeout_sec = max(0.0, result_frame_timeout_sec)
        self._paused = False
        self._resume = asyncio.Event()
        self._resume.set()
        self._task_id = ""
        self._runner: web.AppRunner | None = None
        self._url = ""

    @property
    def url(self) -> str:
        return self._url

    async def start(self, task_id: str) -> str:
        self._task_id = str(task_id or "").strip()
        self._interrupt_reason = ""
        self._frame_attached = False
        if self._runner is None:
            app = web.Application()
            app.router.add_get("/tools", self._get_tools)
            app.router.add_post("/tool", self._post_tool)
            self._runner = web.AppRunner(app)
            await self._runner.setup()
            site = web.TCPSite(self._runner, "127.0.0.1", 0)
            await site.start()
            sockets = getattr(site._server, "sockets", None) or []
            port = sockets[0].getsockname()[1]
            self._url = f"http://127.0.0.1:{port}"
        return self._url

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        if self._paused:
            self._resume.clear()
        else:
            self._resume.set()

    def set_interrupted(self, reason: str) -> None:
        """Block motion and phase-ending calls until the supplement is delivered."""

        self._interrupt_reason = str(reason or "").strip()[:200]

    def clear_interrupted(self) -> None:
        self._interrupt_reason = ""

    async def close(self) -> None:
        self.set_paused(False)
        runner = self._runner
        self._runner = None
        self._url = ""
        if runner is not None:
            await runner.cleanup()

    async def _get_tools(self, request: web.Request) -> web.Response:
        if not _loopback(request):
            return web.json_response({"error": "loopback only"}, status=403)
        tools = []
        for spec in self.registry.specs_for("task"):
            function = spec.schema_for("task").get("function", {})
            function = function if isinstance(function, dict) else {}
            parameters = function.get("parameters") or {"type": "object", "properties": {}}
            tools.append({
                "name": spec.name,
                "description": str(function.get("description") or ""),
                "parameters": parameters,
                # Body-moving tools must never run beside another tool call;
                # everything else may run in parallel within one turn.
                "executionMode": "sequential" if self.moves_body(spec.name) else "parallel",
            })
        tools.append({
            "name": "floorplan",
            "description": (
                "读取导航点坐标、可走边和平面图说明。"
                "规划路线或确认该去哪里时调用。平面图和当前位姿已随每帧给出。"
            ),
            "parameters": {"type": "object", "properties": {}},
            "executionMode": "parallel",
        })
        return web.json_response(tools)

    async def _post_tool(self, request: web.Request) -> web.Response:
        if not _loopback(request):
            return web.json_response({"error": "loopback only"}, status=403)
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "invalid json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "body must be an object"}, status=400)
        task_id = str(body.get("task_id") or self._task_id or "").strip()
        call_id = str(body.get("call_id") or "").strip()
        name = str(body.get("name") or "").strip()
        arguments = body.get("arguments") or {}
        if not task_id or not call_id or not name or not isinstance(arguments, dict):
            return web.json_response(
                {"error": "task_id, call_id, name, and object arguments are required"},
                status=400,
            )
        task = self.task_board.get(task_id)
        if task is None or task.state != "running":
            return web.json_response(
                {"status": "cancelled", "content": "task is not running", "call_id": call_id},
                status=409,
            )
        if name == "floorplan":
            return self._floorplan_response(call_id, str(task.session_id or "default"))
        if self._interrupt_reason and (
            self.moves_body(name) or name in {"task_complete", "task_fail", "task_pause"}
        ):
            # An interrupting supplement aborted the running action; later calls
            # from the same tool batch must fail fast with the reason instead
            # of moving the body again. Cleared when the interrupting prompt
            # reaches the model.
            label = str(arguments.get("code") or "").strip() or name if name == "robot_execute" else name
            if _tracks_execution(name):
                self.task_board.note_result(
                    task_id, ok=False, text=f"{label} 已被补充打断", call_id=call_id,
                )
            return web.json_response({
                "status": "failed",
                "content": (
                    f"调用已被补充打断：{self._interrupt_reason}。"
                    "被打断的动作未执行完；先按最新补充重新决策，再下发动作或结束任务。"
                    f"\n\n{self._people_note(str(task.session_id or 'default'))}"
                ).strip(),
                "call_id": call_id,
            })
        if task.purpose == "reply_turn" and name in {"robot_execute", "wonderbot_motion"}:
            decision = (self._speaker_turn_policy.decide(current_task=task)
                        if self._speaker_turn_policy is not None else None)
            if self.observability is not None:
                self.observability.emit(
                    "speaker_turn_execute_gate",
                    scope="task",
                    task_id=task_id,
                    turn_id=call_id,
                    session_id=str(task.session_id or "default"),
                    data={
                        "turn": bool(decision and decision.turn),
                        "reason": decision.reason if decision is not None else "unsupported_embodiment",
                        "angle_deg": decision.angle_deg if decision is not None else None,
                        "sample_age_ms": decision.sample_age_ms if decision is not None else None,
                    },
                )
            if decision is None or not decision.turn:
                reason = decision.reason if decision is not None else "unsupported_embodiment"
                await self.task_board.transition(
                    task_id, "failed", message=f"无法转身（{reason}），请原地回答。",
                )
                return web.json_response(
                    {"status": "cancelled", "content": f"reply turn skipped: {reason}", "call_id": call_id},
                    status=409,
                )
            if name != "robot_execute" or "move_base.turn(" not in str(arguments.get("code") or ""):
                await self.task_board.transition(task_id, "failed", message="姿态任务只允许单次转身，请原地回答。")
                return web.json_response(
                    {"status": "cancelled", "content": "reply turn requires move_base.turn", "call_id": call_id},
                    status=409,
                )
            # The model selects the action, but fresh sensor data determines
            # its exact signed angle. Never execute a stale or embellished code.
            angle = decision.angle_deg
            direction = 1 if angle < 0 else -1
            arguments = {"code": f"_result = move_base.turn(angle_deg={abs(angle):.1f}, direction={direction})"}
            if self.observability is not None:
                self.observability.emit(
                    "speaker_turn_dispatch",
                    scope="task",
                    task_id=task_id,
                    turn_id=call_id,
                    session_id=str(task.session_id or "default"),
                    data={
                        "angle_deg": angle,
                        "direction": direction,
                        "code": arguments["code"],
                    },
                )
        call = ToolCall(id=call_id, name=name, arguments=dict(arguments))
        body_before = self._current_body_state()
        body_after = ""
        spec = self.registry.resolve("task", name)
        tracked = _tracks_execution(name) and spec is not None and spec.implemented
        label = _action_label(call)
        motion = self.moves_body(name)
        if tracked:
            self.task_board.note_dispatch(task_id, name, f"已下发 {label}", call_id=call_id)
        started = time.perf_counter()
        context = InvocationContext(scope="task", task_id=task_id,
                                    session_id=str(task.session_id or "default"), turn_id=call_id)
        if self._input_context is not None and name == "memory_search":
            context = self._input_context.context_for(task, call_id)
        try:
            outcome = await self.control.handle_output(
                BrainOutput(text="", tool_calls=(call,)), context,
            )
        except asyncio.CancelledError:
            if tracked:
                self.task_board.note_result(task_id, ok=False, text=f"{label} 被中断", call_id=call_id)
            raise
        except Exception as exc:
            if tracked:
                self.task_board.note_result(task_id, ok=False, text=f"{label} 失败", call_id=call_id)
            self._note_tool(task, call_id, name, "failed", started)
            return web.json_response(
                {"status": "failed", "content": str(exc) or type(exc).__name__, "call_id": call_id},
                status=500,
            )
        results = outcome.results or (ToolResult(call_id, "failed", "工具没有返回结果。"),)
        ok = all(result.status == "completed" for result in results)
        if task.purpose == "reply_turn" and name == "robot_execute" and not ok:
            current = self.task_board.get(task_id)
            if current is not None and current.state == "running":
                await self.task_board.transition(task_id, "failed", message="转身执行失败，请原地回答并简短说明。")
        if tracked:
            self.task_board.note_result(task_id, ok=ok, text=f"{label} {'完成' if ok else '失败'}", call_id=call_id)
        completed_at_ms = time.time_ns() // 1_000_000
        session_id = str(task.session_id or "default")
        image = ""
        current = self.task_board.get(task_id)
        paused = name == "task_pause" and any(result.status == "completed" for result in results)
        if _attaches_result_frame(
            name,
            tracked=tracked,
            task_running=current is not None and current.state == "running",
            paused=paused,
            frame_attached=self._frame_attached,
        ):
            # Motion tools must wait for a frame captured after the move;
            # everything else reads the freshest frame already in the window.
            image = await self._result_image(
                session_id,
                completed_at_ms,
                wait_for_new_frame=motion,
            )
        status = "completed" if ok else next((result.status for result in results if result.status != "completed"), "failed")
        self._note_tool(task, call_id, name, status, started)
        content = "\n".join(_content_text(result, call=call) for result in results)
        if (
            self.observability is not None
            and task.purpose == "reply_turn"
            and name == "robot_execute"
        ):
            self.observability.emit(
                "speaker_turn_result",
                scope="task",
                task_id=task_id,
                turn_id=call_id,
                session_id=str(task.session_id or "default"),
                data={
                    "status": status,
                    "ok": ok,
                    "content": content[:500],
                },
            )
        if motion:
            body_after = await self._fresh_body_state(body_before)
            if body_after:
                content = f"{content}\n身体状态：{body_after}".strip()
        payload: dict[str, Any] = {
            "status": status,
            "content": content,
            "call_id": call_id,
        }
        if self._subscribed_context is not None:
            from main_agent.brain.context import subscribed_message
            from types import SimpleNamespace
            selected = await self._subscribed_context(task_id)
            for note in subscribed_message(SimpleNamespace(subscribed_content=selected)):
                payload["content"] += "\n" + note.content
        if name == "memory_search" and self._media_loader is not None:
            media, report = await self._media_loader.load(tuple((call, result) for result in results))
            payload["memoryMediaStatus"] = report
            if media is not None:
                parts = []
                for part in media.content:
                    if part.get("type") == "text":
                        parts.append({"type": "text", "text": part["text"]})
                    elif part.get("type") == "image_url":
                        parsed_memory = _split_data_url(part["image_url"]["url"])
                        if parsed_memory is not None:
                            mime, data = parsed_memory
                            parts.append({"type": "image", "mimeType": mime, "data": data})
                payload["memoryMedia"] = parts
        people_note = self._people_note(session_id)
        if people_note:
            # Every tool result carries the structured identity view of its
            # frame; the pixel labels are too small to read reliably.
            payload["content"] = f"{payload['content']}\n\n{people_note}".strip()
        parsed = _split_data_url(image)
        if parsed is not None:
            self._frame_attached = True
            payload["mimeType"], payload["image"] = parsed
            if self._result_frames is not None:
                try:
                    self._result_frames.store(base64.b64decode(parsed[1]))
                except Exception:
                    pass
        body_for_map = body_after if motion else self._current_body_state()
        floorplan = render_floorplan(body_for_map)
        if floorplan is not None:
            payload["mapCaption"] = floorplan.caption
            if motion:
                # Only body-moving tools carry a fresh map image; every other
                # tool gets the current pose as text in the caption.
                mapped = floorplan.pi_image()
                payload["mapMimeType"] = mapped["mimeType"]
                payload["mapImage"] = mapped["data"]
                del mapped
            del floorplan
        await self._hold_while_paused()
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        response = web.StreamResponse(status=200, headers={"Content-Type": "application/json"})
        response.content_length = len(body_bytes)
        await response.prepare(request)
        await response.write(body_bytes)
        await response.write_eof()
        if paused:
            message = str(arguments.get("message") or "").strip()
            current = self.task_board.get(task_id)
            if current is not None and current.state == "running":
                await self.task_board.transition(task_id, "paused", pause_reason="blocked", message=message)
        return response

    def moves_body(self, name: str) -> bool:
        """Whether a tool physically moves the body, per its registration."""

        spec = self.registry.resolve("task", str(name or ""))
        return spec is not None and bool(getattr(spec, "moves_body", False))

    async def opening_image(self, session_id: str) -> tuple[dict[str, str], int, str] | None:
        """Current camera frame for a task's opening prompt, its capture time, and its people note.

        Uses the same newest-annotated-frame path as tool results so the task
        brain starts with the annotated scene it is about to act in.
        """

        frame = await self._result_frame(session_id, 0, wait_for_new_frame=False)
        parsed = _split_data_url(await _render_result_frame(frame))
        if frame is None or parsed is None:
            return None
        self._frame_attached = True
        mime, data = parsed
        return (
            {"type": "image", "data": data, "mimeType": mime},
            int(frame.source_ts or 0),
            _render_people_note(frame),
        )

    def _note_tool(self, task: Any, call_id: str, name: str, status: str, started: float) -> None:
        duration_ms = round(max(0.0, (time.perf_counter() - started) * 1000), 3)
        self.tool_latency_ms += duration_ms
        if self.observability is None:
            return
        self.observability.emit(
            "pi_tool",
            scope="task",
            task_id=str(getattr(task, "id", "") or self._task_id),
            turn_id=call_id,
            session_id=str(getattr(task, "session_id", "") or "default"),
            data={
                "call_id": call_id,
                "name": name,
                "status": status,
                "duration_ms": duration_ms,
            },
        )

    def _floorplan_response(self, call_id: str, session_id: str) -> web.Response:
        content = floorplan_reference()
        if not content:
            content = "当前没有导航点坐标或可走边。"
        content = f"{content}\n\n{self._people_note(session_id)}".strip()
        return web.json_response({
            "status": "completed",
            "content": content,
            "call_id": call_id,
        })

    def _current_body_state(self) -> str:
        provider = self._body_state_provider
        if not callable(provider):
            return ""
        try:
            return str(provider() or "").strip()
        except Exception:
            return ""

    async def _fresh_body_state(self, previous: str) -> str:
        current = self._current_body_state()
        if not previous or current != previous:
            return current
        deadline = time.monotonic() + 1.2
        event = self._body_state_event
        if event is None:
            while time.monotonic() < deadline:
                await asyncio.sleep(0.1)
                current = self._current_body_state()
                if current and current != previous:
                    return current
            return current
        # Event-driven: Perception sets the event on every body-state change,
        # so the wait ends as soon as SLAM reports instead of on the poll clock.
        while True:
            event.clear()
            current = self._current_body_state()
            if current and current != previous:
                return current
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return current
            try:
                await asyncio.wait_for(event.wait(), timeout=remaining)
            except TimeoutError:
                return self._current_body_state()

    async def _hold_while_paused(self) -> None:
        while self._paused:
            await self._resume.wait()

    async def _result_image(
        self, session_id: str, after_ms: int, *, wait_for_new_frame: bool = True,
    ) -> str:
        frame = await self._result_frame(session_id, after_ms, wait_for_new_frame=wait_for_new_frame)
        return await _render_result_frame(frame)

    def _latest_frame(self, session_id: str) -> VisualFrameInput | None:
        """Newest annotated-or-raw frame without waiting on the face pipeline."""

        fallback: VisualFrameInput | None = None
        for observation in reversed(self.observations.visual_window()):
            if str(observation.session_id or "default") != session_id:
                continue
            frame = _frame(observation)
            if frame is None or not frame.image_data_url:
                continue
            if fallback is None:
                fallback = frame
            # Prefer a frame that actually ran detection: "tracked" frames
            # carry identity state but no face list in the packaged contract.
            if str(frame.face_status or "") in {"fresh", "empty"}:
                return frame
        return fallback

    def _people_note(self, session_id: str) -> str:
        latest = self._latest_frame(session_id)
        return _render_people_note(
            latest, title="最近画面人物" if latest is not None else "当前画面人物",
        )

    async def _result_frame(
        self, session_id: str, after_ms: int, *, wait_for_new_frame: bool = True,
    ) -> VisualFrameInput | None:
        def qualifies(observation: BrainInput) -> VisualFrameInput | None:
            if str(observation.session_id or "default") != session_id:
                return None
            frame = _frame(observation)
            if frame is None:
                return None
            if wait_for_new_frame:
                captured_ms = int(frame.source_ts or observation.timestamp_ms or 0)
                if captured_ms <= after_ms:
                    return None
            return frame if frame.image_data_url else None

        frames = ()
        def scan() -> tuple[VisualFrameInput | None, VisualFrameInput | None]:
            """Newest annotated frame, plus the newest frame as fallback."""

            fallback: VisualFrameInput | None = None
            for observation in reversed(frames):
                frame = qualifies(observation)
                if frame is None:
                    continue
                if fallback is None:
                    fallback = frame
                if _annotation_ready(frame):
                    return frame, fallback
            return None, fallback

        deadline = time.monotonic() + self._result_frame_timeout_sec
        annotation_deadline = 0.0
        fallback: VisualFrameInput | None = None
        while True:
            revision = self._visual_revision() if self._visual_revision is not None else 0
            frames = await self._read("frames", {"session_id": session_id, "anchor_timestamp_ms": 0, "count": 0})
            ready, candidate = scan()
            if candidate is not None:
                fallback = candidate
            if ready is not None:
                return ready
            now = time.monotonic()
            if fallback is not None and not annotation_deadline:
                annotation_deadline = now + _RESULT_ANNOTATION_GRACE_SEC
            if not wait_for_new_frame and fallback is None:
                return None
            limit = min(deadline, annotation_deadline or deadline)
            if now >= limit:
                return fallback
            if self._wait_visual is not None:
                try:
                    await asyncio.wait_for(self._wait_visual(revision), timeout=max(0.001, limit - now))
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(min(_RESULT_POLL_INTERVAL_SEC, limit - now))

def _frame(observation: BrainInput) -> VisualFrameInput | None:
    if observation.image is None or not isinstance(observation.image.value, dict):
        return None
    try:
        return VisualFrameInput.model_validate(observation.image.value)
    except Exception:
        return None


async def _render_result_frame(frame: VisualFrameInput | None) -> str:
    if frame is None:
        return ""
    return (await frame_image_async(frame, variant="annotated", resolution="original")).url


def _annotation_ready(frame: VisualFrameInput | None) -> bool:
    # "unavailable" is the placeholder published before the face pipeline
    # settles; "empty"/"fresh"/"tracked" all mean the annotation landed.
    return frame is not None and str(frame.face_status or "") != "unavailable"


def _render_people_note(frame: VisualFrameInput | None, *, title: str = "当前画面人物") -> str:
    """Structured identities for one frame, appended to every tool result.

    The task brain cannot reliably read the small labels drawn on the pixels;
    this text is the authoritative identity view for its frame. "recent"
    keeps that scoped when a non-image tool reuses the latest frame.
    """

    if frame is None:
        return f"## {title}（系统人脸识别）\n- 暂无可用画面帧，无法确认画面人员\n识别状态：unavailable"
    stamp = (
        f"；画面采集 {frame_clock(frame.source_ts)}"
        if int(frame.source_ts or 0) > 0 else ""
    )
    lines = [f"## {title}（系统人脸识别，仅对此帧有效{stamp}）"]
    status = str(frame.face_status or "unknown")
    faces = list(frame.faces or ())
    if status == "unavailable":
        lines.append("- 人脸识别不可用，不能据此判断在场人员")
    else:
        unknown: list[VisualFaceInput] = []
        for face in faces:
            line = _face_line(face)
            if line is None:
                unknown.append(face)
            else:
                lines.append(line)
        if unknown:
            tracks = [
                str(face.track_id)
                for face in unknown if face.track_id is not None
            ]
            detail = f"（画面轨迹 {'、'.join(tracks)}）" if tracks else ""
            lines.append(f"- {len(unknown)} 人身份未知{detail}")
        elif not faces:
            if status == "empty":
                lines.append("- 本帧未检出人脸")
            elif status == "tracked":
                lines.append("- 本帧无新的人脸识别结果，沿用既有轨迹")
            else:
                lines.append("- 本帧无有效人脸识别结果")
    if status == "empty":
        lines.append("识别状态：empty（未检出人脸不代表画面无人）")
    elif status == "tracked":
        lines.append("识别状态：tracked（沿用既有轨迹，本帧无新识别结果）")
    else:
        age = int(frame.annotation_age_ms or 0)
        lines.append(
            f"识别状态：{status or 'unknown'}"
            + (f"，标注延迟 {age}ms" if age > 0 else "")
        )
    return "\n".join(lines)


def _face_line(face: VisualFaceInput) -> str | None:
    """One identified person; None means the face joins the unknown group."""

    name = _renderable_name(face)
    refs = _face_references(face)
    suffix = f"（{'，'.join(refs)}）" if refs else ""
    status = str(face.identity_status or "")
    if status == "confirmed":
        return f"- {name}：已确认{suffix}" if name else f"- 已确认人物{suffix}"
    if status == "candidate":
        return f"- {name}：候选身份，未确认{suffix}" if name else f"- 候选身份，未确认{suffix}"
    if status == "conflict":
        return f"- 身份冲突，未确认{suffix}"
    return None


def _face_references(face: VisualFaceInput) -> list[str]:
    refs: list[str] = []
    if face.person_id:
        refs.append(f"person_id={face.person_id}")
    if face.track_id is not None:
        refs.append(f"画面轨迹 {face.track_id}")
    return refs


def _renderable_name(face: VisualFaceInput) -> str:
    from main_agent.perception.packager import _renderable_face_name

    return _renderable_face_name(face.display_name, face.person_id)


def _split_data_url(url: str) -> tuple[str, str] | None:
    if not url.startswith("data:") or "," not in url:
        return None
    header, data = url.split(",", 1)
    mime = header[5:].split(";", 1)[0].strip() or "image/jpeg"
    if not data:
        return None
    return mime, data


def _loopback(request: web.Request) -> bool:
    peer = request.remote or ""
    return peer in {"127.0.0.1", "::1"}
