# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections import deque
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Callable, Literal
from uuid import uuid4

from utils.error_capture import capture_agent_error
from utils.observer import emit_event
from utils.serialization import to_jsonable
from main_agent.contracts.output import split_speech_text
from utils.telemetry import (
    InteractionBinding,
    bind_interaction,
    finish_interaction,
    record_llm_observation,
    record_span,
    record_state,
    record_summary,
    reset_interaction,
    start_interaction,
)


RuntimeScope = Literal["interaction", "task", "runtime"]
_current_runtime_turn: ContextVar[str] = ContextVar("runtime_turn_id", default="")


@dataclass(frozen=True)
class RuntimeSignal:
    """Small provider-neutral event exposed by Runtime to observers."""

    kind: str
    timestamp_ms: int
    session_id: str
    scope: RuntimeScope
    turn_id: str = ""
    task_id: str = ""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeTurn:
    id: str
    scope: Literal["interaction", "task"]
    session_id: str
    source: str
    trigger: str
    reason: str
    source_timestamp_ms: int
    task_id: str = ""
    started_timestamp_ms: int = 0
    started_monotonic: float = 0.0
    state_before_ref: str = ""
    input: dict[str, Any] = field(default_factory=dict)
    context_refs: dict[str, Any] = field(default_factory=dict)
    llm_call_id: str = ""
    llm_latency_ms: float = 0.0
    llm_round_count: int = 0
    binding: InteractionBinding | None = None
    runtime_token: Token[str] | None = None


class RuntimeObservability:
    """Runtime-owned event journal and adapter for the existing Monitor.

    It observes facts only. It never schedules a Brain, changes state, or
    executes a tool, so telemetry failure cannot affect agent behavior.
    """

    def __init__(self, *, max_events: int = 2_000) -> None:
        self._events: deque[RuntimeSignal] = deque(maxlen=max(1, max_events))
        self._active: dict[str, RuntimeTurn] = {}
        self._state_provider: Callable[[], dict[str, Any]] | None = None
        self._last_error: dict[str, Any] = {}

    def set_state_provider(self, provider: Callable[[], dict[str, Any]] | None) -> None:
        self._state_provider = provider

    def events(self, *, limit: int | None = None) -> tuple[RuntimeSignal, ...]:
        values = tuple(self._events)
        return values[-limit:] if limit is not None else values

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_turns": [self._turn_payload(turn) for turn in self._active.values()],
            "last_error": dict(self._last_error),
            "event_count": len(self._events),
            "latest_event": (
                to_jsonable(self._events[-1]) if self._events else None
            ),
        }

    def begin_turn(
        self,
        *,
        scope: Literal["interaction", "task"],
        session_id: str,
        source: str,
        trigger: str,
        reason: str,
        source_timestamp_ms: int | None = None,
        task_id: str = "",
        input_data: dict[str, Any] | None = None,
    ) -> RuntimeTurn:
        started_ms = int(time.time() * 1000)
        turn = RuntimeTurn(
            id=f"turn_{uuid4().hex[:16]}",
            scope=scope,
            session_id=str(session_id or "default"),
            source=str(source or "env"),
            trigger=str(trigger or "unknown"),
            reason=str(reason or ""),
            source_timestamp_ms=int(started_ms if source_timestamp_ms is None else source_timestamp_ms),
            task_id=str(task_id or ""),
            input=dict(to_jsonable(input_data or {})),
            started_timestamp_ms=started_ms,
            started_monotonic=time.perf_counter(),
        )
        self._active[turn.id] = turn
        turn.runtime_token = _current_runtime_turn.set(turn.id)
        self._start_monitor_turn(turn)
        self.emit(
            "turn_started",
            scope=turn.scope,
            turn_id=turn.id,
            task_id=turn.task_id,
            session_id=turn.session_id,
            data={
                "source": turn.source,
                "trigger": turn.trigger,
                "reason": turn.reason,
                "source_timestamp_ms": turn.source_timestamp_ms,
                "input": turn.input,
            },
        )
        return turn

    def _start_monitor_turn(self, turn: RuntimeTurn) -> None:
        try:
            turn.binding = bind_interaction(
                interaction_id=turn.id,
                source=_monitor_source(turn),
                session_id=turn.session_id,
            )
            turn.state_before_ref = record_state(
                self._state(phase="started", turn=turn),
                reason=f"{turn.scope}_started",
            )
            start_interaction({
                "interaction_id": turn.id,
                "source": _monitor_source(turn),
                "task_id": turn.task_id,
                "trigger_kind": turn.trigger,
                "trigger_event_id": str(turn.input.get("input_id") or ""),
                "trigger_reason": turn.reason,
                "source_timestamp_ms": turn.source_timestamp_ms,
                "started_timestamp_ms": turn.started_timestamp_ms,
                "state_before_ref": turn.state_before_ref,
                "input": _monitor_input(turn),
            })
        except Exception:
            pass

    def context_built(
        self,
        turn: RuntimeTurn,
        *,
        messages: tuple[Any, ...] | list[Any],
        manifest: dict[str, Any],
        duration_ms: float,
    ) -> None:
        turn.context_refs = dict(to_jsonable(manifest))
        self.emit(
            "context_built",
            scope=turn.scope,
            turn_id=turn.id,
            task_id=turn.task_id,
            session_id=turn.session_id,
            data={
                "duration_ms": round(max(0.0, duration_ms), 3),
                "message_count": len(messages),
                "context_refs": turn.context_refs,
            },
        )
        try:
            record_span(
                "brain.context_compile",
                duration_ms,
                attributes={
                    "message_count": len(messages),
                    "scope": turn.scope,
                    "task_id": turn.task_id,
                    "memory_read_id": str(manifest.get("memory_read_id") or ""),
                },
            )
        except Exception:
            pass

    def visual_finished(self, *, messages, response, duration_ms, manifest, error=None, model="") -> str:
        """Use the same queued, media-deduplicated artifacts as other brains."""
        return record_llm_observation(
            component="visual_brain", tag="observation", purpose="visual_observation",
            messages=messages, response_text=str(getattr(response, "text", "") or ""),
            tool_calls=getattr(response, "tool_calls", None), reasoning_text="",
            provider=str(getattr(response, "provider", "") or ""),
            model=str(getattr(response, "model", "") or model), latency_ms=duration_ms,
            usage=getattr(response, "usage", None), ok=error is None,
            error=f"{type(error).__name__}: {error}" if error is not None else "",
            context_manifest=manifest, span_name="llm.visual_observation",
            span_attributes={"scope": "visual", "frame_count": len(manifest.get("frames", ()))},
        )

    def llm_finished(
        self,
        turn: RuntimeTurn,
        *,
        messages: tuple[Any, ...] | list[Any],
        response: Any | None,
        duration_ms: float,
        error: BaseException | None = None,
    ) -> None:
        provider = str(getattr(response, "provider", "") or "")
        model = str(getattr(response, "model", "") or "")
        response_text = str(getattr(response, "text", "") or "")
        tool_calls = getattr(response, "tool_calls", None)
        usage = dict(getattr(response, "usage", {}) or {})
        error_text = str(error) if error is not None else ""
        stream_metrics = dict(
            getattr(response, "raw", {}).get("stream_metrics", {})
            if response is not None else getattr(error, "stream_metrics", {})
        )
        turn.llm_latency_ms += max(0.0, duration_ms)
        turn.llm_round_count += 1
        try:
            turn.llm_call_id = record_llm_observation(
                component=f"{turn.scope}_brain",
                tag="decision",
                purpose="decision",
                messages=list(messages),
                response_text=response_text,
                tool_calls=tool_calls,
                reasoning_text=str(getattr(response, "reasoning_content", "") or ""),
                provider=provider,
                model=model,
                latency_ms=duration_ms,
                usage=usage,
                ok=error is None,
                error=error_text,
                context_manifest=turn.context_refs,
                span_name="llm.decision",
                span_attributes={
                    "message_count": len(messages),
                    "scope": turn.scope,
                    "task_id": turn.task_id,
                    **stream_metrics,
                },
            )
        except Exception:
            pass
        self.emit(
            "llm_completed" if error is None else "llm_failed",
            scope=turn.scope,
            turn_id=turn.id,
            task_id=turn.task_id,
            session_id=turn.session_id,
            data={
                "call_id": turn.llm_call_id,
                "provider": provider,
                "model": model,
                "duration_ms": round(max(0.0, duration_ms), 3),
                "usage": usage,
                "text": response_text,
                "tool_calls": to_jsonable(tool_calls or ()),
                "error": error_text,
                "stream_metrics": stream_metrics,
            },
        )

    def finish_turn(
        self,
        turn: RuntimeTurn,
        *,
        outcomes: tuple[Any, ...] = (),
        status: str = "completed",
        error: BaseException | None = None,
        cancellation_reason: str = "",
    ) -> None:
        finished_ms = int(time.time() * 1000)
        calls, results, final_text, final_action = _outcome_details(outcomes)
        if status == "completed" and final_action == "silent":
            status = "silent"
        error_id = ""
        if error is not None:
            try:
                error_id = capture_agent_error(
                    node=f"runtime.{turn.scope}_turn",
                    operation="run_turn",
                    component="runtime",
                    exc=error,
                    impact="turn_failed",
                    handled=True,
                    extra={"turn_id": turn.id, "task_id": turn.task_id},
                )
            except Exception:
                pass
            self._last_error = {
                "turn_id": turn.id,
                "task_id": turn.task_id,
                "type": type(error).__name__,
                "message": str(error),
                "timestamp_ms": finished_ms,
            }
        self._active.pop(turn.id, None)
        state_after_ref = ""
        try:
            state_after_ref = record_state(
                self._state(phase=status, turn=turn),
                reason=f"{turn.scope}_{status}",
            )
        except Exception:
            pass
        self.emit(
            "turn_finished",
            scope=turn.scope,
            turn_id=turn.id,
            task_id=turn.task_id,
            session_id=turn.session_id,
            data={
                "status": status,
                "cancellation_reason": cancellation_reason,
                "duration_ms": round((time.perf_counter() - turn.started_monotonic) * 1000, 3),
                "final_action": final_action,
                "final_text": final_text,
                "tool_calls": calls,
                "tool_outcomes": results,
                "error_id": error_id,
                "error": str(error) if error is not None else "",
            },
        )
        self._finish_monitor_turn(
            turn,
            finished_ms=finished_ms,
            status=status,
            calls=calls,
            results=results,
            final_action=final_action,
            final_text=final_text,
            state_after_ref=state_after_ref,
            error=error,
            error_id=error_id,
            outcomes=outcomes,
            cancellation_reason=cancellation_reason,
        )
        if turn.binding is not None:
            try:
                reset_interaction(turn.binding)
            except Exception:
                pass
            turn.binding = None
        if turn.runtime_token is not None:
            try:
                _current_runtime_turn.reset(turn.runtime_token)
            except Exception:
                pass
            turn.runtime_token = None

    def _finish_monitor_turn(
        self,
        turn: RuntimeTurn,
        *,
        finished_ms: int,
        status: str,
        calls: list[dict[str, Any]],
        results: list[dict[str, Any]],
        final_action: str,
        final_text: str,
        state_after_ref: str,
        error: BaseException | None,
        error_id: str,
        outcomes: tuple[Any, ...],
        cancellation_reason: str = "",
    ) -> None:
        try:
            finish_interaction({
                "interaction_id": turn.id,
                "source": _monitor_source(turn),
                "task_id": turn.task_id,
                "started_timestamp_ms": turn.started_timestamp_ms,
                "finished_timestamp_ms": finished_ms,
                "duration_ms": max(0, finished_ms - turn.started_timestamp_ms),
                "status": status,
                "cancellation_reason": cancellation_reason,
                "final_action": final_action,
                "output_action": final_action,
                "final_text": final_text,
                "decision_reason": turn.reason,
                "primary_tool": _primary_tool(calls),
                "tool_calls": calls,
                "tool_outcomes": results,
                "tool_rounds": _tool_rounds(outcomes),
                "execution_status": str(results[-1].get("status") or status) if results else status,
                "context_refs": turn.context_refs,
                "llm_latency_ms": round(turn.llm_latency_ms, 3),
                "llm_round_count": turn.llm_round_count,
                "memory_search_count": sum(call.get("name") == "memory_search" for call in calls),
                "state_before_ref": turn.state_before_ref,
                "state_after_ref": state_after_ref,
                "error_id": error_id,
                "error_type": type(error).__name__ if error is not None else "",
                "error": str(error) if error is not None else "",
            })
        except Exception:
            pass

    def emit(
        self,
        kind: str,
        *,
        scope: RuntimeScope = "runtime",
        session_id: str = "default",
        turn_id: str = "",
        task_id: str = "",
        data: dict[str, Any] | None = None,
    ) -> None:
        payload = dict(to_jsonable(data or {}))
        signal = RuntimeSignal(
            kind=str(kind or "event"),
            timestamp_ms=int(time.time() * 1000),
            session_id=str(session_id or "default"),
            scope=scope,
            turn_id=str(turn_id or _current_runtime_turn.get() or ""),
            task_id=str(task_id or ""),
            data=payload,
        )
        self._events.append(signal)
        try:
            emit_event("runtime", signal.kind, {
                "scope": signal.scope,
                "turn_id": signal.turn_id,
                "task_id": signal.task_id,
                "session_id": signal.session_id,
                **payload,
            })
        except Exception:
            pass

    def gate_call(self, record: dict[str, Any]) -> None:
        """Record one input-gate routing attempt as its own monitor interaction.

        The gate runs in the observation loop, outside any turn binding, so a
        bare LLM observation would carry no interaction_id and never surface
        next to the interactions in the monitor. Each attempt therefore gets
        a synthetic ``gate_*`` interaction: start → LLM observation → finish
        under one binding, so the gate's input, output and latency are shown
        in the same interaction list as the decision turns.
        """

        session_id = str(record.get("session_id") or "default")
        started_ms = int(time.time() * 1000)
        latency_ms = round(max(0.0, float(record.get("latency_ms") or 0.0)), 3)
        action = str(record.get("action") or "defer")
        error = str(record.get("error") or "")
        text = str(record.get("text") or "")
        response_text = str(record.get("response_text") or "")
        gate_id = f"gate_{uuid4().hex[:16]}"
        binding = bind_interaction(interaction_id=gate_id, source="gate", session_id=session_id)
        try:
            try:
                start_interaction({
                    "interaction_id": gate_id,
                    "source": "gate",
                    "task_id": "",
                    "trigger_kind": str(record.get("trigger") or "input_gate"),
                    "trigger_event_id": str(record.get("input_id") or ""),
                    "trigger_reason": "input_gate",
                    "source_timestamp_ms": int(record.get("source_timestamp_ms") or started_ms),
                    "started_timestamp_ms": started_ms,
                    "input": {
                        "transcript": text,
                        "busy": str(record.get("busy") or ""),
                        "deferred": list(record.get("deferred") or ()),
                        "modalities": ["text"] if text.strip() else [],
                    },
                })
            except Exception:
                pass
            try:
                record_llm_observation(
                    component="interaction_gate",
                    tag="gate",
                    purpose="input_routing",
                    messages=list(record.get("messages") or []),
                    response_text=response_text,
                    tool_calls=None,
                    reasoning_text="",
                    provider="",
                    model="",
                    latency_ms=latency_ms,
                    usage={},
                    ok=not error,
                    error=error,
                    context_manifest=None,
                    span_name="llm.gate",
                    span_attributes={
                        "action": action,
                        "scope": "interaction",
                    },
                )
            except Exception:
                pass
            try:
                finish_interaction({
                    "interaction_id": gate_id,
                    "source": "gate",
                    "started_timestamp_ms": started_ms,
                    "finished_timestamp_ms": int(time.time() * 1000),
                    "duration_ms": latency_ms,
                    "status": "error" if error else "completed",
                    "final_action": action,
                    "output_action": action,
                    "final_text": (f"{action}（降级：{error}）" if error else response_text),
                    "decision_reason": "input_gate",
                    "execution_status": "error" if error else "completed",
                    "llm_latency_ms": latency_ms,
                    "llm_round_count": 0 if error else 1,
                    "error": error,
                })
            except Exception:
                pass
            # Inside the binding so the journal event joins the gate
            # interaction's event tab instead of floating unattached.
            self.emit(
                "gate_call",
                scope="interaction",
                session_id=session_id,
                data={
                    "interaction_id": gate_id,
                    "input_id": str(record.get("input_id") or ""),
                    "action": action,
                    "text": text,
                    "busy": record.get("busy"),
                    "deferred": record.get("deferred"),
                    "response_text": response_text,
                    "latency_ms": latency_ms,
                    "error": error or None,
                },
            )
        finally:
            try:
                reset_interaction(binding)
            except Exception:
                pass

    def summary_committed(self, summary: Any) -> None:
        refs = getattr(summary, "refs", {}) or {}
        call_id = str(refs.get("monitor_llm_call_id") or "")
        payload = {
            "summary_id": str(getattr(summary, "segment_id", "") or ""),
            "session_id": str(getattr(summary, "session_id", "") or "default"),
            "start_ms": int(getattr(summary, "start_ms", 0) or 0),
            "end_ms": int(getattr(summary, "end_ms", 0) or 0),
            "summary": str(getattr(summary, "text", "") or ""),
            "summary_source": str(getattr(summary, "source", "") or ""),
            "uncertainty": list(getattr(summary, "uncertainty", ()) or ()),
            "llm_call_id": call_id,
            "input_ref": {"store": "artifacts", "kind": "llm_call", "id": call_id} if call_id else {},
            "memory_persisted": bool(refs.get("memory_persisted", False)),
            "coverage": {
                "start_timestamp_ms": int(refs.get("source_start_ms", getattr(summary, "start_ms", 0)) or 0),
                "end_timestamp_ms": int(refs.get("source_end_ms", getattr(summary, "end_ms", 0)) or 0),
                "source_event_ids": list(refs.get("source_event_ids") or refs.get("event_ids") or ()),
                "event_count": len(refs.get("source_event_ids") or refs.get("event_ids") or ()),
            },
            "error": str(refs.get("summary_error") or ""),
            "refs": to_jsonable(getattr(summary, "refs", {}) or {}),
        }
        self.emit("summary_committed", session_id=payload["session_id"], data=payload)
        try:
            record_summary(payload)
        except Exception:
            pass

    def _state(self, *, phase: str, turn: RuntimeTurn) -> dict[str, Any]:
        state: dict[str, Any] = {}
        if callable(self._state_provider):
            try:
                state = dict(to_jsonable(self._state_provider()))
            except Exception:
                state = {}
        state["brain"] = {
            "phase": phase,
            "scope": turn.scope,
            "current_turn_id": turn.id,
            "task_id": turn.task_id,
            "trigger_kind": turn.trigger,
        }
        return state

    @staticmethod
    def _turn_payload(turn: RuntimeTurn) -> dict[str, Any]:
        return {
            "turn_id": turn.id,
            "scope": turn.scope,
            "task_id": turn.task_id,
            "session_id": turn.session_id,
            "source": turn.source,
            "trigger": turn.trigger,
            "reason": turn.reason,
            "started_timestamp_ms": turn.started_timestamp_ms,
            "input": turn.input,
        }


def _outcome_details(
    outcomes: tuple[Any, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, str]:
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    final_text = ""
    final_action = ""
    for outcome in outcomes:
        output = getattr(outcome, "output", None)
        output_text = str(getattr(output, "text", "") or "").strip()
        if output_text:
            final_text = output_text
            final_action = "text"
        output_calls = tuple(getattr(output, "tool_calls", ()) or ())
        output_results = tuple(getattr(outcome, "results", ()) or ())
        for index, call in enumerate(output_calls):
            call_payload = {
                "call_id": str(getattr(call, "id", "") or ""),
                "name": str(getattr(call, "name", "") or ""),
                "arguments": to_jsonable(getattr(call, "arguments", {}) or {}),
            }
            calls.append(call_payload)
            name = call_payload["name"]
            final_action = name or final_action
            if name == "speak":
                final_text = split_speech_text(call_payload["arguments"].get("text"))[0] or final_text
            result = output_results[index] if index < len(output_results) else None
            if result is not None:
                results.append({
                    "call_id": call_payload["call_id"],
                    "tool_name": name,
                    "status": str(getattr(result, "status", "") or ""),
                    "content": to_jsonable(getattr(result, "content", "")),
                })
    return calls, results, final_text, final_action


def _primary_tool(calls: list[dict[str, Any]]) -> str:
    cognitive = {
        "speak",
        "silent",
        "thinking",
        "task_create",
        "task_manage",
        "task_pause",
        "task_complete",
        "task_fail",
        "stop",
    }
    operational = [str(call.get("name") or "") for call in calls if call.get("name") not in cognitive]
    return operational[-1] if operational else ""


def _tool_rounds(outcomes: tuple[Any, ...]) -> list[dict[str, Any]]:
    rounds: list[dict[str, Any]] = []
    for outcome in outcomes:
        calls, results, _, _ = _outcome_details((outcome,))
        if calls:
            rounds.append({"tool_calls": calls, "outcomes": results})
    return rounds


def _monitor_input(turn: RuntimeTurn) -> dict[str, Any]:
    if turn.scope == "task":
        return {}
    text = str(turn.input.get("text") or "")
    image_ref = str(turn.input.get("frame_ref") or "")
    review = turn.input.get("runtime_review") or {}
    return {
        **{key: turn.input[key] for key in (
            "runtime_review", "primary_reason", "trigger_priority", "input_id",
            "frame_change_reason", "visual_event_id", "visual_call_id", "reminder_occurrence_ids",
            "person_events", "memory_change",
        ) if key in turn.input},
        "transcript": text,
        "speech_start_timestamp_ms": turn.input.get("speech_start_timestamp_ms"),
        "speech_end_timestamp_ms": turn.input.get("speech_end_timestamp_ms"),
        "asr_final_timestamp_ms": turn.input.get("asr_final_timestamp_ms"),
        "scheduling_type": str(turn.input.get("scheduling_type") or ""),
        "capture_id": str(turn.input.get("capture_id") or ""),
        "modalities": [
            modality
            for modality, present in (
                ("audio", turn.trigger == "speech_final"),
                ("image", bool(image_ref or review.get("frame_refs"))),
                ("text", bool(text.strip())),
            )
            if present
        ],
        "image_ref": image_ref,
    }


def _monitor_source(turn: RuntimeTurn) -> str:
    return "task" if turn.scope == "task" else turn.source
