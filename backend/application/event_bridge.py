# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Translate algorithm observer events into frontend protocol messages."""

from __future__ import annotations
import asyncio
import base64
import hashlib
import time
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from utils.telemetry import monitor_session, record_span
from main_agent.contracts.session import SessionEvent


# One observer poll drains at most this many events; a saturated batch means
# more are already pending, so the next pass starts without waiting.
_OBSERVER_BATCH_LIMIT = 1000
# Diagnostics use polling. Business output arrives through AgentSession events.
_OBSERVER_POLL_INTERVAL_SEC = 0.005
_event_session: ContextVar[dict] = ContextVar("event_session", default={})


def mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def short_hash(text: str) -> str:
    encoded = str(text or "").encode("utf-8", errors="ignore")
    return hashlib.sha256(encoded, usedforsecurity=False).hexdigest()[:12]


class AgentEventBridge:
    """Observe algorithm events and publish stable backend protocol messages."""

    _PERCEPTION_EVENTS = {
        "realtime_asr_result",
        "realtime_asr_error",
        "realtime_asr_reconnect_failed",
        "user_event",
        "realtime_speech_started",
        "realtime_speech_stopped",
    }
    _BRAIN_STATUS_EVENTS = {
        "context_built",
        "brain_error",
        "brain_silent",
        "task_received",
        "agent_tool_call",
        "agent_tool_error",
        "agent_loop_interrupted",
        "agent_loop_max_iterations",
        "agent_loop_error",
        "agent_loop_no_tool_call",
    }
    _RUNTIME_STATUS_EVENTS = {
        "asr_notice",
        "turn_started",
        "context_built",
        "llm_failed",
        "turn_finished",
        "task_changed",
        "memory_changed",
    }

    def __init__(
        self,
        runtime: Any,
        output_router: Any,
        *,
        emit: Callable[[str, dict[str, Any]], None],
        mission_state_snapshot: Callable[[], dict[str, Any]],
    ) -> None:
        self.runtime = runtime
        self.output_router = output_router
        self.emit = emit
        self.mission_state_snapshot = mission_state_snapshot
        self._last_logged_audio_sentence: tuple[str, Any] | None = None
        self._handlers = {
            **{("perception", name): self._handle_perception for name in self._PERCEPTION_EVENTS},
            **{("brain", name): self._handle_brain_status for name in self._BRAIN_STATUS_EVENTS},
            **{("runtime", name): self._handle_brain_status for name in self._RUNTIME_STATUS_EVENTS},
            ("perception", "face_overlay"): self._handle_face_overlay,
            ("wonderbot", "vl_overlay"): self._handle_vl_overlay,
            ("agent", "vl_overlay"): self._handle_vl_overlay,
            ("brain", "stop_audio"): self._handle_stop_audio,
            ("output", "output_interrupted"): self._handle_stop_audio,
            ("output", "audio_chunk"): self._handle_output_audio_chunk,
            ("output", "audio_end"): self._handle_output_audio_end,
            ("brain", "audio_chunk"): self._handle_brain_audio_chunk,
            ("brain", "dialogue_text"): self._handle_dialogue_text,
            ("output", "dialogue_text"): self._handle_dialogue_text,
            ("output", "dialogue_delta"): self._handle_dialogue_delta,
            ("brain", "dialogue_response"): self._handle_dialogue_response,
            ("runtime", "mission_changed"): self._handle_mission_state,
        }

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        await self.output_router.broadcast({**payload, **_event_session.get()})

    async def _handle_perception(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        await self._broadcast({
            "type": "perception",
            "event_type": ev.get("event_type", ""),
            "payload": payload,
            "created_ts": ev.get("created_ts"),
        })

    async def _handle_face_overlay(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        await self._broadcast({
            "type": "face_overlay", "payload": payload,
            "source_ts": payload.get("source_ts"),
            "image_size": payload.get("image_size") or [],
            "faces": payload.get("faces") or [],
            "created_ts": ev.get("created_ts"),
        })

    async def _handle_vl_overlay(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        await self._broadcast({
            "type": "vl_overlay",
            "payload": payload,
            "target": payload.get("target") or "",
            "bbox": payload.get("bbox") or [],
            "bbox_1000": payload.get("bbox_1000") or [],
            "coord_space": payload.get("coord_space") or "qwen_1000",
            "image_size": payload.get("image_size") or [],
            "media_id": payload.get("media_id") or "",
            "scan_media_ids": payload.get("scan_media_ids") or [],
            "aim_x": payload.get("aim_x"),
            "offset": payload.get("offset"),
            "visible": payload.get("visible"),
            "confidence": payload.get("confidence"),
            "source": payload.get("source") or "vl",
            "reason": payload.get("reason") or "",
            "created_ts": ev.get("created_ts"),
        })

    async def _handle_stop_audio(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        self.emit("ws_stop_audio_broadcast", {
            "component": ev.get("component", ""),
            "reason": payload.get("reason", ""),
            "task_id": payload.get("task_id", ""),
            "client_count": len(self.runtime.clients),
        })
        await self._broadcast({"type": "stop_audio", "payload": payload})

    @staticmethod
    def _audio_chunk_message(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "audio_chunk", "index": payload.get("index", 0),
            "audio_base64": str(payload.get("audio_b64") or ""),
            "text": str(payload.get("text") or ""),
            "task_id": str(payload.get("task_id") or ""),
            "sentence_index": int(payload.get("sentence_index") or 0),
            "streaming": bool(payload.get("streaming")),
        }

    async def _handle_output_audio_end(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        await self._broadcast({
            "type": "audio_end",
            "task_id": str(payload.get("task_id") or ""),
        })

    async def _handle_output_audio_chunk(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        message = self._audio_chunk_message(payload)
        sentence_key = (message["task_id"], payload.get("sentence_index", message["text"]))
        if not message["streaming"] or sentence_key != self._last_logged_audio_sentence:
            self._last_logged_audio_sentence = sentence_key
            print(
                f"[ws] audio_chunk clients={len(self.runtime.clients)} "
                f"task_id={message['task_id']} sentence={message['sentence_index']} "
                f"b64_len={len(message['audio_base64'])} text={message['text'][:40]!r}",
                flush=True,
            )
        created_ts = ev.get("created_ts")
        now_ts = int(time.time() * 1000)
        self.emit("ws_audio_chunk_broadcast", {
            "task_id": message["task_id"], "index": message["index"],
            "text": message["text"], "text_hash": payload.get("text_hash", ""),
            "audio_b64_len": len(message["audio_base64"]),
            "tts_latency_ms": payload.get("tts_latency_ms"),
            "client_count": len(self.runtime.clients), "observer_created_ts": created_ts,
            "observer_to_broadcast_ms": _observer_delay_ms(created_ts, now_ts),
        })
        if created_ts is not None:
            record_span(
                "observer.dispatch", max(0, now_ts - int(created_ts)),
                attributes={"task_id": message["task_id"], "index": message["index"]},
                interaction_id=str(payload.get("interaction_id") or ""),
                source=str(payload.get("source") or ""),
                session_id=str(payload.get("session_id") or ""),
            )
        started = time.perf_counter()
        await self._broadcast(message)
        record_span(
            "websocket.send", (time.perf_counter() - started) * 1000,
            attributes={
                "task_id": message["task_id"], "index": message["index"],
                "client_count": len(self.runtime.clients),
            },
            interaction_id=str(payload.get("interaction_id") or ""),
            source=str(payload.get("source") or ""),
            session_id=str(payload.get("session_id") or ""),
        )

    async def _handle_brain_audio_chunk(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        message = self._audio_chunk_message(payload)
        task = mapping(payload.get("task"))
        context = mapping(task.get("context"))
        created_ts = ev.get("created_ts")
        now_ts = int(time.time() * 1000)
        self.emit("ws_audio_chunk_broadcast", {
            "task_id": message["task_id"], "session_id": task.get("session_id", ""),
            "mode": context.get("proactive"), "index": message["index"],
            "text": message["text"], "text_len": len(message["text"]),
            "text_hash": short_hash(message["text"]),
            "audio_b64_len": len(message["audio_base64"]),
            "client_count": len(self.runtime.clients), "observer_created_ts": created_ts,
            "observer_to_broadcast_ms": _observer_delay_ms(created_ts, now_ts),
        })
        await self._broadcast(message)

    async def _handle_dialogue_delta(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        await self._broadcast({
            "type": "reply", "preview": True, "text": str(payload.get("text") or ""),
            "task_id": str(payload.get("task_id") or ""), "streaming": True,
        })

    async def _handle_dialogue_text(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        component = str(ev.get("component") or "")
        text = str(payload.get("text") or "")
        proactive = _event_proactive(payload)
        self.emit("ws_dialogue_text_broadcast", {
            "component": component, "task_id": payload.get("task_id", ""),
            "text": text, "text_len": len(text), "text_hash": short_hash(text),
            "client_count": len(self.runtime.clients),
        })
        if component == "output":
            interaction_id = str(payload.get("interaction_id") or "")
            await self._broadcast({
                "type": "agent_activity", "activity_id": f"{interaction_id}:speak:{ev.get('seq', 0)}",
                "interaction_id": interaction_id, "tool_call_id": "", "kind": "speak",
                "text": text, "reason": "model_speak", "model_action": "speak",
                "applied_action": "speak", "suppressed": False, "muted": False,
                "created_ts": ev.get("created_ts"), "proactive": proactive,
            })
            return
        await self._broadcast({
            "type": "reply", "text": text, "task_id": payload.get("task_id", ""),
            "preview": True, "audio_base64": "", "silent": False,
            "latency_ms": 0, "proactive": proactive,
        })

    async def _handle_dialogue_response(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        del ev
        response = mapping(payload.get("response"))
        task = mapping(payload.get("task"))
        await self._broadcast({
            "type": "reply", "text": response.get("text", ""),
            "task_id": task.get("task_id", ""), "preview": False,
            "audio_base64": response.get("audio_base64", ""),
            "silent": bool(payload.get("silent") or response.get("action") == "silent"),
            "latency_ms": payload.get("latency_ms", 0), "proactive": _event_proactive(payload),
        })

    async def _handle_brain_status(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        event_type = str(ev.get("event_type") or "")
        message = {
            "type": "brain_status",
            "event_type": event_type,
            "payload": payload,
        }
        await self._broadcast(message)

    async def _handle_mission_state(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        sessions = getattr(self.output_router, "sessions", None)
        entry = sessions.entries.get(str(payload.get("session_id") or "default")) if sessions is not None else None
        snapshot = (lambda: entry.session.snapshot()["missions"]) if entry is not None and entry.session is not None else self.mission_state_snapshot
        mission_state = mapping(payload.get("mission_state")) or snapshot()
        await self._broadcast({
            "type": "mission_state", **mission_state,
            "interaction_id": str(payload.get("interaction_id") or payload.get("trigger_id") or ""),
            "created_ts": ev.get("created_ts"),
        })

    async def dispatch_session(self, event: SessionEvent, generation: int) -> None:
        """Adapt public Agent output to the current frontend wire messages."""
        names = {"text": "dialogue_text", "text_delta": "dialogue_delta", "audio": "audio_chunk",
                 "audio_end": "audio_end", "output_interrupted": "output_interrupted"}
        name = names.get(event.kind)
        if name is None:
            return
        payload = dict(event.payload)
        if event.kind == "audio":
            payload["audio_b64"] = base64.b64encode(payload.pop("data")).decode("ascii")
        await self.dispatch({"component": "output", "event_type": name,
            "created_ts": event.timestamp_ms, "payload": {**payload,
                "session_id": event.session_id, "_session_generation": generation}})

    async def dispatch(self, ev: dict[str, Any]) -> None:
        if mapping(ev.get("payload")).get("_session_business_event"):
            return  # The independent session event stream already delivers this output.
        key = (str(ev.get("component") or ""), str(ev.get("event_type") or ""))
        handler = self._handlers.get(key)
        if handler is None and (key[1] == 'error' or key[1].endswith(('_error', '_failed'))
                                or (key[0] == 'tool_dispatch' and key[1].startswith('dispatch_'))):
            handler = self._handle_runtime_event
        if handler is not None:
            payload = mapping(ev.get("payload"))
            identity = {key: payload[key] for key in ("session_id", "_session_generation") if key in payload}
            payload = {key: value for key, value in payload.items() if not key.startswith("_session_")}
            token = _event_session.set(identity)
            try:
                with monitor_session(str(payload.get("session_id") or "default")):
                    await handler({**ev, "payload": payload}, payload)
            finally:
                _event_session.reset(token)

    async def _handle_runtime_event(self, ev: dict[str, Any], payload: dict[str, Any]) -> None:
        await self._broadcast({'type': 'runtime_event', 'component': ev.get('component'),
                               'event_type': ev.get('event_type'), 'payload': payload})

    async def observe(self) -> None:
        last_seq = 0
        while self.runtime.running:
            observer = self.runtime.observer
            if observer is None:
                await asyncio.sleep(0.2)
                continue
            events = observer.snapshot_after(
                after_seq=last_seq,
                limit=_OBSERVER_BATCH_LIMIT,
            )
            if events and last_seq and int(events[0]["seq"]) > last_seq + 1:
                self.emit("observer_gap", {
                    "previous_seq": last_seq,
                    "first_available_seq": int(events[0]["seq"]),
                    "dropped_events": int(events[0]["seq"]) - last_seq - 1,
                })
            for ev in events:
                last_seq = int(ev["seq"])
                await self.dispatch(ev)
            await asyncio.sleep(
                0
                if len(events) >= _OBSERVER_BATCH_LIMIT
                else _OBSERVER_POLL_INTERVAL_SEC
            )


def _observer_delay_ms(created_ts: Any, now_ts: int) -> int | None:
    return now_ts - int(created_ts) if created_ts is not None else None


def _event_proactive(payload: dict[str, Any]) -> bool:
    task = mapping(payload.get("task"))
    return bool(mapping(task.get("context")).get("proactive"))
