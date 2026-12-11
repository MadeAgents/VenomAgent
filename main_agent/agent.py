# Copyright 2026 OPPO

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from main_agent.contracts import CapturePort, OutputPort, ToolResult
from providers.llm import LLMClient, create_gate_client_from_env, create_visual_client_from_env
from config import embodiment_id, load_control_config, load_runtime_config
from main_agent.tools.dispatch import ToolDispatcher
from main_agent.outbound import TTSController
from main_agent.brain.task import TaskBrainRunner, TaskContextBuilder, TaskDecisionEngine
from main_agent.brain.task.pi_agent import PiTaskBrainRunner, ResultFrameCache, task_agent_enabled
from main_agent.brain.interaction import (
    EchoGuard,
    InputGate,
    InteractionBrainService,
    InteractionContextBuilder,
    InteractionDecisionEngine,
)
from main_agent.memory import MemoryService
from main_agent.memory.contracts import MemoryBackendPort
from main_agent.memory.timeout import hard_timeout
from main_agent.runtime import (
    AgentRuntime,
    DeferredBoard,
    ObservationHub,
    PlanBoard,
    RuntimeControl,
    RuntimeIngress,
    RuntimeObservability,
    RuntimeState,
    RuntimeTimeline,
    RuntimeViewProvider,
    TaskBoard,
    TaskFrameBoard,
    TaskInbox,
)
from main_agent.runtime.scheduling.dispatch import InteractionDispatch
from main_agent.runtime.scheduling.events import EventRouter
from main_agent.runtime.execution.speech import RuntimeOutputState, RuntimeSpeechOutput, RuntimeSpeechState
from main_agent.runtime.execution.speaker_turn import SpeakerTurnPolicy, UwbSample
from main_agent.skills import (
    SkillRegistry,
    SkillSpec,
    builtin_skills,
    skill_tools,
)
from main_agent.tools import (
    InvocationContext,
    ToolRegistry as UnifiedToolRegistry,
    ToolsRuntime,
    register_sdk_tools,
)
from main_agent.tools.builtins.look_target import LookTarget
from main_agent.tools.builtins import (
    interaction_tools,
    look_target_tool,
    memory_search_tool,
    take_note_tool,
    task_tools,
)
from main_agent.tools.navigation_error import task_tool_error
from main_agent.tools.provider import BoundToolProvider
from main_agent.memory.storage.frames import FrameStore, create_frame_store_from_env
from main_agent.memory.people.inference import PersonIdentityService
from main_agent.outbound.audio import AgentAudioOutput
from main_agent.runtime.content.work.mission import MissionStore
from main_agent.runtime.content.work.reminder import ReminderStore
from main_agent.runtime.content.paths import (
    agent_state_path,
    mission_state_path,
    reminder_state_path,
)
from main_agent.perception.plane import PerceptionPlane
from main_agent.brain.visual import VisualBrain
from main_agent.brain.todo import TodoBrain
from main_agent.perception.face import FaceProcessor
from utils.error_capture import install_agent_error_capture
from utils.observer import TraceObserver, emit_event


SUPPORTED_OUTPUT_VOICES = {"Ethan", "Maia", "Dylan", "Peter", "Kiki", "Jada", "Nofish"}


def _new_offloop_executor() -> ThreadPoolExecutor:
    worker_count = max(1, int(os.environ.get("VENOM_OFFLOOP_WORKERS", "3") or 3))
    return ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="venom-offloop",
    )


# Candidate names for the device stop tool that the stop-word fast path
# dispatches by default (hard "stop" outranks "soft_stop"). These stay
# model-visible; the fast path journals its own turn so the model knows the
# stop already ran and won't double-call them in the same turn.
_DEVICE_STOP_TOOL_CANDIDATES = ("stop", "soft_stop")


def _memory_summary_max_age_sec() -> float:
    try:
        return max(0.0, float(os.environ.get(
            "MEMORY_SEGMENT_SUMMARY_MAX_AGE_SEC",
            "600",
        )))
    except (TypeError, ValueError):
        return 600.0


class MainAgent:
    """Main agent wired through the modular Interaction/Task runtime."""

    def __init__(
        self,
        *,
        memory_fetcher: MemoryBackendPort,
        llm_client: Optional[LLMClient] = None,
        capture_ports: tuple[CapturePort, ...],
        tool_dispatcher: ToolDispatcher | None = None,
        tts_controller: TTSController | None = None,
        output_port: OutputPort | None = None,
        capability_prompt: str = "",
        device_prompt: str = "",
        device_id: str = "browser",
        on_face_annotation: Any | None = None,
        on_asr_signal: Any | None = None,
        observer: Optional[TraceObserver] = None,
        proactive_enabled: bool | None = None,
        use_tts: bool | None = None,
        output_voice: str | None = None,
        model_type: str = "vl",
        thinking_enabled: bool | None = None,
        thinking_proactive_enabled: bool | None = None,
        thinking_effort: str = "",
        thinking_budget: int | None = None,
        face_use_tracker: bool | None = None,
        use_agent_loop: bool | None = None,
        frame_store: FrameStore | None = None,
        asr_enabled: bool | None = None,
        decision_tools_whitelist: tuple[str, ...] | None = None,
        interaction_prompt_addendum: str = "",
        perception_input_metadata: dict[str, Any] | None = None,
        session_id: str | None = None,
        state_root: str | Path | None = None,
        retained_context: dict[str, Any] | None = None,
        manage_executor: bool = True,
    ):
        del thinking_enabled, thinking_proactive_enabled, thinking_effort, thinking_budget, use_agent_loop
        if memory_fetcher is None:
            raise ValueError("MainAgent requires memory_fetcher")
        if not capture_ports:
            raise ValueError("MainAgent requires at least one capture port")
        capture_session_ids = {
            str(getattr(port, "source_id", "") or "").strip()
            for port in capture_ports
            if str(getattr(port, "source_id", "") or "").strip()
        }
        self._session_id = (
            next(iter(capture_session_ids))
            if len(capture_session_ids) == 1
            else str(device_id or "default")
        )
        if session_id is not None:
            self._session_id = session_id
        self._manage_executor = manage_executor
        retained_context = retained_context or {}
        scoped_root = Path(state_root) if state_root is not None else None
        if scoped_root is not None:
            scoped_root.mkdir(parents=True, exist_ok=True)
        def work_path(name: str) -> Path:
            return scoped_root / name if scoped_root is not None else agent_state_path(name)
        install_agent_error_capture()
        runtime_config = load_runtime_config()
        control_config = load_control_config()
        if proactive_enabled is None:
            proactive_enabled = runtime_config.proactive_enabled
        if use_tts is None:
            use_tts = control_config.tts.enabled
        del face_use_tracker
        self._event_q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._llm_client = llm_client
        self.observer = observer
        self._proactive_enabled = proactive_enabled
        self._use_tts = bool(use_tts)
        self._output_voice = output_voice or control_config.tts.voice
        if self._output_voice not in SUPPORTED_OUTPUT_VOICES:
            self._output_voice = "Ethan"
        self._model_type = model_type
        self._closed = False
        tts_voice = self._output_voice if self._output_voice in SUPPORTED_OUTPUT_VOICES else "Ethan"
        self._tool_dispatcher = tool_dispatcher or ToolDispatcher(observer=observer)
        self._tts_controller = tts_controller or TTSController.create(enabled=self._use_tts, voice=tts_voice)
        self._tts = self._tts_controller.provider
        self._use_tts = self._tts_controller.enabled

        self._reminder_store = ReminderStore(scoped_root / "reminders.json" if scoped_root else reminder_state_path())
        self._mission_store = MissionStore(scoped_root / "missions.json" if scoped_root else mission_state_path())
        self.task_board = retained_context.get("tasks") or TaskBoard(work_path("tasks.json"))
        # One RuntimeState for body-state waits, speaker-turn gates, and AgentRuntime.
        body_state_event = asyncio.Event()
        runtime_state = RuntimeState(self.task_board, on_body_state_change=body_state_event.set)
        self._speaker_turn_policy = None
        if task_agent_enabled() and any(binding.spec.moves_body for binding in self._tool_dispatcher.bindings.all()):
            uwb_port = next((port for port in capture_ports if callable(getattr(port, "latest_uwb", None))), None)
            if uwb_port is not None:
                def latest_uwb_sample() -> UwbSample | None:
                    raw = uwb_port.latest_uwb()
                    if not isinstance(raw, dict):
                        return None
                    return UwbSample(
                        available=raw.get("available") is True,
                        angle_deg=raw.get("raw_angle_deg"),
                        received_at_ms=int(raw.get("received_at_ms") or 0),
                    )
                self._speaker_turn_policy = SpeakerTurnPolicy(
                    self.task_board,
                    lambda: runtime_state.snapshot().user_speaking,
                    latest_uwb_sample,
                )
        self.plan_board = retained_context.get("plans") or PlanBoard()
        brain_input_config = runtime_config.brain_input
        self.observation_hub = retained_context.get("observations") or ObservationHub(
            visual_window_size=brain_input_config.visual_buffer.max_frames,
            retained_visual_size=(
                brain_input_config.interaction.retained_history_frames
            ),
            retained_visual_policy=brain_input_config.interaction.context_cache.policy,
            retained_visual_keep=brain_input_config.interaction.context_cache.keep_images,
        )
        self.task_inputs = retained_context.get("task_inputs") or TaskInbox(self.task_board)
        self.task_frames = retained_context.get("task_frames") or TaskFrameBoard(self.task_board, self.observation_hub)
        self._audio_output = AgentAudioOutput(
            observer=observer,
            tts=self._tts,
            use_tts=self._use_tts,
            output_port=output_port,
        )
        self._frame_store = frame_store or create_frame_store_from_env()
        self.memory = MemoryService(
            memory_fetcher,
            llm_client=llm_client,
            frame_store=self._frame_store,
            summary_max_age_sec=_memory_summary_max_age_sec(),
            spool_path=work_path("memory_spool.json"),
        )
        self._identity_service = (
            PersonIdentityService(
                llm_client=llm_client,
                # MemoryService gives identity persistence its own durable
                # queue and breaker so segment pressure cannot suppress it.
                memory=self.memory,
                observer=observer,
            )
            if llm_client is not None
            else None
        )
        self.memory.set_identity_service(self._identity_service)
        identity_disabled_reason = ""
        if llm_client is None:
            identity_disabled_reason = "missing_llm_client"
        emit_event(
            "memory",
            "person_identity_channel_ready",
            {
                "enabled": self._identity_service is not None,
                "reason": identity_disabled_reason,
                "evidence_mode": "image_asr_face_v1",
                "audio_included": False,
                "multi_person_supported": True,
            },
            observer=observer,
        )

        self.skill_registry = SkillRegistry()
        self.skill_registry.register_many(builtin_skills())
        self.tools_registry = UnifiedToolRegistry()
        from main_agent.tools.builtins.environment import environment_tools
        from main_agent.tools.builtins.runtime import runtime_tools
        self.tools_registry.register_many(environment_tools())
        self.tools_registry.register_many(runtime_tools(lambda: getattr(self, "runtime", None)))
        # Every spoken output — interaction answers, task reports, fixed acks —
        # funnels through one on_speak wrapper that arms the echo guard.
        self._echo_guard = EchoGuard()
        self.tools_registry.register_many(
            interaction_tools(
                self.task_board,
                mission_store=self._mission_store,
                reminder_store=self._reminder_store,
                task_inputs=self.task_inputs,
                task_frames=self.task_frames,
                output_state=runtime_state,
                on_speak=self._speak_with_echo_note,
                on_interrupt=self._audio_output.interrupt,
                on_speech_control=self._set_speech_control,
                # Device stop precedence: a registered device stop tool is
                # the authoritative stop; the built-in default serves only
                # when the device declares none. Declaration changes rebuild
                # the agent, so this snapshot stays consistent.
                on_device_stop=(
                    self._dispatch_device_stop
                    if self._device_stop_tool_name() is not None
                    else None
                ),
                speaker_turn_policy=self._speaker_turn_policy,
            )
        )
        # The thinking scratchpad is deliberately not registered: both
        # brains must answer from their context in one pass, and any extra
        # cognitive round would add a serial LLM round trip.
        memory_search_enabled = runtime_config.memory_search_enabled or (
            decision_tools_whitelist is not None
            and "memory_search" in {
                str(name).strip() for name in decision_tools_whitelist
            }
        )
        if memory_search_enabled:
            self.tools_registry.register_builtin(memory_search_tool(self.memory))
        self.look_target = LookTarget()
        self.tools_registry.register_builtin(look_target_tool(self.look_target))
        self.tools_registry.register_builtin(take_note_tool(self.memory, task_board=self.task_board))
        self.tools_registry.register_many(task_tools(self.task_board, plan_board=self.plan_board))
        if task_agent_enabled():
            self.tools_registry.register_many(skill_tools(self.skill_registry))
        self._bound_tools = BoundToolProvider(
            self._tool_dispatcher, exclude=(spec.name for spec in self.tools_registry.all_specs() if spec.implemented),
            format_error=task_tool_error,
        )
        register_sdk_tools(self.tools_registry, self._bound_tools)
        self.tools_runtime = ToolsRuntime(self.tools_registry)
        allowed_tools: frozenset[str] | None = None
        if decision_tools_whitelist is not None:
            allowed = {str(name).strip() for name in decision_tools_whitelist}
            available = {spec.name for spec in self.tools_registry.all_specs()}
            unknown = sorted(allowed - available)
            if unknown:
                raise ValueError(
                    "unknown decision tools in whitelist: "
                    + ", ".join(unknown)
                )
            if not allowed:
                raise ValueError("decision_tools_whitelist selected no tools")
            allowed_tools = frozenset(allowed)

        self.runtime_control = RuntimeControl(self.tools_runtime)
        self._bound_tools.late_result_sink = self.runtime_control.record_late_result
        runtime_observability = RuntimeObservability()
        events = EventRouter()
        async def read_content(source, query=None):
            return await self.runtime.views.read(source, query)
        timeline = retained_context.get("timeline") or RuntimeTimeline()
        self._search_timeline = timeline
        self.deferred_board = DeferredBoard()
        from main_agent.runtime.content.store import ContentStore
        from main_agent.runtime.context import RuntimeContext
        from main_agent.prompts import get_agent_prompt
        content = ContentStore(self.task_board, self.observation_hub, timeline, runtime_state,
            plans=self.plan_board, missions=self._mission_store, reminders=self._reminder_store,
            inputs=self.task_inputs, frames=self.task_frames, deferred=self.deferred_board,
            tools=self.runtime_control.history, agent=get_agent_prompt())
        views = RuntimeContext(RuntimeViewProvider(content), self.memory)
        if task_agent_enabled():
            from main_agent.memory.task_input_context import TaskInputContext
            result_frames = ResultFrameCache()
            self.task_brain = PiTaskBrainRunner(
                self.task_board,
                self.tools_registry,
                self.runtime_control,
                runtime_observability,
                subscribe=events.subscribe,
                read=read_content,
                visual_revision=lambda: self.observation_hub.visual_revision,
                wait_visual=self.observation_hub.wait_visual,
                subscribed_context=self._task_subscribed_context,
                agent_prompt=views.agent_prompt,
                capability_prompt=capability_prompt,
                device_prompt=device_prompt,
                plan_board=self.plan_board,
                runtime_dir=work_path("pi_runtime"),
                skill_registry=self.skill_registry,
                observations=self.observation_hub, task_inputs=self.task_inputs,
                input_context=TaskInputContext(),
                media_loader=self.memory.media_loader,
                body_state_provider=lambda: runtime_state.snapshot().body_state,
                body_state_event=body_state_event,
                result_frames=result_frames,
                speaker_turn_policy=self._speaker_turn_policy,
                device_stop=self._dispatch_device_stop,
                device_stop_recovery=self._recover_stop,
            )
            self.look_target.bind(recent_frame=result_frames.take)
        else:
            self.task_brain = TaskBrainRunner(
                self.task_board,
                TaskContextBuilder(
                    views,
                    summary_llm=llm_client,
                    capability_prompt=capability_prompt,
                    device_prompt=device_prompt,
                    media_loader=self.memory.media_loader,
                ),
                TaskDecisionEngine(
                    llm_client,
                    self.tools_registry,
                    allowed_tools=allowed_tools,
                ),
                self.runtime_control,
                runtime_observability,
                subscribe=events.subscribe,
                read=read_content,
                observations=self.observation_hub, task_inputs=self.task_inputs,
                visual_revision=lambda: self.observation_hub.visual_revision,
                wait_visual=self.observation_hub.wait_visual,
            )
        self._gate_client = create_gate_client_from_env(fallback=llm_client) if llm_client is not None else None
        self._visual_client = (create_visual_client_from_env()
            if llm_client is not None and brain_input_config.visual.enabled else None)
        dispatch = InteractionDispatch(runtime_observability,
            session_id=self._session_id if session_id is not None else "default",
            cancel=self.runtime_control.cancel)
        output_state = RuntimeOutputState(runtime_state, audio_enabled=lambda: self._audio_output.use_tts)
        output_state.queued_audio = lambda: self._audio_output.has_queued_speech
        speech = RuntimeSpeechState(runtime_state, owner=lambda: dispatch.turn_id,
                                   changed=lambda: self.runtime.record_speech_state())
        speech_output = RuntimeSpeechOutput(self._audio_output, speech)
        self.interaction_brain = InteractionBrainService(
            self.observation_hub,
            self.task_board,
            InteractionContextBuilder(
                views,
                media_loader=self.memory.media_loader,
                visual_frames_per_turn=(
                    brain_input_config.interaction.visual_frames_per_turn
                ),
                visual_frame_max_age_ms=(
                    brain_input_config.visual_buffer.max_age_ms
                ),
                system_prompt_addendum=interaction_prompt_addendum,
                context_cache=brain_input_config.interaction.context_cache,
                retained_history_frames=brain_input_config.interaction.retained_history_frames,
                cache_namespace=lambda: repr((getattr(llm_client, "provider_name", ""),
                    getattr(llm_client, "model", ""), str(getattr(getattr(llm_client, "_client", None), "base_url", "")),
                    tuple(spec.schema_for("interaction") for spec in sorted(
                        self.tools_registry.specs_for("interaction"), key=lambda spec: spec.name)
                        if allowed_tools is None or spec.name in allowed_tools))),
            ),
            InteractionDecisionEngine(
                llm_client,
                self.tools_registry,
                allowed_tools=allowed_tools,
            ),
            self.runtime_control,
            runtime_observability,
            dispatch=dispatch,
            subscribe=events.subscribe,
            reminder_store=self._reminder_store,
            on_interrupt=self._audio_output.interrupt,
            speech_output=speech_output,
            # Busy arbitration must see live playback, not only brain
            # inference: the answer keeps the floor until its audio ends.
            agent_speaking=lambda: output_state.speaking_busy,
            agent_muted=lambda: runtime_state.snapshot().output_muted,
            # Gate evidence: what is being broadcast right now and by which
            # brain, so submit can weigh exactly what it would cut.
            agent_playback=lambda: {
                "text": runtime_state.snapshot().last_agent_text,
                "origin": self._audio_output.playing_origin,
                "status": runtime_state.snapshot().agent_output_status,
                "turn_id": self.runtime.speech.delivery_reference[0],
                "speech_id": self.runtime.speech.delivery_reference[1],
            },
            proactive_enabled=bool(self._proactive_enabled),
            plan_board=self.plan_board,
            on_state_change=lambda **payload: self.runtime.report_state(**payload),
            deferred=self.deferred_board,
            gate=InputGate(self._gate_client) if self._gate_client is not None else None,
            echo=self._echo_guard,
            views=views,
            default_session_id=self._session_id if session_id is not None else "default",
            speaker_turn_policy=self._speaker_turn_policy,
        )
        self.task_board.set_suspend_reason_probe(self._suspend_reason_still_active)
        self.task_board.set_moves_body_probe(self._tool_moves_body)
        self.runtime = AgentRuntime(
            self.task_board,
            self.observation_hub,
            self.interaction_brain,
            self.task_brain,
            self.runtime_control,
            self.memory,
            dispatch=dispatch,
            events=events,
            output=speech_output,
            output_state=output_state,
            speech=speech,
            task_inputs=self.task_inputs,
            task_frames=self.task_frames,
            mission_store=self._mission_store,
            reminder_store=self._reminder_store,
            plan_board=self.plan_board,
            deferred=self.deferred_board,
            observability=runtime_observability,
            timeline=timeline,
            state=runtime_state,
            views=views,
            visual_brain=VisualBrain(
                self._visual_client, views.read, lambda sample: self.runtime.accept_input(sample), runtime_observability,
                subscribe=events.subscribe, selected_content=views.selected_content, agent_prompt=views.agent_prompt,
                visual_frames_per_turn=brain_input_config.interaction.visual_frames_per_turn,
                visual_frame_max_age_ms=brain_input_config.visual_buffer.max_age_ms,
                event_history_limit=brain_input_config.visual.event_history_limit,
                event_history_ttl_sec=brain_input_config.visual.event_history_ttl_sec,
                interval_sec=brain_input_config.visual.interval_sec,
                focused_interval_sec=brain_input_config.visual.focused_interval_sec,
                image_max_side=brain_input_config.visual.image_max_side,
                focused_image_max_side=brain_input_config.visual.focused_image_max_side,
                history_frames_per_source=brain_input_config.visual.history_frames_per_source,
                history_frames_total=brain_input_config.visual.history_frames_total,
                history_max_bytes=brain_input_config.visual.history_max_bytes,
                history_max_age_sec=brain_input_config.visual.history_max_age_sec,
            ) if self._visual_client is not None else None,
            on_speaker_turn_interrupted=self._dispatch_speaker_turn_stop,
            visual_frame_timeout_sec=runtime_config.visual_frame_timeout_sec,
            heartbeat_sec=runtime_config.heartbeat_sec,
            task_review_interval_sec=runtime_config.task_review_interval_sec,
            active_mission_review_interval_sec=runtime_config.active_mission_review_interval_sec,
            interrupt_on_speech_start=runtime_config.interrupt_on_speech_start,
            todo_review_interval_sec=runtime_config.todo_review_interval_sec,
            review_visual_frames=brain_input_config.interaction.visual_frames_per_turn,
            review_visual_max_age_ms=brain_input_config.visual_buffer.max_age_ms,
        )
        if runtime_config.todo_enabled and llm_client is not None:
            self.runtime.event_register("todo.inspect", "定期唤醒 Todo owner 整理待办。",
                {"type": "object", "properties": {}, "additionalProperties": False})
            agenda = TodoBrain(llm_client, views.read_component, self.runtime.subscription_update,
                views.selected_content, session_id=dispatch.session_id,
                agent_prompt=views.agent_prompt, agenda=content.work.agenda,
                visual_max_age_ms=brain_input_config.visual_buffer.max_age_ms,
                interaction_prompt_addendum=interaction_prompt_addendum,
                changed=lambda: self.runtime.content_changed("work", session_id=dispatch.session_id, persisted=False))
            self.runtime.todo_brain = agenda
        self._tool_dispatcher.set_result_sink(self._accept_tool_result)
        self._audio_output.set_runtime(self.runtime)  # type: ignore[arg-type]
        face_processor = FaceProcessor(
            observer=observer,
            on_overlay_callback=(
                on_face_annotation if callable(on_face_annotation) else None
            ),
        )
        self.perception = PerceptionPlane(
            event_q=self._event_q,
            capture_ports=capture_ports,
            embodiment_id=str(device_id or "browser"),
            observer=observer,
            asr_enabled=asr_enabled,
            face_processor=face_processor,
            on_asr_signal=on_asr_signal if callable(on_asr_signal) else None,
            visual_ingress_tracker=self.memory.visual_ingress,
            visual_frame_sink=self.runtime.accept_visual_sample,
            audio_sample_sink=self.runtime.accept_audio_sample,
            input_metadata=perception_input_metadata,
            brain_session_id=session_id,
        )
        self._ingress = RuntimeIngress(self._event_q, self.runtime)

    @property
    def proactive_enabled(self) -> bool:
        return self._proactive_enabled

    def set_proactive_enabled(self, enabled: bool) -> None:
        self._proactive_enabled = bool(enabled)
        self.interaction_brain.set_proactive_enabled(enabled)

    @property
    def use_tts(self) -> bool:
        return self._use_tts

    def set_use_tts(self, use_tts: bool) -> None:
        new_value = bool(use_tts) and self._tts is not None
        self._use_tts = new_value
        self._tts_controller.set_enabled(new_value)
        self._audio_output.set_use_tts(new_value)

    @property
    def output_voice(self) -> str:
        return self._output_voice

    def set_output_voice(self, voice: str) -> None:
        self._output_voice = voice if voice in SUPPORTED_OUTPUT_VOICES else "Ethan"
        try:
            self._tts_controller.set_voice(self._output_voice)
        except Exception:
            pass

    @property
    def thinking_enabled(self) -> bool:
        return False

    @property
    def thinking_proactive_enabled(self) -> bool:
        return False

    def set_thinking_enabled(self, enabled: bool) -> None:
        del enabled

    def set_thinking_proactive_enabled(self, enabled: bool) -> None:
        del enabled

    @property
    def thinking_effort(self) -> str:
        return ""

    def set_thinking_effort(self, effort: str) -> None:
        del effort

    @property
    def thinking_budget(self) -> int | None:
        return None

    def set_thinking_budget(self, budget: int | None) -> None:
        del budget

    def mission_state_snapshot(self) -> dict[str, Any]:
        """Return a JSON-safe snapshot for presentation-layer consumers."""
        mission = self._mission_store.snapshot()
        return mission.model_dump(mode="json")

    def mission_runtime_snapshot(self) -> Any:
        """Expose the current Mission model to backend-owned device tool wiring."""
        return self._mission_store.snapshot()

    def runtime_snapshot(self) -> dict[str, Any]:
        return self.runtime.snapshot()

    async def _task_subscribed_context(self, task_id):
        task = self.task_board.get(task_id)
        if task is None:
            return {}
        return await self.runtime.subscriptions.collect_configured(InvocationContext(
            scope="task", session_id=task.session_id, task_id=task.id))

    async def drain_perception(self) -> None:
        """Wait for accepted capture work to reach the Runtime boundary."""

        await self.perception.drain()

    def is_idle(self) -> bool:
        """Public quiescence view for lifecycle adapters."""

        if not self._event_q.empty():
            return False
        perception = self.perception.snapshot()
        asr = perception.get("asr") if isinstance(perception, dict) else {}
        if isinstance(asr, dict) and int(asr.get("queued_audio") or 0) > 0:
            return False
        runtime = self.runtime.snapshot()
        observations = runtime.get("observations") if isinstance(runtime, dict) else {}
        if isinstance(observations, dict) and int(
            observations.get("queued_events") or 0
        ) > 0:
            return False
        brains = runtime.get("brains") if isinstance(runtime, dict) else {}
        interaction = brains.get("interaction") if isinstance(brains, dict) else {}
        if isinstance(interaction, dict) and (
            interaction.get("decision_active")
            or int(interaction.get("queued_turns") or 0) > 0
            or int(interaction.get("queued_reminder_turns") or 0) > 0
        ):
            return False
        observability = runtime.get("observability") if isinstance(runtime, dict) else {}
        if isinstance(observability, dict) and observability.get("active_turns"):
            return False
        speech = runtime.get("speech") if isinstance(runtime, dict) else {}
        return not bool(
            isinstance(speech, dict)
            and (speech.get("agent_speaking") or speech.get("user_speaking"))
        )

    def register_skills(self, specs: tuple[SkillSpec, ...] | list[SkillSpec]) -> None:
        """Hot-register device or application skills for subsequent turns."""

        self.skill_registry.register_many(specs)

    def unregister_skill_provider(self, provider_id: str) -> tuple[str, ...]:
        """Remove one provider's skills from subsequent model catalogs."""

        return self.skill_registry.unregister_provider(provider_id)

    def report_runtime_state(self, **payload: Any) -> None:
        """Backend/device boundary for explicit operational transitions."""

        self.runtime.report_state(**payload)

    def resolve_runtime_state(self, **payload: Any) -> bool:
        """Resolve an existing backend/device issue, if one is active."""

        return self.runtime.resolve_state(**payload)

    def task_state_snapshot(self) -> list[dict[str, Any]]:
        """Return the minimal shared Task projection for UI/Interaction use."""

        return [task.model_dump(mode="json") for task in self.task_board.snapshot()]

    def mark_agent_audio_started(self, text: str = "", speech_id: str = "") -> None:
        """Record browser-side agent audio playback start."""
        self.runtime.set_agent_speaking(True, text=text, speech_id=speech_id)

    def mark_agent_audio_stopped(self, speech_id: str = "") -> None:
        """Record browser-side agent audio playback completion/stop."""
        self.runtime.set_agent_speaking(False, speech_id=speech_id)

    async def _speak_with_echo_note(
        self, text: str, *, origin: str = "", turn_id: str = "", call_id: str = "",
    ) -> Any:
        """Single broadcast funnel: note what the robot says at the moment
        playback starts — before the microphone can transcribe it back — so
        the interaction gate can drop the echo, then play it."""

        return await self._audio_output.speak(
            text, origin=origin, turn_id=turn_id, call_id=call_id,
            on_start=self._echo_guard.note_output,
        )

    async def _set_speech_control(self, action: str) -> dict[str, bool]:
        muted = str(action or "").strip().lower() == "mute"
        self.runtime.set_output_muted(muted)
        if muted:
            await self._audio_output.interrupt("speech_muted")
        return {"muted": muted}

    async def abort_user_speech(
        self,
        reason: str = "capture_aborted",
        session_id: str | None = None,
    ) -> None:
        """Close capture and Brain input state through PerceptionPlane."""
        await self.perception.abort_speech(
            session_id=str(session_id or self._session_id),
            reason=reason,
        )

    async def finalize_user_speech(
        self,
        reason: str = "capture_finalized",
        session_id: str | None = None,
    ) -> None:
        """Request a lossless ASR boundary without discarding the utterance."""
        await self.perception.finalize_speech(
            session_id=str(session_id or self._session_id),
            reason=reason,
        )

    @property
    def vad_energy_threshold(self) -> float:
        return self.perception.vad_threshold

    def set_vad_energy_threshold(self, threshold: float) -> None:
        self.perception.set_vad_threshold(threshold)

    @property
    def asr_enabled(self) -> bool:
        return bool(self.perception.snapshot()["asr_enabled"])

    def set_asr_enabled(self, enabled: bool) -> None:
        self.perception.set_asr_enabled(enabled)

    async def handle_priority_speech(
        self,
        *,
        action: str,
        capture_id: str,
        session_id: str | None = None,
        timestamp_ms: int | None = None,
        expect_final: bool = True,
    ) -> None:
        await self.perception.handle_priority_speech(
            action=action,
            capture_id=capture_id,
            session_id=str(session_id or self._session_id),
            timestamp_ms=int(timestamp_ms or time.time() * 1000),
            expect_final=expect_final,
        )

    async def start(self) -> None:
        # One bounded pool behind asyncio.to_thread for every off-loop worker
        # (image decode/encode, dedup signatures, TTS synthesis, base64):
        # cv2 releases the GIL so the work parallelizes, while the bound
        # keeps CPU oversubscription and thread growth in check.
        if self._manage_executor:
            self._offloop_executor = _new_offloop_executor()
            asyncio.get_running_loop().set_default_executor(self._offloop_executor)
        workers = [self.perception.run(), self._ingress.run(), self.runtime.run()]
        await asyncio.gather(*workers)

    def session_context(self) -> dict[str, Any]:
        """Retain conversation history after stopping all old runtime workers."""
        return {"tasks": self.task_board, "plans": self.plan_board,
                "observations": self.observation_hub, "timeline": self._search_timeline,
                "task_inputs": self.task_inputs, "task_frames": self.task_frames}

    async def interrupt_output(self, reason: str) -> None:
        await self._audio_output.interrupt(reason)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.perception.close()
        if self._identity_service is not None:
            try:
                await hard_timeout(self._identity_service.close(), 2.0)
            except asyncio.TimeoutError:
                pass
        await self.runtime.close()
        if self._visual_client is not None:
            await self._visual_client.aclose()
            self._visual_client = None
        await self._tool_dispatcher.close()
        self._bound_tools.close()
        await self._mission_store.close()
        await self._frame_store.close()
        self._release_offloop_executor()
        gate_client, self._gate_client = self._gate_client, None
        if gate_client is not self._llm_client:
            close_gate = getattr(gate_client, "aclose", None)
            if callable(close_gate):
                await close_gate()

    async def flush(self) -> None:
        """Persist currently buffered Runtime evidence without closing Agent."""

        await self.runtime.flush()

    def _release_offloop_executor(self) -> None:
        executor = getattr(self, "_offloop_executor", None)
        if executor is None:
            return
        self._offloop_executor = None
        # The loop keeps whatever set_default_executor installed, and callers
        # after close() (memory agent teardown, the next pipeline start) still
        # use asyncio.to_thread — hand it a fresh lazily-threaded pool instead
        # of a shut-down one, or every to_thread dies with "cannot schedule
        # new futures after shutdown" until the next MainAgent.start().
        asyncio.get_running_loop().set_default_executor(_new_offloop_executor())
        executor.shutdown(wait=False, cancel_futures=True)

    async def person_search_context(
        self, *, session_id: str, target: str, person_id: str, identity_store_id: str,
    ) -> dict[str, str]:
        """Give robot search the same bounded memory projection as Interaction."""
        from main_agent.brain.context import identity_labels, memory_message

        memory = await self.runtime.views.read_component("long_term", {
            "query": target,
            "session_id": session_id,
            "now_ms": int(time.time() * 1000),
            "identity_observations": [{
                "person_id": person_id, "identity_store_id": identity_store_id,
            }],
        })
        face_key = f"face:{identity_store_id}:{person_id}"
        subject_id = str((getattr(memory, "face_identity_map", None) or {}).get(face_key) or "")
        candidate_key = subject_id or person_id
        candidate_memory = (getattr(memory, "people", {}) or {}).get(candidate_key)
        focused = replace(
            memory,
            people={candidate_key: candidate_memory} if candidate_memory is not None else {},
            face_identity_map={face_key: subject_id} if subject_id else {},
        )
        rendered = memory_message(
            focused,
            self._search_timeline.summaries(limit=6, session_id=session_id),
            people_labels=identity_labels(focused),
        )
        return {
            "subject_id": subject_id,
            "memory_status": str(getattr(memory, "status", "") or ""),
            "memory_text": str(rendered.content[0].get("text") or "")[:9000],
        }

    def camera_control_snapshot(self) -> dict[str, Any]:
        snapshot = self._tool_dispatcher.snapshot().get("tools", {})
        if isinstance(snapshot, dict):
            for tool in snapshot.values():
                if isinstance(tool, dict) and tool.get("post_action_frame_sync"):
                    return tool
        return {"enabled": False, "busy": False}

    def tool_dispatch_snapshot(self) -> dict[str, Any]:
        return self._tool_dispatcher.snapshot()

    def output_snapshot(self) -> dict[str, Any]:
        return {"tts": self._tts_controller.snapshot()}

    async def _accept_tool_result(self, result: ToolResult) -> None:
        if await self._bound_tools.accept_result(result):
            return
        result_timestamp_ms = result.timestamp_ms or int(time.time() * 1000)
        emit_event("agent", "tool_result", {
            "call_id": result.call_id,
            "tool_name": result.tool_name,
            "status": result.status,
            "content": result.content,
            "details": result.details,
            "error": result.error,
            "session_id": result.session_id,
            "timestamp_ms": result_timestamp_ms,
        }, observer=self.observer)
        await self.runtime.record_control_event({
            "kind": "tool_result",
            "scope": "task",
            "task_id": "",
            "session_id": result.session_id,
            "timestamp_ms": result_timestamp_ms,
            "result": result,
        })

    def _suspend_reason_still_active(self, reason: str) -> bool:
        """Whether a named suspend blocker still holds a device slot."""

        if reason != "sdk_busy":
            return False
        tools = self._tool_dispatcher.snapshot().get("tools") or {}
        return any(
            isinstance(item, dict) and bool(item.get("busy"))
            for item in tools.values()
        )

    def _tool_moves_body(self, name: str) -> bool:
        """Whether the registered tool spec declares body motion."""

        return any(
            spec.name == name and bool(getattr(spec, "moves_body", False))
            for spec in self.tools_registry.all_specs()
        )

    def _device_stop_tool_name(self) -> str | None:
        """Which device-declared tool the stop words dispatch to, if any."""

        # Hard "stop" outranks "soft_stop" when a device declares both.
        return next(
            (
                name
                for name in _DEVICE_STOP_TOOL_CANDIDATES
                if self._tool_dispatcher.has_tool(name)
            ),
            None,
        )

    async def _dispatch_device_stop(self, session_id: str) -> Any:
        """Dispatch the device's registered stop/soft_stop tool, bounded.

        Only wired when the device declared one; the bounded wait plus
        sdk_busy retry lets an in-flight abort free the device's
        concurrency slot first.
        """

        name = self._device_stop_tool_name()
        if name is None:
            return None
        return await self._tool_dispatcher.call_tool(
            name=name,
            arguments={},
            session_id=session_id,
            timeout_sec=20.0,
            busy_retry_sec=1.5,
        )

    async def _recover_stop(self, outcome: Any) -> bool:
        """Ask the bound handler to confirm recovery using host-owned evidence."""
        return await self._tool_dispatcher.wait_for_recovery(outcome)

    async def _dispatch_speaker_turn_stop(self, session_id: str) -> Any:
        """Stop a posture turn without cancelling unrelated tasks."""
        if self._device_stop_tool_name() is not None:
            return await self._dispatch_device_stop(session_id)
        return None

    def bind_look_runtime(
        self,
        *,
        llm_client: Any | None = None,
        vision_provider: Any | None = None,
        progress: Any | None = None,
    ) -> None:
        self.look_target.bind(
            llm_client=llm_client,
            vision_provider=vision_provider,
            progress=progress,
        )
