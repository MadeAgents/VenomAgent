# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Public, implementation-free contracts for an embedded agent session."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Protocol

from .perception import CapturePort
from .control import ToolBinding


@dataclass(frozen=True)
class InputPart:
    kind: Literal["text", "image", "audio", "control"]
    payload: Any


@dataclass(frozen=True)
class InputPolicy:
    """Optional overrides applied at input admission, independent of its producer."""

    decision_eligible: bool | None = None
    background_speech: bool | None = None
    retention: Literal["durable", "turn"] | None = None
    text_deduplication: Literal["content", "input_id"] | None = None

    def __post_init__(self) -> None:
        if self.retention not in {None, "durable", "turn"}:
            raise ValueError("unsupported input retention")
        if self.text_deduplication not in {None, "content", "input_id"}:
            raise ValueError("unsupported text deduplication")


@dataclass(frozen=True)
class SessionPolicy:
    input: InputPolicy = field(default_factory=InputPolicy)
    memory_writes: Literal["read_write", "read_only"] = "read_write"

    def __post_init__(self) -> None:
        if self.memory_writes not in {"read_write", "read_only"}:
            raise ValueError("unsupported memory write policy")


@dataclass(frozen=True)
class SessionResources:
    """Factory-owned memory resources; namespace isolates a run without subclasses."""

    maintain_facts: bool = True
    memory_namespace: str | None = None

    def __post_init__(self) -> None:
        if self.memory_namespace is not None and not self.memory_namespace.strip():
            raise ValueError("memory_namespace must be non-empty when specified")


@dataclass(frozen=True)
class SessionInput:
    """One logical input. Sources and streams are logical, not device identities."""

    parts: tuple[InputPart, ...]
    timestamp_ms: int
    source_id: str = "input"
    input_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    policy: InputPolicy | None = None


@dataclass(frozen=True)
class SessionSettings:
    """A settings patch; None leaves a setting unchanged."""

    use_tts: bool | None = None
    asr_enabled: bool | None = None
    proactive_enabled: bool | None = None
    output_voice: str | None = None
    vad_threshold: float | None = None
    thinking_enabled: bool | None = None
    thinking_proactive_enabled: bool | None = None
    thinking_effort: str | None = None
    thinking_budget: int | None = None


@dataclass(frozen=True)
class SessionFeedback:
    kind: Literal["playback", "speech_boundary", "priority_speech", "runtime_state", "runtime_resolved", "device_capabilities"]
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SessionCheckpoint:
    """Opaque, process-local continuation owned by the Agent implementation."""

    session_id: str
    _context: Any = field(default=None, repr=False, compare=False)


class SessionTraceSink(Protocol):
    def emit(self, component: str, event_type: str, payload: dict[str, Any] | None = None) -> None: ...


@dataclass(frozen=True)
class SessionPorts:
    """Host-owned I/O and external tools; contains no algorithm components."""

    capture_ports: tuple[CapturePort, ...] = ()
    tool_bindings: tuple[ToolBinding, ...] = ()
    trace_sink: SessionTraceSink | None = None


@dataclass(frozen=True)
class SessionConfig:
    session_id: str
    storage_root: Path | None = None
    profile: str = "default"
    memory_backend: str = "local"
    use_tts: bool = False
    asr_enabled: bool = False
    proactive_enabled: bool = True
    smoke: bool = False
    allowed_tools: tuple[str, ...] | None = None
    tool_bindings: tuple[ToolBinding, ...] = ()
    monitor_enabled: bool = False
    state_root: Path | None = None
    capability_prompt: str = ""
    context_prompt: str = ""
    capability_profile: str = "default"
    model_type: str = "vl"
    output_voice: str | None = None
    vad_threshold: float | None = None
    checkpoint: SessionCheckpoint | None = None
    persistent_frames: bool = False
    allow_missing_model: bool = False
    policy: SessionPolicy = field(default_factory=SessionPolicy)

    def __post_init__(self) -> None:
        if not self.session_id.strip():
            raise ValueError("session_id must be non-empty")
        if self.checkpoint is not None and self.checkpoint.session_id != self.session_id:
            raise ValueError("checkpoint belongs to another session")


@dataclass(frozen=True)
class SessionEvent:
    seq: int
    kind: str
    timestamp_ms: int
    session_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    output_id: str = ""


class AgentSession(Protocol):
    config: SessionConfig

    async def submit(self, event: SessionInput) -> str: ...
    async def wait_processed(self, correlation_id: str, timeout_sec: float) -> None: ...
    async def barrier(self, timeout_sec: float, *, persist: bool = False) -> None: ...
    def configure(self, settings: SessionSettings) -> None: ...
    async def apply_policy(self, policy: SessionPolicy, timeout_sec: float = 60, *, persist: bool = True) -> None: ...
    async def feedback(self, feedback: SessionFeedback) -> None: ...
    async def cancel(self, reason: str = "user_cancel", *, tasks: bool = True, output: bool = True) -> None: ...
    def snapshot(self, *, include_perception: bool = False) -> dict[str, Any]: ...
    def checkpoint(self) -> SessionCheckpoint: ...
    def events(self, after_seq: int = 0) -> tuple[SessionEvent, ...]: ...
    def stream_events(self) -> AsyncIterator[SessionEvent]: ...
    async def wait(self) -> None: ...
    async def close(self, *, reason: str = "session_close") -> None: ...


class SessionFactory(Protocol):
    async def create(self, config: SessionConfig, *, ports: SessionPorts | None = None) -> AgentSession: ...
    async def close(self) -> None: ...
