# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from config import load_project_config


class AudioPreprocessConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    highpass_hz: float = Field(default=80.0, ge=0)
    rms_gate: float = Field(default=0.006, ge=0)
    peak_gate_multiplier: float = Field(default=4.0, ge=1)
    local_vad_enabled: bool = False
    local_vad_mode: int = Field(default=1, ge=0, le=3)
    local_vad_min_ratio: float = Field(default=0.15, ge=0, le=1)
    local_vad_rms_multiplier: float = Field(default=2.0, ge=1)


class QwenAsrConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = "qwen3-asr-flash-realtime"
    url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
    language: str = "zh"


class DoubaoAsrConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
    resource_id: str = "volc.bigasr.sauc.duration"
    language: str | None = None
    connect_timeout_sec: float = Field(default=15.0, ge=5.0)
    hotwords: list[str] = Field(default_factory=list)


class AsrFinalDedupConfig(BaseModel):
    """Drop replayed or stale ASR finals before they reach the gate.

    A stalled provider connection can flush minutes of buffered finals in
    one burst (observed: 13 finals at once, 9 sharing one utterance id),
    burying live commands behind stale replays in the gate queue.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    # Same normalized text delivered within this window counts as a replay.
    duplicate_window_ms: int = Field(default=5_000, ge=0)
    # A final arriving this long after its speech ended is too stale to act on.
    stale_final_ms: int = Field(default=15_000, ge=0)
    # Per-session remembered finals (normalized-text ring buffer).
    capacity: int = Field(default=64, ge=1)


class AsrConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    partial_enabled: bool = False
    # auto: Doubao when its credentials are present, otherwise Qwen realtime on DashScope.
    provider: Literal["auto", "qwen-realtime", "doubao-realtime"] = "auto"
    sample_rate: int = Field(default=16_000, ge=8_000, le=192_000)
    vad_threshold: float = Field(default=0.5, ge=0, le=1)
    silence_duration_ms: int = Field(default=300, ge=100, le=10_000)
    retention_ms: int = Field(default=30_000, ge=1_000)
    pending_timeout_sec: float = Field(default=8.0, gt=0)
    max_utterance_ms: int = Field(default=15_000, ge=1_000)
    session_rotate_sec: float = Field(default=120.0, gt=0)
    delivery_failure_threshold: int = Field(default=3, ge=1)
    active_timeout_sec: float = Field(default=18.0, gt=0)
    finalize_timeout_ms: int = Field(default=2_500, ge=500, le=30_000)
    result_timeout_ms: int = Field(default=8_000, ge=100)
    health_vad_mode: int = Field(default=1, ge=0, le=3)
    health_min_voiced_ms: int = Field(default=200, ge=20, le=1000)
    io_timeout_sec: float = Field(default=5.0, gt=0)
    keepalive_interval_sec: float = Field(default=20.0, gt=0)
    max_reconnect_attempts: int = Field(default=5, ge=0, le=100)
    preprocess: AudioPreprocessConfig = Field(default_factory=AudioPreprocessConfig)
    qwen: QwenAsrConfig = Field(default_factory=QwenAsrConfig)
    doubao: DoubaoAsrConfig = Field(default_factory=DoubaoAsrConfig)
    final_dedup: AsrFinalDedupConfig = Field(default_factory=AsrFinalDedupConfig)


class PerceptionRateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    brain_image_fps: float = Field(default=1.0, gt=0, le=30)
    face_detection_fps: float = Field(default=20.0, gt=0, le=30)


class PerceptionSourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    video_fps: float = Field(default=25.0, gt=0, le=30)


class BrainImageDedupConfig(BaseModel):
    """Detect changes alongside the plane's fixed one-second visual refresh."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    # Local contrast (max 4x4-pixel block mean minus the global block mean,
    # /255) above which a frame counts as changed: a small local event makes
    # its own block stand out instead of being diluted by the whole image.
    contrast_threshold: float = Field(default=0.10, ge=0, le=1)
    # Global mean step (every block moves together, /255) above which a frame
    # counts as changed: catches one-shot lighting/exposure jumps while a slow
    # drift stays below it; the plane independently refreshes every second.
    global_step_ratio: float = Field(default=0.08, ge=0, le=1)
    signature_size: int = Field(default=80, ge=8, le=128)


class BrainImageConfig(BaseModel):
    """Limits applied only while packaging images for Brain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_width: int = Field(default=640, ge=64, le=4096)
    max_height: int = Field(default=480, ge=64, le=4096)
    jpeg_quality: int = Field(default=75, ge=30, le=100)
    dedup: BrainImageDedupConfig = Field(
        default_factory=BrainImageDedupConfig
    )


class QualityGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    min_voiced_ms: int = Field(default=160, ge=0, le=10_000)


class PriorityGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    user_speech_type: Literal["unprotected", "protected"] = "protected"
    window_margin_ms: int = Field(default=250, ge=0, le=5_000)
    final_timeout_ms: int = Field(default=2_500, ge=100, le=30_000)


class PerceptionGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    quality: QualityGateConfig = Field(default_factory=QualityGateConfig)
    priority: PriorityGateConfig = Field(default_factory=PriorityGateConfig)


class PerceptionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    asr: AsrConfig = Field(default_factory=AsrConfig)
    source: PerceptionSourceConfig = Field(
        default_factory=PerceptionSourceConfig
    )
    brain_image: BrainImageConfig = Field(default_factory=BrainImageConfig)
    rate: PerceptionRateConfig = Field(default_factory=PerceptionRateConfig)
    gate: PerceptionGateConfig = Field(default_factory=PerceptionGateConfig)


def resolve_asr_provider(configured: str, env: Mapping[str, str] | None = None) -> str:
    """Turn ``auto`` into a concrete provider from the credentials that are present.

    ``ASR_PROVIDER`` overrides the project YAML. With ``auto``, Doubao is used when
    ``DOUBAO_ASR_API_KEY`` or both ``DOUBAO_ASR_APP_ID`` and
    ``DOUBAO_ASR_ACCESS_TOKEN`` are set; otherwise Qwen realtime, which only needs
    ``DASHSCOPE_API_KEY``.
    """

    values = os.environ if env is None else env
    name = str(values.get("ASR_PROVIDER") or configured or "auto").strip().lower()
    if name in {"doubao", "qwen"}:
        name += "-realtime"
    if name != "auto":
        return name
    has_doubao = bool(str(values.get("DOUBAO_ASR_API_KEY") or "").strip()) or (
        bool(str(values.get("DOUBAO_ASR_APP_ID") or "").strip())
        and bool(str(values.get("DOUBAO_ASR_ACCESS_TOKEN") or "").strip())
    )
    return "doubao-realtime" if has_doubao else "qwen-realtime"


def load_perception_config() -> PerceptionConfig:
    project = load_project_config()
    section = project.get("perception", {})
    if not isinstance(section, dict):
        raise TypeError("Project config perception must be a mapping")
    config = PerceptionConfig.model_validate(section)
    resolved_provider = resolve_asr_provider(config.asr.provider)
    if resolved_provider != config.asr.provider:
        config = config.model_copy(update={
            "asr": AsrConfig.model_validate({**config.asr.model_dump(), "provider": resolved_provider}),
        })
    partial_enabled = str(os.environ.get("ASR_PARTIAL_ENABLED") or "").strip()
    if partial_enabled:
        config = config.model_copy(update={
            "asr": AsrConfig.model_validate({
                **config.asr.model_dump(), "partial_enabled": partial_enabled,
            }),
        })
    width = str(os.environ.get("VENOM_BRAIN_IMAGE_MAX_WIDTH") or "").strip()
    height = str(os.environ.get("VENOM_BRAIN_IMAGE_MAX_HEIGHT") or "").strip()
    if not width and not height:
        return config
    update: dict[str, int] = {}
    if width:
        update["max_width"] = int(width)
    if height:
        update["max_height"] = int(height)
    return config.model_copy(
        update={"brain_image": config.brain_image.model_copy(update=update)}
    )
