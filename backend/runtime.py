# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Mutable backend process state.

This module owns transport and application lifecycle state. Algorithm resources
are owned by the AgentSession factory; the backend retains only a session handle.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from config import (
    browser_audio_enabled,
    browser_media_enabled,
    browser_playback_enabled,
    load_brain_config,
    load_control_config,
    load_runtime_config,
)
from main_agent import load_session_defaults
from main_agent.contracts.session import AgentSession


SUPPORTED_OUTPUT_VOICES = {"Ethan", "Maia", "Dylan", "Peter", "Kiki", "Jada", "Nofish"}


def env_fps(name: str, default: float, *, fallback_names: tuple[str, ...] = ()) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        for fallback in fallback_names:
            raw = os.environ.get(fallback)
            if raw is not None and raw != "":
                break
        else:
            raw = None
    try:
        value = float(raw) if raw is not None else float(default)
    except (TypeError, ValueError):
        value = float(default)
    return max(0.1, min(30.0, value))


class BackendRuntime:
    """State shared by HTTP, WebSocket, and WebRTC transports."""

    def __init__(self) -> None:
        self.observer: Any | None = None
        self.agent_session: AgentSession | None = None
        self.agent_bindings: Any | None = None
        self.capture_input: Any | None = None
        self.browser_preview_jpeg: bytes | None = None
        self.browser_preview_revision = 0
        self.tasks: list[asyncio.Task[Any]] = []
        self.clients: set[Any] = set()
        self.client_ids: dict[Any, str] = {}
        self.media_client_ids: set[str] = set()
        self.next_client_id = 1
        self.running = False

        # Deployment media capabilities are fixed for this backend process.
        # Resolving them per packet synchronously rereads YAML on shared storage.
        self.browser_media_enabled = browser_media_enabled()
        self.browser_audio_enabled = browser_audio_enabled()
        self.browser_playback_enabled = browser_playback_enabled()

        runtime_config = load_runtime_config()
        control_config = load_control_config()
        agent_defaults = load_session_defaults()

        self.brain_config = load_brain_config()
        self.proactive_enabled = runtime_config.proactive_enabled
        self.asr_enabled = agent_defaults["asr_enabled"]
        self.vad_threshold = agent_defaults["vad_threshold"]
        self.silence_detection_enabled = os.environ.get(
            "WATER_UI_SILENCE_DETECTION", ""
        ).lower() in {"1", "true", "yes", "on"}
        self.silence_rms_threshold = max(
            0.0,
            min(
                0.1,
                float(os.environ.get("WATER_UI_SILENCE_RMS_THRESHOLD", "0.001")),
            ),
        )
        self.output_voice = control_config.tts.voice
        if self.output_voice not in SUPPORTED_OUTPUT_VOICES:
            self.output_voice = "Ethan"
        self.use_tts = control_config.tts.enabled
        self.model_type = runtime_config.model_type

        source_video_fps = agent_defaults["source_video_fps"]
        self.water_ui_camera_fps = env_fps("WATER_UI_CAMERA_FPS", source_video_fps)
        self.water_ui_upload_fps = env_fps(
            "WATER_UI_UPLOAD_FPS",
            source_video_fps,
            fallback_names=("WATER_UI_VIDEO_FPS",),
        )
        self.face_id_fps = agent_defaults["face_id_fps"]
        self.brain_visual_fps = agent_defaults["brain_visual_fps"]
        self.stop_lock = asyncio.Lock()


runtime = BackendRuntime()
