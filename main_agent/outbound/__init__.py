# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Agent business output and speech synthesis, independent of device routing."""

from .audio import AgentAudioOutput, output_controller_kwargs
from .tts import TTSController, create_tts_provider

__all__ = ["AgentAudioOutput", "TTSController", "create_tts_provider", "output_controller_kwargs"]
