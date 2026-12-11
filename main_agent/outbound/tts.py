# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


def create_tts_provider(voice: str, *, provider_name: str | None = None) -> Any:
    """Use an explicit provider, or read configuration when none is specified."""

    name = str(provider_name or "").strip().lower()
    config = None
    if not name:
        from config import load_control_config

        config = load_control_config().tts
        name = config.provider

    if name == "cosyvoice-local":
        from providers.audio.cosyvoice_local import LocalCosyVoiceTTS

        base_url = (os.environ.get("COSYVOICE_BASE_URL") or "").strip()
        if config is None:
            from config import load_control_config

            config = load_control_config().tts
        base_url = base_url or config.base_url
        provider = LocalCosyVoiceTTS(base_url, voice=voice, mode=config.voice_mode)
        print(f"[output.tts] using local CosyVoice TTS ({config.voice_mode})", flush=True)
        return provider

    if name != "qwen":
        raise ValueError(f"Unsupported TTS provider: {name!r}")

    from providers.audio.qwen_tts import QwenTTS

    if config is None:
        from config import load_control_config

        config = load_control_config().tts
    provider = QwenTTS(voice=voice, mode=config.voice_mode)
    print(f"[output.tts] using Qwen cloud TTS ({config.voice_mode})", flush=True)
    return provider


@dataclass
class TTSController:
    enabled: bool
    provider: Any | None = None

    def snapshot(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "provider": type(self.provider).__name__ if self.provider is not None else ""}

    @classmethod
    def create(
        cls,
        *,
        enabled: bool,
        voice: str,
        provider_name: str | None = None,
    ) -> "TTSController":
        if not enabled:
            return cls(enabled=False, provider=None)
        try:
            return cls(
                enabled=True,
                provider=create_tts_provider(voice, provider_name=provider_name),
            )
        except Exception as exc:
            print(f"[output.tts] TTS init failed; TTS disabled: {exc}", flush=True)
            return cls(enabled=False, provider=None)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled) and self.provider is not None

    def set_voice(self, voice: str) -> None:
        if self.provider is None:
            return
        setter = getattr(self.provider, "set_voice", None)
        if callable(setter):
            setter(voice)
