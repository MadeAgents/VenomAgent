# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Audio intent effects belong to output control, not ASR text handling."""
from __future__ import annotations

import inspect


class RuntimeAudioControl:
    async def handle_audio_event(self, event) -> None:
        if (event.kind != "audio.barge_in" or self._closed
                or not self._interrupt_on_speech_start
                or event.session_id != self.dispatch.session_id
                or not self.output_state.speaking_busy):
            return
        interrupt = getattr(self.output, "interrupt", None)
        if callable(interrupt):
            result = interrupt("audio.barge_in")
            if inspect.isawaitable(result):
                await result
