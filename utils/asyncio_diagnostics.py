# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Opt-in diagnostics for callbacks that occupy the backend event loop."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re

from utils.telemetry import record_span


class SlowCallbackHandler(logging.Handler):
    """Mirror asyncio slow callbacks into Monitor without callback arguments."""

    def emit(self, record: logging.LogRecord) -> None:
        if record.msg != "Executing %s took %.3f seconds":
            return
        try:
            callback, seconds = record.args
            description = str(callback)
            attributes = {"callback_kind": "task" if "<Task " in description else "callback"}
            # Do not persist the whole repr: completed futures and callback
            # arguments can contain media, user text or connection credentials.
            patterns = {
                "task_name": r"\bname='([^']+)'",
                "coroutine": r"\bcoro=<([\w.<>]+)\(\)",
                "callback": r"^<Handle ([\w.<>]+)\(",
                "location": r"\bat ([^<>\r\n]+\.py:\d+)",
            }
            for key, pattern in patterns.items():
                if match := re.search(pattern, description):
                    attributes[key] = match.group(1)
            record_span(
                "runtime.event_loop.slow_callback",
                float(seconds) * 1000,
                attributes=attributes,
                interaction_id="",
                source="",
                session_id="",
            )
        except Exception:
            pass  # Diagnostics must never break logging or the event loop.


def configure_event_loop_diagnostics(loop: asyncio.AbstractEventLoop) -> None:
    if os.getenv("VENOM_ASYNCIO_DEBUG", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return
    try:
        threshold_ms = float(os.getenv("VENOM_ASYNCIO_SLOW_CALLBACK_MS", "50"))
    except ValueError:
        threshold_ms = 50.0
    if not math.isfinite(threshold_ms) or threshold_ms <= 0:
        threshold_ms = 50.0
    loop.slow_callback_duration = threshold_ms / 1000
    loop.set_debug(True)
    logger = logging.getLogger("asyncio")
    if logger.getEffectiveLevel() > logging.WARNING:
        logger.setLevel(logging.WARNING)
    if not any(isinstance(handler, SlowCallbackHandler) for handler in logger.handlers):
        logger.addHandler(SlowCallbackHandler())
