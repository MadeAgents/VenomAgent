# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Evidence-only recovery for a stop whose local waiter timed out."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from main_agent.contracts import ToolResult


async def wait_for_stop_recovery(
    outcome: Any,
    *,
    result_provider: Callable[[str], ToolResult | None],
    tool_state_provider: Callable[[str], dict[str, Any]],
    state_provider: Callable[[str], dict[str, Any] | None],
    poll_interval: float = 0.25,
    device_tool_name: str | None = None,
) -> bool:
    """Never resend stop or infer success from elapsed time or a stationary pose.

    The transport must still be the one that accepted this particular call.
    After its final stop acknowledgement, require another timestamped body
    sample explicitly reporting an ended code execution. Missing evidence
    leaves the caller's block intact.
    """
    if not isinstance(outcome, ToolResult) or outcome.status != "timeout" or not outcome.call_id:
        return False
    device = outcome.details.get("device_id")
    connection = outcome.details.get("device_connection_id")
    if not device or not connection:
        return False
    confirmed_at: float | None = None
    baseline: dict[str, Any] | None = None
    generation: str | None = None
    while True:
        current = tool_state_provider(outcome.tool_name)
        if (current.get("device_id") != device
                or current.get("device_connection_id") != connection
                or current.get("enabled") is not True):
            return False
        sample = state_provider(device)
        if sample is not None:
            if generation is not None and sample.get("generation") != generation:
                return False
            generation = sample.get("generation")
        if confirmed_at is None:
            result = result_provider(outcome.call_id)
            if result is not None:
                if not _confirmed_stop(outcome, result, device_tool_name=device_tool_name):
                    return False
                confirmed_at = time.monotonic()
                baseline = sample
        elif sample is not None:
            if baseline is None or not baseline.get("source_ts"):
                # Establish the source clock and capture generation before
                # accepting any subsequent sample as fresh.
                baseline = sample
            elif _fresh_idle(sample, baseline, confirmed_at, device):
                return True
        await asyncio.sleep(poll_interval)


def _confirmed_stop(original: ToolResult, result: ToolResult, *, device_tool_name: str | None = None) -> bool:
    details = result.details
    if (result.call_id != original.call_id or result.tool_name != original.tool_name
            or result.session_id != original.session_id
            or result.status != "completed" or result.error
            or details.get("device_confirmed") is not True
            or any(details.get(key) != original.details.get(key)
                   for key in ("device_id", "device_connection_id"))
            or details.get("error") or details.get("ok") is False
            or details.get("motion_stopped") is False or details.get("stopped") is False):
        return False
    # Robot-mobile soft_stop acknowledges both cancellation and no resumption.
    # A generic successful RPC alone does not prove that motion has ended.
    return ((device_tool_name or result.tool_name) == "soft_stop"
            and details.get("status") == "user_stopped"
            and details.get("cancelled") is True
            and details.get("do_not_resume") is True
            and details.get("returncode") == 0)


def _fresh_idle(sample: dict[str, Any], baseline: dict[str, Any], after: float, device: str) -> bool:
    received = sample.get("received_monotonic")
    source_ts, previous_ts = sample.get("source_ts"), baseline.get("source_ts")
    code = sample.get("code_status")
    return bool(
        sample.get("device_id") == device and sample.get("generation")
        and sample.get("generation") == baseline.get("generation")
        and isinstance(received, (int, float)) and after < received <= time.monotonic()
        and time.monotonic() - received <= 3.0
        and isinstance(source_ts, (int, float)) and isinstance(previous_ts, (int, float))
        and source_ts > previous_ts > 0
        and isinstance(code, dict) and code.get("is_running") is False
        and code.get("status") in {"idle", "completed", "cancelled", "stopped", "user_stopped", "failed"}
    )
