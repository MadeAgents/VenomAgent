# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Host-side ONE1000 UART reader. The module sits on the car; Venom owns parse."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from .filter import AoaRobotFilter
from .geometry import UwbFix, fix_from_position
from .protocol import (
    DEFAULT_SESSION_ID,
    One1000Parser,
    latest_c5,
    quality_accepted,
    ranging_start_frame,
    ranging_stop_frame,
)


class UwbSerialReader:
    """Background 115200 8N1 reader. Missing ports retry; they do not crash connect."""

    def __init__(
        self,
        config: Any,
        *,
        on_fix: Callable[[UwbFix], None],
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self._config = config
        self._on_fix = on_fix
        self._now_ms = now_ms or (lambda: int(time.time() * 1000))
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._filter = AoaRobotFilter(config)

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if not bool(getattr(self._config, "enabled", False)):
            return
        if self.running:
            return
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="wonderbot-uwb-uart")

    async def shutdown(self) -> None:
        task, self._task = self._task, None
        self._stop.set()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run(self) -> None:
        while not self._stop.is_set():
            port = resolve_serial_port(self._config)
            if not port:
                await _sleep_or_stop(self._stop, 2.0)
                continue
            try:
                await self._read_port(port)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(
                    f"[wonderbot] UWB 串口读取失败 ({port}): {type(exc).__name__}: {exc}",
                    flush=True,
                )
                await _sleep_or_stop(self._stop, 2.0)

    async def _read_port(self, port: str) -> None:
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("pyserial is required to read ONE1000 UART") from exc

        baud = int(getattr(self._config, "baudrate", 115200) or 115200)
        handle = serial.Serial(port=port, baudrate=baud, timeout=0.2)
        session_id = int(getattr(self._config, "session_id", DEFAULT_SESSION_ID) or DEFAULT_SESSION_ID)
        if bool(getattr(self._config, "start_ranging", True)):
            delay = float(getattr(self._config, "ranging_delay_sec", 0.5) or 0.0)
            if delay > 0:
                await _sleep_or_stop(self._stop, delay)
            if self._stop.is_set():
                handle.close()
                return
            await asyncio.to_thread(handle.write, ranging_start_frame(session_id=session_id, seq=0))
            print(f"[wonderbot] UWB 已发送开启测距 session=0x{session_id:08x}", flush=True)
        parser = One1000Parser()
        max_hz = float(getattr(self._config, "max_hz", 10.0) or 10.0)
        period = 1.0 / max(max_hz, 0.1)
        min_quality = int(getattr(self._config, "min_quality", 30) or 30)
        next_output = 0.0
        self._filter.reset()
        print(f"[wonderbot] UWB 已打开串口 {port} {baud} 8N1", flush=True)
        try:
            while not self._stop.is_set():
                data = await asyncio.to_thread(handle.read, 4096)
                if not data:
                    continue
                latest = latest_c5(parser, data)
                if not quality_accepted(latest, min_quality):
                    continue
                assert latest is not None
                sample_ts_ms = self._now_ms()
                if bool(getattr(self._config, "filter_enabled", True)):
                    fix, state = self._filter.update(latest, sample_ts_ms)
                    if fix is None or state < 0:
                        continue
                else:
                    fix = fix_from_position(
                        latest,
                        sample_ts_ms=sample_ts_ms,
                        antenna_up=bool(getattr(self._config, "antenna_up", True)),
                        angle_offset_deg=float(
                            getattr(self._config, "angle_offset_deg", 0.0) or 0.0
                        ),
                        distance_offset_m=float(
                            getattr(self._config, "distance_offset_m", 0.0) or 0.0
                        ),
                        use_pitch_within_m=float(
                            getattr(self._config, "use_pitch_within_m", 2.0) or 0.0
                        ),
                        station_offset_m=tuple(
                            getattr(self._config, "station_offset_m", (0.0, 0.0))
                        ),
                    )
                now = time.monotonic()
                if now < next_output:
                    continue
                self._on_fix(fix)
                next_output = now + period
        finally:
            try:
                if bool(getattr(self._config, "start_ranging", True)):
                    handle.write(ranging_stop_frame(session_id=session_id, seq=1))
            except Exception:
                pass
            handle.close()


def resolve_serial_port(config: Any) -> str | None:
    configured = str(getattr(config, "port", None) or "").strip()
    if configured:
        return configured
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    for item in list_ports.comports():
        blob = " ".join(
            part
            for part in (item.manufacturer, item.description, item.hwid)
            if part
        ).upper()
        if "FTDI" in blob or "FT232" in blob or "VID:PID=0403:6001" in blob:
            return str(item.device)
    return None


async def _sleep_or_stop(stop: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        return
