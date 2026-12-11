# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""BLE serial transport for WonderBot's property-selected GATT channel."""

from __future__ import annotations

import asyncio
import inspect
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar

if sys.platform == "win32":
    # Must be set before bleak/WinRT is imported in this process.
    sys.coinit_flags = 0

from .protocol import DistanceVoltage, parse_uplink

NUS_SERVICE_UUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
NUS_WRITE_UUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
NUS_NOTIFY_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
HIWONDER_SERVICE_UUID = "0000ffe0-0000-1000-8000-00805f9b34fb"
HIWONDER_IO_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
DEFAULT_RECONNECT_TIMEOUT_SEC = 10.0
DEFAULT_RECONNECT_INTERVAL_SEC = 1.0
StatusCallback = Callable[[DistanceVoltage | int], Awaitable[None] | None]
T = TypeVar("T")


def _initialize_windows_mta() -> None:
    """Initialize this thread as MTA so WinRT BLE callbacks can run."""
    import ctypes

    # COINIT_MULTITHREADED = 0x0. A fresh worker thread has no apartment yet.
    ctypes.windll.ole32.CoInitializeEx(None, 0x0)


class WindowsBleLoop:
    """Run Bleak on a dedicated MTA thread, away from uvicorn's STA/Proactor loop."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run,
            name="wonderbot-ble",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise RuntimeError("WonderBot BLE worker thread failed to start")

    def _run(self) -> None:
        if sys.platform == "win32":
            sys.coinit_flags = 0
            _initialize_windows_mta()
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()
            if self._loop is loop:
                self._loop = None

    async def run(self, coro: Coroutine[Any, Any, T]) -> T:
        loop = self._loop
        if loop is None or not loop.is_running():
            coro.close()
            raise RuntimeError("WonderBot BLE worker is not running")
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))

    def stop(self) -> None:
        loop = self._loop
        thread, self._thread = self._thread, None
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=5)
        self._loop = None


class WonderBotBleTransport:
    """Serializes BLE writes and turns Notify fragments into complete reports."""

    def __init__(
        self,
        *,
        address: str | None = None,
        device_name: str | None = "Hiwonder",
        scan_timeout_sec: float = 8.0,
        service_uuid: str = HIWONDER_SERVICE_UUID,
        write_uuid: str = HIWONDER_IO_UUID,
        notify_uuid: str = HIWONDER_IO_UUID,
        status_callback: StatusCallback | None = None,
        client_factory: Callable[[Any], Any] | None = None,
        scanner: Any | None = None,
        reconnect_timeout_sec: float = DEFAULT_RECONNECT_TIMEOUT_SEC,
        reconnect_interval_sec: float = DEFAULT_RECONNECT_INTERVAL_SEC,
    ) -> None:
        self._address = (address or "").strip() or None
        self._device_name = (device_name or "").strip() or None
        self._scan_timeout_sec = scan_timeout_sec
        self._service_uuid = service_uuid.lower()
        self._write_uuid = write_uuid.lower()
        self._notify_uuid = notify_uuid.lower()
        self._status_callback = status_callback
        self._client_factory = client_factory
        self._scanner = scanner
        self._reconnect_timeout_sec = max(0.0, float(reconnect_timeout_sec))
        self._reconnect_interval_sec = max(0.05, float(reconnect_interval_sec))
        self._on_connected: Callable[[], Awaitable[None] | None] | None = None
        self._client: Any | None = None
        self._write_characteristic: Any | None = None
        self._notify_characteristic: Any | None = None
        self._connect_lock: asyncio.Lock | None = None
        self._write_lock: asyncio.Lock | None = None
        self._buffer = ""
        self._closed = False
        self._warmup_task: asyncio.Task[None] | None = None
        self._status_task: asyncio.Task[None] | None = None
        self._status_paused = False
        self._servo_hold_frame: bytes | None = None
        self._chassis_moving = False
        self._aux_holds_pwm = False
        self._ble: WindowsBleLoop | None = None
        self._ble_guard = threading.Lock()
        self._caller_loop: asyncio.AbstractEventLoop | None = None

    @property
    def connected(self) -> bool:
        return bool(self._client and getattr(self._client, "is_connected", False))

    def set_on_connected(self, callback: Callable[[], Awaitable[None] | None] | None) -> None:
        """Run after a new GATT session is established (first connect or reconnect)."""
        self._on_connected = callback

    @property
    def reconnect_timeout_sec(self) -> float:
        return self._reconnect_timeout_sec

    def uses_isolated_loop(self) -> bool:
        """Real WinRT BLE cannot live on uvicorn's GUI/STA thread."""
        return sys.platform == "win32" and self._client_factory is None

    def start_warmup(self) -> None:
        """Begin connecting during Agent startup, matching the Android app."""
        if self._closed or self.connected or self._warmup_task is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._warmup_task = loop.create_task(
            self._warmup(),
            name="wonderbot-ble-warmup",
        )

    async def _warmup(self) -> None:
        try:
            await self.connect()
        except asyncio.CancelledError:
            raise
        except Exception:
            # A later send retries and reports the concrete connection error.
            pass

    def start_status_reporting(self, *, interval_sec: float) -> None:
        """Request ultrasonic distance and battery voltage at a fixed interval."""
        if interval_sec <= 0:
            raise ValueError("status reporting interval must be positive")
        if self._closed or self._status_task is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._status_task = loop.create_task(
            self._report_status(interval_sec),
            name="wonderbot-status-reporter",
        )

    def pause_status_reporting(self) -> None:
        self._status_paused = True

    def resume_status_reporting(self) -> None:
        self._status_paused = False

    async def _report_status(self, interval_sec: float) -> None:
        from .protocol import command_request_status

        while not self._closed:
            if not self._status_paused:
                try:
                    await self.send(command_request_status())
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # Connection failures are retried on the next reporting cycle.
                    pass
            await asyncio.sleep(interval_sec)

    async def connect(self) -> None:
        already = self.connected
        await self._on_ble_loop(self._connect_with_retry())
        if self.connected and not already and self._on_connected is not None:
            result = self._on_connected()
            if inspect.isawaitable(result):
                await result

    async def send(self, frame: bytes) -> None:
        if self._closed:
            raise RuntimeError("WonderBot BLE transport is closed")
        if not frame:
            raise ValueError("WonderBot frame is empty")
        await self.connect()
        try:
            await self._on_ble_loop(self._write_locked(frame))
        except Exception:
            await self._on_ble_loop(self._disconnect())
            await self.connect()
            await self._on_ble_loop(self._write_locked(frame))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        warmup, self._warmup_task = self._warmup_task, None
        if warmup is not None and warmup is not asyncio.current_task():
            warmup.cancel()
            await asyncio.gather(warmup, return_exceptions=True)
        reporter, self._status_task = self._status_task, None
        if reporter is not None and reporter is not asyncio.current_task():
            reporter.cancel()
            await asyncio.gather(reporter, return_exceptions=True)
        try:
            if self._ble is not None or not self.uses_isolated_loop():
                await self._on_ble_loop(self._disconnect())
        finally:
            ble, self._ble = self._ble, None
            if ble is not None:
                ble.stop()

    async def _on_ble_loop(self, coro: Coroutine[Any, Any, T]) -> T:
        if not self.uses_isolated_loop():
            return await coro
        self._caller_loop = asyncio.get_running_loop()
        worker = self._ensure_ble_loop()
        return await worker.run(coro)

    def _ensure_ble_loop(self) -> WindowsBleLoop:
        with self._ble_guard:
            if self._ble is None:
                self._ble = WindowsBleLoop()
                self._ble.start()
            return self._ble

    def _locks(self) -> tuple[asyncio.Lock, asyncio.Lock]:
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
            self._write_lock = asyncio.Lock()
        assert self._write_lock is not None
        return self._connect_lock, self._write_lock

    async def _connect_with_retry(self) -> None:
        if self._closed:
            raise RuntimeError("WonderBot BLE transport is closed")
        if self.connected:
            return
        deadline = time.monotonic() + self._reconnect_timeout_sec
        last_exc: Exception | None = None
        first = True
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 and not first:
                break
            first = False
            budget = remaining if remaining > 0 else self._reconnect_timeout_sec
            try:
                await self._connect_locked(budget_sec=max(0.2, budget))
                if self.connected:
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(self._reconnect_interval_sec, remaining))
        detail = str(last_exc or "device unreachable")
        raise RuntimeError(
            f"WonderBot bluetooth reconnect failed after {self._reconnect_timeout_sec:g}s: {detail}"
        )

    async def _connect_locked(self, *, budget_sec: float | None = None) -> None:
        connect_lock, _ = self._locks()
        async with connect_lock:
            if self._closed:
                raise RuntimeError("WonderBot BLE transport is closed")
            if self.connected:
                return
            try:
                device = await self._resolve_device(timeout_sec=budget_sec)
                client_factory = self._client_factory
                if client_factory is None:
                    from bleak import BleakClient

                    client_factory = BleakClient
                self._client = client_factory(device)
                await self._client.connect()
                self._write_characteristic = self._resolve_characteristic(self._write_uuid)
                self._notify_characteristic = self._resolve_characteristic(self._notify_uuid)
                await self._client.start_notify(self._notify_characteristic, self._on_notify)
            except Exception:
                await self._disconnect()
                raise

    async def _write_locked(self, frame: bytes) -> None:
        _, write_lock = self._locks()
        async with write_lock:
            await self._write_chunks(frame)
            if frame.startswith(b"A|"):
                # A|8|$ is stop. Any other rocker command occupies the motor PWM.
                self._chassis_moving = not frame.startswith(b"A|8|")
                if self._chassis_moving and self._aux_holds_pwm:
                    # D|$ / E| share the firmware PWM timer with the motors.
                    # Stop does not reclaim it, so the first rotate/forward after
                    # a status query can produce zero wheel torque unless A| is
                    # sent twice.
                    await self._write_chunks(frame)
                    self._aux_holds_pwm = False
            elif frame.startswith(b"E|"):
                self._servo_hold_frame = frame
                self._aux_holds_pwm = True
            elif frame.startswith(b"D|"):
                # Do not re-assert E| after D|$: that keeps PWM on the servo
                # and the next chassis command never turns the wheels.
                self._aux_holds_pwm = True

    async def _write_chunks(self, frame: bytes) -> None:
        # Preserve the Android reference's 20-byte ATT payload compatibility.
        for offset in range(0, len(frame), 20):
            await self._client.write_gatt_char(  # type: ignore[union-attr]
                self._write_characteristic, frame[offset:offset + 20], response=True
            )

    async def _disconnect(self) -> None:
        client, self._client = self._client, None
        notify_characteristic, self._notify_characteristic = self._notify_characteristic, None
        self._write_characteristic = None
        if client is None:
            return
        try:
            if getattr(client, "is_connected", False):
                if notify_characteristic is not None:
                    await client.stop_notify(notify_characteristic)
                await client.disconnect()
        except Exception:
            # Close is best effort; physical disconnection must not crash Agent shutdown.
            pass

    async def _resolve_device(self, timeout_sec: float | None = None) -> Any:
        if self._address:
            return self._address
        if not self._device_name:
            raise RuntimeError("WonderBot requires either address or device_name")
        scanner = self._scanner
        if scanner is None:
            from bleak import BleakScanner

            scanner = BleakScanner
        scan_timeout = self._scan_timeout_sec
        if timeout_sec is not None:
            scan_timeout = max(0.2, min(self._scan_timeout_sec, float(timeout_sec)))
        devices = await scanner.discover(timeout=scan_timeout)
        for device in devices:
            if getattr(device, "name", None) == self._device_name:
                return device
        raise RuntimeError(f"WonderBot device not found: {self._device_name}")

    def _resolve_characteristic(self, uuid: str) -> Any:
        """Resolve within the configured service to disambiguate duplicate FFE1 UUIDs."""
        services = getattr(self._client, "services", None)
        if services is None:
            # Enables a lightweight client fake; real Bleak clients always expose services.
            return uuid
        service = services.get_service(self._service_uuid)
        if service is None:
            raise RuntimeError(f"WonderBot BLE service not found: {self._service_uuid}")
        for characteristic in service.characteristics:
            if characteristic.uuid.lower() == uuid:
                return characteristic
        raise RuntimeError(
            f"WonderBot BLE characteristic not found in {self._service_uuid}: {uuid}"
        )

    def _on_notify(self, _sender: Any, data: bytearray) -> None:
        try:
            self._buffer += bytes(data).decode("ascii")
        except UnicodeDecodeError:
            self._buffer = ""
            return
        for frame in self._pop_frames():
            parsed = parse_uplink(frame)
            if parsed is None or self._status_callback is None:
                continue
            result = self._status_callback(parsed)
            if not inspect.isawaitable(result):
                continue
            caller = self._caller_loop
            if caller is not None and caller.is_running():
                asyncio.run_coroutine_threadsafe(result, caller)
            else:
                asyncio.create_task(result)

    def _pop_frames(self) -> list[str]:
        frames: list[str] = []
        while self._buffer:
            if self._buffer.startswith("$"):
                end = self._buffer.find("$", 1)
                if end < 0:
                    break
                frames.append(self._buffer[:end + 1])
                self._buffer = self._buffer[end + 1:]
                continue
            if self._buffer.startswith("C|"):
                end = self._buffer.find("|$")
                if end < 0:
                    break
                frames.append(self._buffer[:end + 2])
                self._buffer = self._buffer[end + 2:]
                continue
            dollar = self._buffer.find("$")
            speed = self._buffer.find("C|")
            starts = [index for index in (dollar, speed) if index >= 0]
            if not starts:
                self._buffer = self._buffer[-2:]
                break
            self._buffer = self._buffer[min(starts):]
        return frames
