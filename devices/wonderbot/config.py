# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from devices.common.config import load_device_config


class UwbConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    port: str | None = None
    baudrate: int = Field(default=115200, ge=9600, le=921600)
    min_quality: int = Field(default=30, ge=0, le=100)
    max_hz: float = Field(default=10.0, gt=0.0, le=30.0)
    stale_ms: int = Field(default=500, ge=50, le=10_000)
    antenna_up: bool = True
    use_pitch_within_m: float = Field(default=2.0, ge=0.0, le=20.0)
    angle_offset_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    distance_offset_m: float = Field(default=0.0, ge=-2.0, le=2.0)
    station_offset_m: tuple[float, float] = (0.0, 0.0)
    start_ranging: bool = True
    ranging_delay_sec: float = Field(default=0.5, ge=0.0, le=5.0)
    session_id: int = Field(default=0x00001111, ge=0)
    # libAoa_robot: sliding-window anti-jitter then IIR low-pass.
    filter_enabled: bool = True
    win_fil: int = Field(default=5, ge=1, le=20)
    stopband_rate: float = Field(default=0.1, ge=0.1, le=0.4)
    clean_buffer_time_sec: float = Field(default=2.0, ge=0.0, le=30.0)
    aoa_frequency: int = Field(default=20, ge=1, le=50)

    @field_validator("port")
    @classmethod
    def normalize_port(cls, value: str | None) -> str | None:
        return value.strip() if value and value.strip() else None


class WonderBotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    address: str | None = None
    device_name: str | None = "Hiwonder"
    scan_timeout_sec: float = Field(default=8.0, gt=0, le=60)
    service_uuid: str = "0000ffe0-0000-1000-8000-00805f9b34fb"
    write_uuid: str = "0000ffe1-0000-1000-8000-00805f9b34fb"
    notify_uuid: str = "0000ffe1-0000-1000-8000-00805f9b34fb"
    default_speed: int = Field(default=50, ge=30, le=100)
    default_servo_angle: int = Field(default=0, ge=0, le=100)
    ultrasonic_poll_interval_sec: float = Field(default=0, ge=0, le=10)
    status_max_age_sec: float = Field(default=5.0, gt=0, le=60)
    soft_stop_distance_mm: int = Field(default=200, ge=50, le=1000)
    reconnect_timeout_sec: float = Field(default=10.0, ge=0, le=60)
    reconnect_interval_sec: float = Field(default=1.0, gt=0, le=10)
    uwb: UwbConfig = Field(default_factory=UwbConfig)

    @field_validator("address", "device_name", "service_uuid", "write_uuid", "notify_uuid")
    @classmethod
    def normalize_optional_string(cls, value: str | None) -> str | None:
        return value.strip() if value and value.strip() else None

    def model_post_init(self, __context: Any) -> None:
        if not self.address and not self.device_name:
            raise ValueError("WonderBot requires address or device_name")


def parse_config(data: Mapping[str, Any]) -> WonderBotConfig:
    return WonderBotConfig.model_validate(data)


def load_wonderbot_config(*, config_dir=None) -> WonderBotConfig:
    return load_device_config(
        "wonderbot",
        package=__package__,
        parser=parse_config,
        config_dir=config_dir,
    )
