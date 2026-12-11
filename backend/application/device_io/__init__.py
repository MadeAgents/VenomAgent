# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Backend-owned input/output for every registered device transport."""
from .capture import DeviceCapturePort
from .output import DeviceOutputPort

__all__ = ["DeviceCapturePort", "DeviceOutputPort"]
