# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Read a device's own defaults and machine-local overrides."""
from __future__ import annotations

from collections.abc import Mapping
from importlib import resources
from pathlib import Path
import yaml


def _merge(defaults, override):
    result = dict(defaults)
    for key, value in override.items():
        if key not in defaults:
            raise ValueError(f"Unknown device config field: {key}")
        result[key] = _merge(defaults[key], value) if isinstance(value, Mapping) and isinstance(defaults[key], Mapping) else value
    return result


def load_device_config(device_type, *, package, parser, config_dir=None):
    resource = resources.files(package)
    defaults = yaml.safe_load(resource.joinpath("default.yaml").read_text(encoding="utf-8"))
    path = Path(config_dir) if config_dir is not None else Path(str(resource)) / "local.yaml"
    if path.is_dir():
        path = path / f"{device_type}.yaml"
    if config_dir is not None and not path.is_file():
        raise FileNotFoundError(f"Device configuration not found: {path}")
    if path.is_file():
        override = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(override, Mapping):
            raise ValueError("Device configuration must be a mapping")
        defaults = _merge(defaults, override)
    return parser(defaults)
