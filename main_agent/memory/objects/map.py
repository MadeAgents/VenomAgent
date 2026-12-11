# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Describe robot observation positions using the configured map's named points."""
from config.map_assets import load_map


def _map_points(config):
    return {name: {"name": name, "map_id": config.map_id, "scene": config.scene,
                   "observer_pose": {"x_m": x, "y_m": y}}
            for name, (x, y) in config.landmarks.items()}


def observation_landmarks(map_id, configured):
    # The landmarks belong to one map (see config.map_assets); never project another map onto them.
    config = load_map()
    points = _map_points(config) if config is not None and config.map_id and map_id == config.map_id else {}
    return {**points, **configured}
