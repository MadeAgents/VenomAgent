# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Floor-plan (map) configuration: everything about the site map is data.

Where the map comes from
------------------------
``map.enabled`` / ``map.dir`` in the project YAML select the map directory;
``VENOM_MAP_ENABLED`` and ``VENOM_MAP_DIR`` override them per process. An empty
directory setting means the synthetic demo map shipped in
``main_agent/brain/maps``. A disabled, missing or invalid map simply means the
agent runs without map context: nothing here raises at startup.

What the directory contains
---------------------------
``map.json`` is the only required file. Every key is optional::

    {
      "map_id": "demo_room",            # must equal the map name the robot reports
      "image": "floorplan.png",         # base drawing; omit for a text-only map
      "scene": "活动区域",               # scene label stored with observations
      "description": "...",             # legend text sent with the picture
      "route_description": "...",       # how to read the coordinate / route text
      "summary_legend": "...",          # legend used in memory summaries
      "landmarks": "landmarks.json",    # file name, or the object itself
      "anchors": "anchors.json",        # file name, or the object itself
      "graph": "graph.json",            # file name, or the object itself
      "transform": {                    # optional; replaces anchors
        "origin_px": [80, 660],         # pixel of map coordinate (0, 0)
        "pixels_per_metre": 100,
        "rotation_deg": 0,              # map frame rotated counter-clockwise on the image
        "y_axis": "up"                  # "up": +y points to the top of the image
      },
      "render": {"max_width": 960, "heading_length_m": 0.8, "marker_rgb": [220, 30, 30]}
    }

- landmarks: ``{name: [x, y, ...]}`` or ``{name: {"x": .., "y": ..}}`` in map metres.
- anchors: ``{name: [px, py]}`` pixel of each landmark on the image. With three or
  more non-collinear anchors the pose is placed by a piecewise-affine fit, which
  suits hand-drawn plans. A to-scale drawing can use ``transform`` instead and
  needs no anchors.
- graph: ``{"edges": [{"u": name, "v": name, "waypoints": [[x, y], ...]}]}``.

This module reads no image and imports neither the agent nor the image stack,
so the brain and the memory code can share one map definition.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAP_DIR_ENV = "VENOM_MAP_DIR"
MAP_ENABLED_ENV = "VENOM_MAP_ENABLED"
DEFAULT_MAPS_DIR = Path(__file__).resolve().parents[1] / "main_agent" / "brain" / "maps"
MAP_FILE = "map.json"

DEFAULT_SCENE = "活动区域"
DEFAULT_DESCRIPTION = (
    "这个是你所在整个活动区域的平面图。坐标中 x 增大为东，y 增大为北。"
    "地图方向是上北下南、左西右东。"
    "星星是可用的导航点，蓝色和灰色都算。"
    "红色的圆圈是你所在的位置，圆圈上延伸出来的箭头是你的朝向。"
)
DEFAULT_ROUTE_DESCRIPTION = (
    "下面给出每个导航点的坐标，以及导航图：每一行是一条可以走通的边，两端地点名和坐标用的是同一套名字。"
    "没有边相连就不能当作直接相邻。途经只保留 x,y。根据位置和这些连通关系帮助执行任务。"
)
DEFAULT_SUMMARY_LEGEND = (
    "地图上北下南、左西右东；蓝色星星是地标，红点是当时我的位置，箭头是朝向，不表示移动轨迹。"
)
DEFAULT_SUMMARY_EMBODIMENTS = ("robot-mobile",)
_DEFAULT_FILES = {"landmarks": "landmarks.json", "anchors": "anchors.json", "graph": "graph.json"}
_FALSE = {"0", "false", "no", "off", "disabled"}
# Settings and file timestamps are re-read at most this often; map lookups run per location sample.
_RECHECK_SEC = 1.0


@dataclass(frozen=True)
class MapTransform:
    """Similarity transform from map metres to image pixels."""

    origin_px: tuple[float, float]
    pixels_per_metre: float
    rotation_deg: float = 0.0
    y_up: bool = True

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        angle = math.radians(self.rotation_deg)
        u = x * math.cos(angle) - y * math.sin(angle)
        v = x * math.sin(angle) + y * math.cos(angle)
        scale = self.pixels_per_metre
        return (
            self.origin_px[0] + scale * u,
            self.origin_px[1] - scale * v if self.y_up else self.origin_px[1] + scale * v,
        )


@dataclass(frozen=True)
class MapRender:
    max_width: int = 960
    heading_length_m: float = 0.8
    marker_rgb: tuple[int, int, int] = (220, 30, 30)


@dataclass(frozen=True)
class MapConfig:
    """One resolved map. ``signature`` changes whenever a source file changes."""

    directory: Path
    map_id: str = ""
    image: Path | None = None
    scene: str = DEFAULT_SCENE
    description: str = DEFAULT_DESCRIPTION
    route_description: str = DEFAULT_ROUTE_DESCRIPTION
    summary_legend: str = DEFAULT_SUMMARY_LEGEND
    landmarks: dict[str, tuple[float, float]] = field(default_factory=dict)
    anchors: dict[str, tuple[float, float]] = field(default_factory=dict)
    edges: tuple[dict[str, Any], ...] = ()
    transform: MapTransform | None = None
    render: MapRender = field(default_factory=MapRender)
    signature: tuple = ()


def map_settings() -> dict[str, Any]:
    """The ``map`` section of the project YAML with environment overrides applied."""

    global _settings
    key = tuple(os.getenv(name, "") for name in (MAP_DIR_ENV, MAP_ENABLED_ENV, "VENOM_CONFIG_PATH"))
    now = time.monotonic()
    if _settings is not None and _settings[0] == key and now - _settings[1] < _RECHECK_SEC:
        return _settings[2]
    _settings = (key, now, _read_settings())
    return _settings[2]


def _read_settings() -> dict[str, Any]:
    section: dict[str, Any] = {}
    try:
        from config import load_project_config

        loaded = load_project_config().get("map") or {}
        if isinstance(loaded, dict):
            section = dict(loaded)
    except Exception:  # noqa: BLE001 - a broken project file must not break map lookups
        logger.warning("Project config unavailable; using built-in map defaults", exc_info=True)
    enabled = section.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in _FALSE
    env_enabled = os.getenv(MAP_ENABLED_ENV, "").strip().lower()
    if env_enabled:
        enabled = env_enabled not in _FALSE
    directory = os.getenv(MAP_DIR_ENV, "").strip() or str(section.get("dir") or "").strip()
    embodiments = section.get("summary_embodiments", DEFAULT_SUMMARY_EMBODIMENTS)
    if isinstance(embodiments, str):
        embodiments = [embodiments]
    return {
        "enabled": bool(enabled),
        "dir": directory,
        "summary_embodiments": tuple(
            str(item).strip().lower() for item in (embodiments or ()) if str(item).strip()
        ),
    }


def map_enabled() -> bool:
    return bool(map_settings()["enabled"])


def maps_dir() -> Path:
    configured = map_settings()["dir"]
    if not configured:
        return DEFAULT_MAPS_DIR
    path = Path(configured).expanduser()
    return path if path.is_absolute() else Path(__file__).resolve().parents[1] / path


def summary_embodiments() -> tuple[str, ...]:
    """Deployment profiles whose memory summaries carry a map-position drawing."""

    return map_settings()["summary_embodiments"]


def read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def load_map() -> MapConfig | None:
    """The configured map, or ``None`` when maps are disabled or no ``map.json`` exists."""

    global _loaded
    settings = map_settings()
    if not settings["enabled"]:
        return None
    directory = maps_dir()
    now = time.monotonic()
    if _loaded is not None and _loaded[0] == str(directory) and now - _loaded[1] < _RECHECK_SEC:
        return _loaded[2]
    config = _load(directory)
    _loaded = (str(directory), now, config)
    return config


def _load(directory: Path) -> MapConfig | None:
    meta_path = directory / MAP_FILE
    meta = read_json(meta_path)
    if not meta:
        _warn_once(("missing", str(meta_path)), "Map context disabled: %s is missing or not a JSON object", meta_path)
        return None
    sources = {key: _source(directory, meta, key) for key in _DEFAULT_FILES}
    image = _image_path(directory, meta.get("image"))
    signature = tuple(
        (str(path), _mtime(path))
        for path in (meta_path, image, *(item[1] for item in sources.values()))
        if path is not None
    )
    cached = _CACHE.get(str(directory))
    if cached is not None and cached.signature == signature:
        return cached
    graph = sources["graph"][0]
    edges = graph.get("edges") if isinstance(graph, dict) else None
    config = MapConfig(
        directory=directory,
        map_id=str(meta.get("map_id") or "").strip(),
        image=image,
        scene=_text(meta.get("scene"), DEFAULT_SCENE),
        description=_text(meta.get("description"), DEFAULT_DESCRIPTION),
        route_description=_text(meta.get("route_description"), DEFAULT_ROUTE_DESCRIPTION),
        summary_legend=_text(meta.get("summary_legend"), DEFAULT_SUMMARY_LEGEND),
        landmarks=_points(sources["landmarks"][0]),
        anchors=_points(sources["anchors"][0]),
        edges=tuple(edge for edge in edges if isinstance(edge, dict)) if isinstance(edges, list) else (),
        transform=_transform(meta.get("transform")),
        render=_render(meta.get("render")),
        signature=signature,
    )
    _CACHE.clear()
    _CACHE[str(directory)] = config
    return config


def map_id() -> str:
    """Identity of the configured map; location samples must report the same id."""

    config = load_map()
    return config.map_id if config is not None else ""


_CACHE: dict[str, MapConfig] = {}
_WARNED: set[tuple] = set()
_settings: tuple[tuple, float, dict[str, Any]] | None = None
_loaded: tuple[str, float, MapConfig | None] | None = None


def reset_cache() -> None:
    """Forget cached settings and files (for tools and tests that switch maps in-process)."""

    global _settings, _loaded
    _settings = None
    _loaded = None
    _CACHE.clear()


def _warn_once(key: tuple, message: str, *args: Any) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message, *args)


def _mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def _text(value: Any, default: str) -> str:
    text = str(value).strip() if isinstance(value, str) else ""
    return text or default


def _image_path(directory: Path, value: Any) -> Path | None:
    name = str(value).strip() if isinstance(value, str) else ""
    return directory / name if name else None


def _source(directory: Path, meta: dict, key: str) -> tuple[dict, Path | None]:
    """An inline object, or the JSON file named by ``meta[key]`` (default file name otherwise)."""

    value = meta.get(key)
    if isinstance(value, dict):
        return value, None
    name = value.strip() if isinstance(value, str) and value.strip() else _DEFAULT_FILES[key]
    path = directory / name
    return read_json(path), path


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _points(payload: Any) -> dict[str, tuple[float, float]]:
    """Read ``x, y`` from ``[x, y, ...]``, ``{"x": .., "y": ..}`` or ``{"px": .., "py": ..}`` entries."""

    points: dict[str, tuple[float, float]] = {}
    if not isinstance(payload, dict):
        return points
    for name, value in payload.items():
        if isinstance(value, dict):
            pair = (value.get("x", value.get("px")), value.get("y", value.get("py")))
        elif isinstance(value, (list, tuple)) and len(value) >= 2:
            pair = (value[0], value[1])
        else:
            continue
        x, y = _number(pair[0]), _number(pair[1])
        if x is not None and y is not None:
            points[str(name)] = (x, y)
    return points


def _transform(value: Any) -> MapTransform | None:
    if not isinstance(value, dict):
        return None
    origin = value.get("origin_px")
    scale = _number(value.get("pixels_per_metre"))
    if not isinstance(origin, (list, tuple)) or len(origin) < 2 or scale is None or scale <= 0:
        _warn_once(("transform",), "map.json transform ignored: origin_px [px, py] and pixels_per_metre > 0 are required")
        return None
    ox, oy = _number(origin[0]), _number(origin[1])
    if ox is None or oy is None:
        _warn_once(("transform",), "map.json transform ignored: origin_px must be two numbers")
        return None
    return MapTransform(
        origin_px=(ox, oy),
        pixels_per_metre=scale,
        rotation_deg=_number(value.get("rotation_deg")) or 0.0,
        y_up=str(value.get("y_axis") or "up").strip().lower() != "down",
    )


def _render(value: Any) -> MapRender:
    if not isinstance(value, dict):
        return MapRender()
    default = MapRender()
    width = _number(value.get("max_width"))
    heading = _number(value.get("heading_length_m"))
    color = value.get("marker_rgb")
    rgb = default.marker_rgb
    if isinstance(color, (list, tuple)) and len(color) >= 3 and all(_number(part) is not None for part in color[:3]):
        rgb = tuple(max(0, min(255, int(part))) for part in color[:3])
    return MapRender(
        max_width=int(width) if width is not None and width >= 64 else default.max_width,
        heading_length_m=heading if heading is not None and heading > 0 else default.heading_length_m,
        marker_rgb=rgb,
    )
