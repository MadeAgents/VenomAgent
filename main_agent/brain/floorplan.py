# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Render the configured floor plan with the current SLAM pose.

Which map is used, its drawing, landmarks, routes, legend text and the
metre-to-pixel mapping all come from ``config.map_assets`` (the ``map`` section
of the project YAML, ``VENOM_MAP_DIR`` and the ``map.json`` in that directory).
With no usable map every entry point here returns ``None`` or an empty string and
the agent runs without map context. Each render is a JPEG in memory only: callers
put it on the outbound model request and then drop it. Nothing here writes a
per-frame file.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import Delaunay

from config.map_assets import MapConfig, load_map, map_id as floorplan_map_id
from utils.time_range import event_time_label

logger = logging.getLogger(__name__)


_POSE_RE = re.compile(
    r"SLAM 位姿 x=([+-]?\d+(?:\.\d+)?), y=([+-]?\d+(?:\.\d+)?), 朝向 ([+-]?\d+(?:\.\d+)?)"
)
_POSE_SHIFT_M = 1.0
# asyncio.StreamReader.readline defaults to 64KiB. pi writes one JSON event per
# line, and a camera frame plus this map can exceed that. The subprocess is
# created with this higher limit.
_READLINE_LIMIT = 8 * 1024 * 1024
_OTHER_LINE_BYTES = 1024 * 1024


@dataclass(frozen=True)
class MapAnchor:
    name: str
    x: float
    y: float
    px: float
    py: float


@dataclass(frozen=True)
class SlamPose:
    x: float
    y: float
    yaw_deg: float


@dataclass(frozen=True)
class FloorplanFrame:
    """One rendered view. ``jpeg`` lives only until the caller encodes it.

    ``caption`` is only the current pose. Landmark coordinates and the route
    graph stay in ``floorplan_reference`` and are not part of this frame.
    """

    pose: SlamPose
    caption: str
    jpeg: bytes

    def pi_image(self) -> dict[str, str]:
        return {
            "type": "image",
            "data": base64.b64encode(self.jpeg).decode("ascii"),
            "mimeType": "image/jpeg",
        }

    def data_url(self) -> str:
        return "data:image/jpeg;base64," + base64.b64encode(self.jpeg).decode("ascii")


def parse_slam_pose(body_state: str) -> SlamPose | None:
    match = _POSE_RE.search(str(body_state or ""))
    if match is None:
        return None
    return SlamPose(float(match.group(1)), float(match.group(2)), float(match.group(3)))


def pose_shift_m(previous: tuple[float, float] | None, pose: SlamPose) -> float | None:
    if previous is None:
        return None
    return math.hypot(pose.x - previous[0], pose.y - previous[1])


def pose_moved(previous: tuple[float, float] | None, pose: SlamPose | None) -> bool:
    if pose is None:
        return False
    if previous is None:
        return True
    return (pose_shift_m(previous, pose) or 0.0) >= _POSE_SHIFT_M


def render_floorplan(body_state: str, *, now_ms: int | None = None) -> FloorplanFrame | None:
    pose = parse_slam_pose(body_state)
    if pose is None:
        return None
    projection = _projection()
    if projection is None or not projection.drawable:
        return None
    stamp = int(now_ms if now_ms is not None else time.time() * 1000)
    return _render_pose(projection, pose, stamp)


def render_floorplan_at_pose(
    pose: SlamPose, *, map_id: str, timestamp_ms: int,
) -> FloorplanFrame | None:
    """Render a historical map-bound pose, without substituting the current state."""
    if not map_id or map_id != floorplan_map_id() or timestamp_ms <= 0:
        return None
    if not all(math.isfinite(value) for value in (pose.x, pose.y, pose.yaw_deg)):
        return None
    projection = _projection()
    if projection is None or not projection.drawable:
        return None
    # Live-map display clamps poses to the calibrated landmark hull. Validate
    # historical evidence before that clamp so invalid locations stay invalid.
    if not _inside(projection.base.size, projection.to_pixel(pose.x, pose.y, False)):
        return None
    return _render_pose(projection, pose, timestamp_ms)


def _render_pose(projection: "_Projection", pose: SlamPose, stamp: int) -> FloorplanFrame:
    render = projection.config.render
    color = (*render.marker_rgb, 255)
    caption = _pose_caption(pose, stamp)
    frame = projection.base.copy()
    frame, scale = _fit_width(frame, render.max_width)
    draw = ImageDraw.Draw(frame)
    origin = _scale_point(projection.to_pixel(pose.x, pose.y, True), scale)
    yaw = math.radians(pose.yaw_deg)
    tip = _scale_point(
        projection.to_pixel(
            pose.x + render.heading_length_m * math.cos(yaw),
            pose.y + render.heading_length_m * math.sin(yaw),
            True,
        ),
        scale,
    )
    if _inside(frame.size, origin):
        radius = max(4.0, 8.0 * scale)
        _draw_heading(draw, origin, _visible_tip(origin, tip), radius, color)
        draw.ellipse(
            (origin[0] - radius, origin[1] - radius, origin[0] + radius, origin[1] + radius),
            fill=color,
            outline=(255, 255, 255, 255),
            width=2 if radius < 6 else 3,
        )
    jpeg = _encode_jpeg(frame, caption)
    frame.close()
    return FloorplanFrame(pose=pose, caption=caption, jpeg=jpeg)


def _draw_heading(
    draw: ImageDraw.ImageDraw,
    origin: tuple[float, float],
    tip: tuple[float, float],
    radius: float,
    color: tuple[int, int, int, int],
) -> None:
    ox, oy = origin
    tx, ty = tip
    dx, dy = tx - ox, ty - oy
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    start = (ox + ux * radius, oy + uy * radius)
    head = min(max(8.0, radius * 2), max(6.0, length * 0.45))
    wing = head * 0.55
    base = (tx - ux * head, ty - uy * head)
    side = (-uy * wing, ux * wing)
    draw.line([start, base], fill=color, width=4 if radius >= 6 else 2)
    draw.polygon(
        [tip, (base[0] + side[0], base[1] + side[1]), (base[0] - side[0], base[1] - side[1])],
        fill=color,
    )


def _fit_width(frame: Image.Image, max_width: int) -> tuple[Image.Image, float]:
    if frame.width <= max_width:
        return frame, 1.0
    scale = max_width / frame.width
    fitted = frame.resize(
        (round(frame.width * scale), max(1, round(frame.height * scale))),
        Image.Resampling.LANCZOS,
    )
    frame.close()
    return fitted, scale


def _scale_point(point: tuple[float, float], scale: float) -> tuple[float, float]:
    return point[0] * scale, point[1] * scale


def _visible_tip(origin: tuple[float, float], tip: tuple[float, float]) -> tuple[float, float]:
    """Keep the heading long enough to see after the map is scaled down."""

    dx, dy = tip[0] - origin[0], tip[1] - origin[1]
    length = math.hypot(dx, dy) or 1.0
    minimum = 14.0
    if length >= minimum:
        return tip
    gain = minimum / length
    return origin[0] + dx * gain, origin[1] + dy * gain


def _encode_jpeg(frame: Image.Image, caption: str) -> bytes:
    """Shrink until this map still fits beside a camera frame on one stdout line."""

    budget = _READLINE_LIMIT - _OTHER_LINE_BYTES - len(caption.encode("utf-8")) - 160
    image = frame
    quality = 60
    while True:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
        jpeg = buffer.getvalue()
        buffer.close()
        if _base64_length(jpeg) <= budget or (quality <= 20 and image.width <= 160):
            if image is not frame:
                image.close()
            return jpeg
        if quality > 20:
            quality -= 5
            continue
        shrunk = image.resize(
            (max(1, image.width * 3 // 4), max(1, image.height * 3 // 4)),
            Image.Resampling.LANCZOS,
        )
        if image is not frame:
            image.close()
        image = shrunk
        quality = 35


def _base64_length(jpeg: bytes) -> int:
    return ((len(jpeg) + 2) // 3) * 4


def stdout_addition(jpeg: bytes, caption: str) -> int:
    """Bytes this map adds to one pi stdout JSON line."""

    payload = json.dumps(
        [
            {"type": "text", "text": caption},
            {
                "type": "image",
                "data": base64.b64encode(jpeg).decode("ascii"),
                "mimeType": "image/jpeg",
            },
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return len(("," + payload[1:-1]).encode("utf-8"))


def map_anchors() -> tuple[MapAnchor, ...]:
    """Every landmark, in landmark metres, projected onto the floor plan."""

    projection = _projection()
    return projection.anchors if projection is not None else ()


def floorplan_reference(*, include_routes: bool = True) -> str:
    """Landmark coordinates and optional routes, separate from the pose frame."""

    config = load_map()
    if config is None:
        return ""
    points = "；".join(f"{name} x={x:g}, y={y:g}" for name, (x, y) in config.landmarks.items())
    parts = [config.description + (config.route_description if include_routes else "")]
    if points:
        parts.append(f"已知导航点坐标：{points}。")
    graph = _graph_text(config) if include_routes else ""
    if graph:
        parts.append(graph)
    return "\n".join(parts)


def _pose_caption(pose: SlamPose, now_ms: int) -> str:
    return (
        "## 空间平面图\n"
        f"采集时间：{event_time_label(now_ms)}\n"
        f"当前位姿：x={pose.x:.2f}, y={pose.y:.2f}, 朝向 {pose.yaw_deg:.1f}°。"
    )


def _graph_text(config: MapConfig) -> str:
    lines: list[str] = []
    for edge in config.edges:
        left, right = str(edge.get("u") or "").strip(), str(edge.get("v") or "").strip()
        if not left or not right:
            continue
        via = [f"({x:.2f}, {y:.2f})" for x, y in _waypoints(edge.get("waypoints"))]
        lines.append(f"{left} — {right}" + (f"，途经 {'、'.join(via)}" if via else ""))
    if not lines:
        return ""
    return "导航图：\n" + "\n".join(lines)


def _waypoints(value: object) -> list[tuple[float, float]]:
    """Accept ``[x, y, ...]`` poses or ``{"x": .., "y": ..}`` points."""

    points: list[tuple[float, float]] = []
    for point in value if isinstance(value, (list, tuple)) else ():
        if isinstance(point, dict):
            pair = (point.get("x"), point.get("y"))
        elif isinstance(point, (list, tuple)) and len(point) >= 2:
            pair = (point[0], point[1])
        else:
            continue
        if _is_number(pair[0]) and _is_number(pair[1]):
            points.append((float(pair[0]), float(pair[1])))
    return points


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class _PiecewiseAffine:
    """Metres-to-pixel mapping anchored on the drawn landmark stars.

    A hand-drawn site map places stars by hand and is not one global affine
    of the SLAM frame, so every Delaunay triangle of landmarks carries its
    own local affine. Poses outside the landmark hull borrow the affine of
    a simplex that contains the nearest landmark.
    """

    def __init__(self, anchors: tuple[MapAnchor, ...]):
        points: list[tuple[float, float]] = []
        pixels: list[tuple[float, float]] = []
        seen: set[tuple[float, float]] = set()
        for anchor in anchors:
            key = (round(anchor.x, 4), round(anchor.y, 4))
            if key in seen:
                continue
            seen.add(key)
            points.append(key)
            pixels.append((anchor.px, anchor.py))
        self._points = points
        self._center = (
            sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points),
        )
        self._tri = Delaunay(np.array(points))
        self._affines: list[tuple[tuple[float, float], ...]] = []
        for simplex in self._tri.simplices:
            matrix = np.array([[points[i][0], points[i][1], 1.0] for i in simplex])
            solved = np.linalg.solve(matrix, np.array([pixels[i] for i in simplex]))
            self._affines.append(tuple(tuple(float(v) for v in row) for row in solved))

    def to_pixel(self, x: float, y: float, *, clamp: bool = True) -> tuple[float, float]:
        index = int(self._tri.find_simplex(np.array([x, y])))
        if index >= 0:
            sx, sy = x, y
        else:
            sx, sy, index = self._hull_entry(x, y)
            if not clamp:
                sx, sy = x, y
        (ax, ay), (bx, by), (cx, cy) = self._affines[index]
        return ax * sx + bx * sy + cx, ay * sx + by * sy + cy

    def _hull_entry(self, x: float, y: float) -> tuple[float, float, int]:
        """Where a pose outside the landmark hull enters it toward the centroid."""

        cx, cy = self._center
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = (lo + hi) / 2
            point = np.array([x + (cx - x) * mid, y + (cy - y) * mid])
            if self._tri.find_simplex(point) >= 0:
                hi = mid
            else:
                lo = mid
        point = np.array([x + (cx - x) * hi, y + (cy - y) * hi])
        index = int(self._tri.find_simplex(point))
        if index < 0:
            index = 0
            point = np.array(self._points[int(self._tri.simplices[0][0])])
        return float(point[0]), float(point[1]), index


@dataclass(frozen=True)
class _Projection:
    """One loaded map: its drawing and the metre-to-pixel mapping."""

    config: MapConfig
    anchors: tuple[MapAnchor, ...]
    base: Image.Image | None
    to_pixel: Callable[[float, float, bool], tuple[float, float]] | None

    @property
    def drawable(self) -> bool:
        return self.base is not None and self.to_pixel is not None


_cached_projection: _Projection | None = None


def _projection() -> _Projection | None:
    """Build, once per map version, the drawing and mapping for the configured map."""

    global _cached_projection
    config = load_map()
    if config is None:
        _cached_projection = None
        return None
    cached = _cached_projection
    if cached is not None and cached.config.signature == config.signature and cached.config.directory == config.directory:
        return cached
    to_pixel: Callable[[float, float, bool], tuple[float, float]] | None = None
    if config.transform is not None:
        transform = config.transform
        anchors = tuple(
            MapAnchor(name, x, y, *transform.to_pixel(x, y)) for name, (x, y) in config.landmarks.items()
        )

        def to_pixel(x: float, y: float, clamp: bool) -> tuple[float, float]:
            # A to-scale drawing has no landmark hull to clamp to.
            return transform.to_pixel(x, y)
    else:
        anchors = tuple(
            MapAnchor(name, x, y, config.anchors[name][0], config.anchors[name][1])
            for name, (x, y) in config.landmarks.items()
            if name in config.anchors
        )
        try:
            # A text-only map (no image) needs no pixel mapping at all.
            fitted = _PiecewiseAffine(anchors) if config.image is not None else None
        except Exception as exc:  # noqa: BLE001 - too few or collinear anchors
            logger.warning(
                "Map %s has no usable pixel mapping (%s: %s). Give at least three non-collinear "
                "landmarks with anchors, or a transform in map.json. The floor plan is not drawn.",
                config.directory, type(exc).__name__, str(exc).splitlines()[0] if str(exc) else "",
            )
        else:
            if fitted is not None:
                def to_pixel(x: float, y: float, clamp: bool) -> tuple[float, float]:
                    return fitted.to_pixel(x, y, clamp=clamp)
    base: Image.Image | None = None
    if config.image is not None:
        try:
            with Image.open(config.image) as opened:
                base = opened.convert("RGBA")
        except (OSError, ValueError) as exc:
            logger.warning("Map image %s cannot be read (%s). The floor plan is not drawn.", config.image, exc)
    _cached_projection = _Projection(config=config, anchors=anchors, base=base, to_pixel=to_pixel)
    return _cached_projection


def _inside(size: tuple[int, int], point: tuple[float, float]) -> bool:
    width, height = size
    x, y = point
    return -20 <= x <= width + 20 and -20 <= y <= height + 20
