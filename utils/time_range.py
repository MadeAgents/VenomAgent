# Copyright 2026 OPPO

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any


EPOCH_MS_MIN = 946_684_800_000


def episode_time_metadata(time_range: Any) -> dict[str, Any]:
    """Classify an episode time range for later retrieval and prompt display.

    `EpisodeRecord.time_range` can come from two sources:
    - live capture: epoch milliseconds from the machine clock;
    - offline video replay: milliseconds relative to the beginning of the video.

    We keep the original `time_range` on the episode, and add explicit metadata so
    prompt formatting can avoid pretending a relative video offset is a real date.
    """
    values = coerce_time_range(time_range)
    if not values:
        return {"time_origin": "unknown"}
    if looks_like_epoch_ms(values[0]) and looks_like_epoch_ms(values[-1]):
        return {
            "time_origin": "capture_clock",
            "absolute_time_range_ms": values,
        }
    return {
        "time_origin": "video_relative",
        "relative_time_range_ms": values,
    }


def format_episode_time_for_prompt(episode: dict[str, Any]) -> str:
    """Return a compact human-readable time prefix for an episode in a prompt.

    Absolute capture times are formatted as calendar times, for example:
    `[2026-05-19 15:00:12-15:00:15]`.

    Video-relative times are formatted explicitly as video offsets, for example:
    `[视频 0.4s-5.8s]`.
    """
    metadata = episode.get("metadata") if isinstance(episode.get("metadata"), dict) else {}
    absolute_range = metadata.get("absolute_time_range_ms") if isinstance(metadata, dict) else None
    relative_range = metadata.get("relative_time_range_ms") if isinstance(metadata, dict) else None
    if is_valid_time_range(absolute_range):
        return format_absolute_time_range(absolute_range)
    if is_valid_time_range(relative_range):
        return format_relative_time_range(relative_range)

    time_range = episode.get("time_range") or []
    if not is_valid_time_range(time_range):
        return ""
    if looks_like_epoch_ms(time_range[0]) and looks_like_epoch_ms(time_range[-1]):
        return format_absolute_time_range(time_range)
    return format_relative_time_range(time_range)


def coerce_time_range(value: Any) -> list[int]:
    """Convert the first two values of a time range to integer milliseconds."""
    if not isinstance(value, (list, tuple)) or not value:
        return []
    result: list[int] = []
    for item in value[:2]:
        coerced = int_or_none(item)
        if coerced is None:
            return []
        result.append(coerced)
    return result


def is_valid_time_range(value: Any) -> bool:
    """Return true when `value` looks like `[start_ms, end_ms]`."""
    return len(coerce_time_range(value)) >= 2


def looks_like_epoch_ms(value: Any) -> bool:
    """Heuristically detect Unix epoch milliseconds.

    The threshold is 2000-01-01T00:00:00Z. Values below this are treated as
    video-relative offsets rather than real-world timestamps.
    """
    coerced = int_or_none(value)
    return coerced is not None and coerced >= EPOCH_MS_MIN


def format_absolute_time_range(value: Any) -> str:
    """Format epoch-millisecond range for prompt text."""
    time_range = coerce_time_range(value)
    if len(time_range) < 2:
        return ""
    start_ms, end_ms = time_range[0], time_range[1]
    start = datetime.fromtimestamp(start_ms / 1000)
    end = datetime.fromtimestamp(end_ms / 1000)
    start_text = start.strftime("%Y-%m-%d %H:%M:%S")
    if end_ms <= start_ms:
        return f"[{start_text}]"
    if start.date() == end.date():
        return f"[{start_text}-{end.strftime('%H:%M:%S')}]"
    return f"[{start_text}-{end.strftime('%Y-%m-%d %H:%M:%S')}]"


def format_relative_time_range(value: Any) -> str:
    """Format video-relative millisecond range for prompt text."""
    time_range = coerce_time_range(value)
    if len(time_range) < 2:
        return ""
    start_ms, end_ms = time_range[0], time_range[1]
    if end_ms <= start_ms:
        return f"[视频 {start_ms / 1000:.1f}s]"
    return f"[视频 {start_ms / 1000:.1f}s-{end_ms / 1000:.1f}s]"


def int_or_none(value: Any) -> int | None:
    """Best-effort integer coercion for timestamp values."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "coerce_time_range",
    "episode_time_metadata",
    "format_absolute_time_range",
    "format_episode_time_for_prompt",
    "format_relative_time_range",
    "int_or_none",
    "is_valid_time_range",
    "looks_like_epoch_ms",
]


def event_time_label(ts_ms: int, *, milliseconds: bool = True) -> str:
    """Render either a replay-relative or wall-clock event timestamp."""

    if not ts_ms:
        return "未知时间"
    value = int(ts_ms)
    if not looks_like_epoch_ms(value):
        return f"t+{value}ms" if milliseconds else f"t+{value // 1000}s"
    tz = timezone(timedelta(hours=8))
    dt = datetime.fromtimestamp(value / 1000, tz)
    fraction = f".{value % 1000:03d}" if milliseconds else ""
    return dt.strftime("%Y-%m-%d %H:%M:%S") + fraction + " 北京时间"
