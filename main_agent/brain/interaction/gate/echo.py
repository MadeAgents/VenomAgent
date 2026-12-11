# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Echo guard: the robot must not hear its own broadcast back as user input.

Every spoken output is noted through the single ``on_speak`` funnel; a user
input that sequentially overlaps either of the last two outputs for ≥60% of
its characters — in either direction, so a short ASR fragment of a long
broadcast still matches — is dropped deterministically before any routing.
"""

from __future__ import annotations

import unicodedata
from collections import deque
from dataclasses import dataclass

ECHO_THRESHOLD = 0.6  # share of characters matching in order, either direction
ECHO_WINDOW = 2       # compare against the last two spoken outputs
ECHO_MIN_CHARS = 4    # shorter texts never compare: ratios degenerate at this size


@dataclass(frozen=True)
class EchoMatch:
    """Why an input was judged an echo of a recent output."""

    text: str     # the matched output, verbatim
    ratio: float  # the winning directional overlap ratio


def normalize_text(text: str) -> str:
    """Drop whitespace and punctuation, lowercase — ASR transcripts carry no
    punctuation while broadcast text does; without this the ratio dilutes."""

    return "".join(
        ch.lower()
        for ch in str(text or "")
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def lcs_length(a: str, b: str) -> int:
    """Longest common subsequence: the most characters two strings can share
    while keeping their order. Broadcast and transcript lengths stay in the
    hundreds, so the O(len_a * len_b) walk costs microseconds."""

    if len(a) < len(b):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for ch in a:
        current = [0]
        for index, other in enumerate(b, 1):
            if ch == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    return previous[-1]


def echo_ratio(a: str, b: str) -> float:
    """Bidirectional sequential overlap: one string being a short fragment of
    the other must match as strongly as an equal-length near-copy."""

    if not a or not b:
        return 0.0
    matched = lcs_length(a, b)
    return max(matched / len(a), matched / len(b))


class EchoGuard:
    """Rolling memory of what the robot said, judged without any model."""

    def __init__(
        self,
        *,
        window: int = ECHO_WINDOW,
        threshold: float = ECHO_THRESHOLD,
        min_chars: int = ECHO_MIN_CHARS,
    ) -> None:
        self._outputs: deque[str] = deque(maxlen=max(1, window))
        self._threshold = float(threshold)
        self._min_chars = max(0, int(min_chars))

    def note_output(self, text: str) -> None:
        """Record one spoken output at the moment playback starts."""

        value = str(text or "").strip()
        if value:
            self._outputs.append(value)

    def match(self, input_text: str) -> EchoMatch | None:
        """Echo verdict for an incoming input: the matched output, or None
        when the input is no replay of recent speech."""

        text = normalize_text(input_text)
        if len(text) < self._min_chars:
            return None
        for output in reversed(self._outputs):
            normalized = normalize_text(output)
            if len(normalized) < self._min_chars:
                continue
            ratio = echo_ratio(text, normalized)
            if ratio >= self._threshold:
                return EchoMatch(text=output, ratio=round(ratio, 3))
        return None
