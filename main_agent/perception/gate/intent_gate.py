# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re

from .contracts import IntentDecision


_PUNCTUATION = re.compile(r"[\s，。！？、；：,.!?;:~～…]+")


class AsrIntentGate:
    """Small deterministic gate for scheduler-critical speech intents."""

    _STOP_PHRASES = frozenset({
        "停下",
        "停止",
        "取消",
        "算了",
        "别做了",
        "不要继续",
        "小欧停下",
        "小欧停止",
        "停",
        "卧槽",
        "我操",
        "闭嘴"
    })
    _NEGATED_STOP_PHRASES = frozenset({
        "不要停下",
        "不能停止",
        "不要取消",
        "别停止播放",
    })

    def inspect(self, text: str) -> IntentDecision:
        normalized = _PUNCTUATION.sub("", str(text or "").strip())
        if not normalized or normalized in self._NEGATED_STOP_PHRASES:
            return IntentDecision()
        if normalized in self._STOP_PHRASES:
            return IntentDecision(name="stop", matched_rule=normalized)
        return IntentDecision()
