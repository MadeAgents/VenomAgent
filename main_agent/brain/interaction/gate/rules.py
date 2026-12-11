# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Deterministic input rules that run in front of the gate model: stop
intents and wake-name hits must never wait for (or depend on) an LLM."""

from __future__ import annotations

from main_agent.contracts import BrainInput

from .echo import normalize_text


# Stop words trigger by containment: a real stop is often shouted mid-speech
# or repeated ("你快停下啊", "停停停"), so whole-utterance matching misses it.
# Bare 停 subsumes the 停-family (停下/停止/停下来/停一下); each entry still
# names the vocabulary explicitly.
STOP_CONTAINS = ("别动", "停下来", "停一下", "停下", "停止", "停")
# Whole-utterance soft stops: as substrings these words carry other meanings
# ("取消吗" is a question, not a command), so they only trigger verbatim.
STOP_EXACT = frozenset({"别做了", "不用了", "取消", "cancel", "stop"})
# Phrases where 停 is not an imperative: negations of stopping, and the
# locative/pause readings of the bare character.
STOP_GUARDS = ("别停", "不要停", "不许停", "不能停", "不可以停", "停在", "停顿")


def looks_like_stop(text: str) -> bool:
    normalized = "".join(str(text or "").lower().split()).rstrip("。！!？?")
    if any(guard in normalized for guard in STOP_GUARDS):
        return False
    if normalized in STOP_EXACT:
        return True
    return any(stem in normalized for stem in STOP_CONTAINS)


# The robot's name and common ASR homophones (xiǎo ōu). Hearing the name is
# a deterministic wake signal: the utterance is addressed at the robot, so it
# submits without the gate model. Rare compounds that merely contain the name
# (e.g. 缩小欧洲) overmatch — the cost is one ordinary model turn.
WAKE_NAME_TOKENS = ("小欧", "小偶", "晓欧", "小鸥", "筱欧", "小藕", "小欧欧")


def calls_robot_name(text: str) -> bool:
    # Containment over the normalized utterance — the same treatment as the
    # stop rule — so a wake word anywhere in the sentence, even split by
    # stray ASR punctuation or spaces, counts as addressed speech.
    value = normalize_text(text)
    return any(token in value for token in WAKE_NAME_TOKENS)


def is_stop(observation: BrainInput) -> bool:
    text = str(observation.text.value or "").strip() if observation.text else ""
    return bool(observation.metadata.get("stop_intent") or looks_like_stop(text))
