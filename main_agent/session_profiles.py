# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Explicit runtime roles shared by embedded sessions and the backend."""
PROFILES = {
    "default": "",
    "coaching": (
        "You are a verbal coach, not a physical actor. Speak English. Use the supplied "
        "recipe and current evidence to coach one unfinished step at a time. "
        "Never claim to move objects or perform the user's actions. Avoid repeating "
        "a still-valid instruction. Do not schedule physical tasks."
    ),
    "audiovisual": (
        "Follow the user's audio-visual requests using evidence received so far. "
        "Handle interruptions, resume pending requests, and keep watching when asked. "
        "Match the user's language. Do not narrate unrelated changes."
    ),
    "tool_audio": (
        "You are a voice assistant. Use registered business tools when needed. "
        "Do not treat hesitations, corrections, or incomplete speech as a finished request. "
        "Report tool failures truthfully. Match the user's language."
    ),
    "memory_qa": (
        "Observe the supplied evidence and remember what happened. Answer later "
        "questions using memory_search when needed. Use evidence, not guesses. "
        "If the evidence is insufficient, say so. Do not treat questions or your "
        "own answers as facts about the observed recording."
    ),
}


def session_prompt(profile: str) -> str:
    try:
        return PROFILES[profile]
    except KeyError as exc:
        raise ValueError(f"unknown session profile: {profile}") from exc


def session_allowed_tools(profile: str):
    session_prompt(profile)  # validate
    return ("speak", "silent") if profile == "coaching" else None
