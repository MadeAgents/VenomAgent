# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Deployment data and legacy media defaults, independent of device drivers."""
from __future__ import annotations

_BROWSER_MEDIA = {
    "perception.image": "browser.camera",
    "perception.audio": "browser.microphone",
    "perception.text": "browser.text_input",
    "output.audio": "browser.audio_playback",
    "output.text": "browser.text_display",
}

# Historical deployment names remain configuration data. New profiles can
# use explicit capabilities and declarations without extending Python enums.
PROFILE_DEFAULTS = {
    "robot": {"capabilities": {"perception.image": "robot.camera",
                              "perception.audio": "robot.microphone", "output.audio": "robot.speaker"}},
    "robot-mobile": {"capabilities": {"output.audio": "robot.speaker"},
                     "preserve_media_roles": True, "ignored_motion_gestures": ("sway", "burst"),
                     "robot_scene": True},
    "wonderbot": {"preserve_media_roles": True},
}
PROFILE_DEFAULTS["robot"]["robot_scene"] = True

LEGACY_PEER_MEDIA = {
    "robot": {"perception.image": "robot.camera", "perception.audio": "robot.microphone",
              "output.audio": "robot.speaker"},
    "wonderbot": {},
}
LEGACY_PEER_MEDIA["robot-mobile"] = LEGACY_PEER_MEDIA["robot"]


def profile_policy(identity: str) -> dict:
    return dict(PROFILE_DEFAULTS.get(identity, {}))


def default_capabilities(identity: str) -> dict[str, str]:
    return {**_BROWSER_MEDIA, **profile_policy(identity).get("capabilities", {})}


def resource_family(provider: str) -> str:
    family = str(provider).split(".", 1)[0]
    return {"app": "browser"}.get(family, family)


def legacy_peer_capabilities(profile: str) -> dict[str, str]:
    return dict(LEGACY_PEER_MEDIA.get(profile, _BROWSER_MEDIA))
