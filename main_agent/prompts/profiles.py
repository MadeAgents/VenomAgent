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

"""Scene and owner prompt profile selection."""
from __future__ import annotations

import os

from .manager import PROMPTS_DIR


def _robot_scene_enabled() -> bool:
    from config import embodiment_id

    return embodiment_id() in {"robot", "robot-mobile"}


def resolve_brain_prompt_file() -> str:
    """Resolve the active scene and memory profile YAML file.

    Scene selection follows the active embodiment:
    - Robot: ``brain_v2_robot.yaml`` (or ``brain_v2_robot_{PROMPT_OWNER}.yaml``)
    - Browser / phone: ``brain_v2.yaml`` (or ``brain_v2_{PROMPT_OWNER}.yaml``)

    ``PROMPT_OWNER`` selects owner-specific overrides and raises if the target
    file is missing instead of silently falling back to the default prompt.
    """
    owner = os.getenv("PROMPT_OWNER", "").strip()
    if _robot_scene_enabled():
        if owner:
            robot_owner = f"brain_v2_robot_{owner}.yaml"
            if (PROMPTS_DIR / robot_owner).is_file():
                return robot_owner
            generic_owner = f"brain_v2_{owner}.yaml"
            if (PROMPTS_DIR / generic_owner).is_file():
                return generic_owner
            raise FileNotFoundError(
                f"PROMPT_OWNER={owner!r} requires {robot_owner} in {PROMPTS_DIR}"
            )
        robot_default = "brain_v2_robot.yaml"
        if (PROMPTS_DIR / robot_default).is_file():
            return robot_default
    if owner:
        candidate = f"brain_v2_{owner}.yaml"
        if (PROMPTS_DIR / candidate).is_file():
            return candidate
        legacy_candidate = f"brain_{owner}.yaml"
        if (PROMPTS_DIR / legacy_candidate).is_file():
            return legacy_candidate
        raise FileNotFoundError(
            f"PROMPT_OWNER={owner!r} requires {candidate} in {PROMPTS_DIR}"
        )
    return "brain_v2.yaml"


def resolve_summary_prompt_file() -> str:
    """Use production summaries for browser/mobile, preserving explicit profiles."""
    from config import embodiment_id

    if embodiment_id() in {"browser", "robot-mobile"} and not os.getenv("PROMPT_OWNER", "").strip():
        return "summary.yaml"
    return resolve_brain_prompt_file()
