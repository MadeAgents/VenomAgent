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

from pathlib import Path

from main_agent.memory.storage.namespace import namespaced_memory_root


DEFAULT_MEMORY_ROOT = Path("data/memory")
AGENT_STATE_DIRNAME = "agent_persona"


def memory_root() -> Path:
    """Return the root directory for persistent multimodal memory/state."""
    return namespaced_memory_root(DEFAULT_MEMORY_ROOT)


def agent_state_dir() -> Path:
    """Runtime agent state lives with the rest of multimodal memory data."""
    return memory_root() / AGENT_STATE_DIRNAME


def agent_state_path(filename: str) -> Path:
    """Return the canonical path for a runtime agent state file."""
    return agent_state_dir() / filename




def mission_state_path() -> Path:
    """Return the single agent-wide Mission State document path."""
    return agent_state_path("mission_state.json")


def reminder_state_path() -> Path:
    """Return the agent-wide Reminder document path."""

    return agent_state_path("reminder_state.json")
