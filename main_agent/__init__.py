# Copyright 2026 OPPO
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Main agent package.

Keep ``__init__`` lazy: offline tooling (replay, conversion, scoring) imports
light submodules of this package and must not require the OpenCV / LLM
stacks to be healthy at import time.
"""

from __future__ import annotations

__all__ = ["MainAgent", "AgentSessionFactory", "load_session_defaults"]


def __getattr__(name: str):
    if name in {"AgentSessionFactory", "load_session_defaults"}:
        from .session import AgentSessionFactory, load_session_defaults

        return {"AgentSessionFactory": AgentSessionFactory, "load_session_defaults": load_session_defaults}[name]
    if name == "MainAgent":
        from .agent import MainAgent

        return MainAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
