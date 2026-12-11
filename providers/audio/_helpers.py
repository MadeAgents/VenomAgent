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

"""Shared helpers for audio providers."""

from __future__ import annotations


def is_connection_closed_error(exc: BaseException) -> bool:
    """Return True when *exc* indicates the WebSocket is already closed."""
    message = str(exc).lower()
    return (
        isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError))
        or type(exc).__name__ == "WebSocketConnectionClosedException"
        or type(exc).__name__ in {"ConnectionClosed", "ConnectionClosedOK", "ConnectionClosedError"}
        or (isinstance(exc, AttributeError) and "'nonetype' object has no attribute 'send'" in message)
        or "connection is already closed" in message
        or "websocket connection is closed" in message
        or "received 1000 (ok)" in message
    )


__all__ = ["is_connection_closed_error"]
