# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Canonical Markdown agenda, written by TodoBrain and read by other brains."""


class TodoContent:
    def __init__(self):
        self._items = {}

    def read(self, session_id):
        return self._items.get(session_id, "")

    def put(self, session_id, markdown):
        if not isinstance(markdown, str):
            raise TypeError("Todo must be Markdown text")
        self._items[session_id] = markdown
