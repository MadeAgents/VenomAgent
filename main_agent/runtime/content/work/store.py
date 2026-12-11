# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Work records and generated agenda; no execution or model callbacks."""
from .todo import TodoContent


class WorkContent:
    def __init__(self, tasks, plans=None, missions=None, reminders=None, inputs=None, frames=None):
        self.tasks, self.plans = tasks, plans
        self.missions, self.reminders = missions, reminders
        self.inputs, self.frames = inputs, frames
        self.agenda = TodoContent()

    def put_todo(self, session_id, markdown):
        self.agenda.put(session_id, markdown)

    def todo(self, session_id):
        return self.agenda.read(session_id)
