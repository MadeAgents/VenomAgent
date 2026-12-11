# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Canonical Runtime content, with five semantic ownership areas.

agent: immutable shared identity, personality, duties and constraints.
perception: accepted input, media windows, presence and deferred input.
state: current self state, actions, speech and delivery lifecycle.
work: tasks, plans, missions, reminders, task-private data and Todo.
memory: timeline, summaries, coverage, tool receipts and published retrieval snapshots.

External input/execution/scheduling/Memory algorithms call these owners.
Content never imports Runtime orchestration or calls an external reader.
Registry, selection and views expose the same canonical data without extra stores.
"""
