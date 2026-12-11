# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""External retrieval orchestration; publish results before assembling content views."""
import inspect

from .memory_refresh import MemoryPrefill


class RuntimeContext:
    def __init__(self, views, memory):
        self.content_views = views
        self.memory = memory
        self.prefill = MemoryPrefill(self._load_memory, snapshots=views.content.memory.long_term)
        self._summary_requester = None
        self._trim_tokens = {}

    def __getattr__(self, name):
        return getattr(self.content_views, name)

    @property
    def subscriptions(self):
        return self.content_views.subscriptions

    @subscriptions.setter
    def subscriptions(self, value):
        self.content_views.subscriptions = value.selection

    async def _load_memory(self, query):
        refresh = getattr(self.memory, "refresh_objects", None) if query.pop("refresh_objects", False) else None
        loader = refresh or getattr(self.memory, "view", None)
        if not callable(loader):
            return {}
        value = loader(query=query) if refresh else loader(query)
        return await value if inspect.isawaitable(value) else value

    async def _retrieve(self, query):
        return await self.prefill.get(query)

    async def read_component(self, name, query=None):
        if name == "long_term":
            return await self._retrieve(self.content_views._interaction_memory_query(query or {}))
        return await self.content_views.read_component(name, query)

    async def read(self, source, query=None):
        query = dict(query or {})
        if source == "interaction":
            options = self.selected_content("interaction", "memory", session_id=query.get("session_id", "default"))
            pending = query.get("memory_prefetch")
            if options is None:
                query["memory_prefetch"] = {}
            elif inspect.isawaitable(pending):
                query["memory_prefetch"] = await pending
            if options is not None and query.get("memory_prefetch") is None:
                query["memory_prefetch"] = await self._retrieve(
                    self.content_views._interaction_memory_query({**query, **options}))
        elif source == "task" and query.get("include_memory", True):
            evidence = self.content_views._task_snapshot(query["task_id"], query)
            options = self.selected_content("task", "memory", session_id=evidence.session_id, task_id=evidence.task.id)
            if options is not None:
                from .content.views.provider import _with_visuals
                memory_query = _with_visuals({**query, **options, "session_id": evidence.session_id}, evidence.frames,
                    identity_frames=evidence.start_snapshot.frames if evidence.start_snapshot else ())
                memory_query["query"] = "\n".join((evidence.task.content, *(s.text for s in evidence.supplements), str(options.get("query") or "")))
                await self._retrieve(memory_query)
        elif source == "long_term":
            return await self.read_component(source, query)
        elif source == "memory":
            return await self.read_area(source, query)
        return await self.content_views.read(source, query)

    async def read_area(self, area, query=None):
        query = dict(query or {})
        if area == "memory" and "long_term" in query.get("include", ("long_term",)):
            enriched = self.content_views._interaction_memory_query({**query, **query.get("long_term", {})})
            await self._retrieve(enriched)
            query.update({key: enriched[key] for key in ("visual_frames", "identity_observations") if key in enriched})
        return await self.content.read(area, query)

    def prefetch_interaction_memory(self, *, query):
        self.prefill.prefetch(self.content_views._interaction_memory_query(query))

    async def interaction_memory(self, *, query):
        return await self._retrieve(self.content_views._interaction_memory_query(query))

    def invalidate_memory(self, reason, *, session_id=""):
        query = self.prefill.invalidate(reason, session_id=session_id)
        if query is not None:
            self.prefetch_interaction_memory(query=query)

    def history_trimmed(self, session_id, token):
        if self._trim_tokens.get(session_id) != token:
            self._trim_tokens[session_id] = token
            self.invalidate_memory("history_trim", session_id=session_id)

    def set_history_summary_requester(self, callback):
        self._summary_requester = callback

    def request_history_summary(self, session_id, events, *, force=False):
        return bool(self._summary_requester(session_id, events, force=force)) if self._summary_requester else False

    async def close(self):
        await self.prefill.close()
