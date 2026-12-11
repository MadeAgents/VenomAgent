# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Runtime event subscriptions combined with content-owned selection rules."""
from copy import deepcopy
from .content.selection import ContentSelection, owner_key


class RuntimeSubscriptions:
    def __init__(self, runtime):
        self.selection = ContentSelection(runtime.content, runtime.views.content_views)
        self.runtime = runtime
        self._events, self._event_options = {}, {}
        self._delivering = set()

    def __getattr__(self, name):
        return getattr(self.selection, name)

    def update(self, context, kind, name, *, action="subscribe", options=None, wake=None):
        if kind == "content":
            return self.select_content(context, name, action=action, options=options)
        if kind != "event" or action not in {"subscribe", "unsubscribe"}:
            raise ValueError("Use content/event and subscribe/unsubscribe")
        if self.runtime._closed:
            raise RuntimeError("Runtime is closed")
        if options is not None and not isinstance(options, dict):
            raise ValueError("Subscription options must be an object")
        options = deepcopy(options or {})
        key = owner_key(context)
        definition = self.runtime.events.definition(name)
        if not definition["triggerable"]:
            raise ValueError("memory.changed refreshes content only; it does not trigger a brain")
        rules = self._events.setdefault(key, {})
        if action == "unsubscribe":
            previous = rules.pop(name, None)
            if previous:
                previous.close()
            self._event_options.setdefault(key, {})[name] = None
        else:
            if options.get("session_id", context.session_id) != context.session_id:
                raise ValueError("An event subscription must use the caller's session")
            if wake is None and context.scope not in {"interaction", "task"}:
                raise ValueError("This owner must provide its existing wake callback")
            filters = dict(options)
            def receive(event):
                if event.session_id not in {context.session_id, "runtime"}:
                    return
                if key in self._delivering:
                    return
                self._delivering.add(key)
                try:
                    (wake or self.runtime._wake_subscriber)(context, name, event)
                finally:
                    self._delivering.discard(key)
            subscription = self.runtime.subscribe(name, filters, callback=receive)
            previous = rules.get(name)
            rules[name] = subscription
            self._event_options.setdefault(key, {})[name] = filters
            if previous:
                previous.close()
        return {"kind": kind, "name": name, "action": action}

    def event_allowed(self, context, name, event):
        if event.session_id not in {context.session_id, "runtime"}:
            return False
        rule = self._event_options.get(owner_key(context), {}).get(name, {})
        return rule is not None and all(getattr(event, key, event.data.get(key)) == value
                                       for key, value in rule.items())


    def close(self):
        for rules in self._events.values():
            for subscription in rules.values():
                subscription.close()
        self._events.clear()
        self._event_options.clear()
        self.close_content()

    def forget_task(self, task_id):
        for mapping in (self._events, self._event_options):
            for key in tuple(mapping):
                if key[0] == "task" and key[2] == task_id:
                    rows = mapping.pop(key)
                    if mapping is self._events:
                        for subscription in rows.values():
                            subscription.close()
        self.forget_content(task_id)
