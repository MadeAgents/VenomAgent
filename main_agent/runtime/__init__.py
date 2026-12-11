# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Public Runtime contracts, loaded lazily to keep content independent."""
from importlib import import_module

_EXPORTS = {'DEFAULT_TASK_PRIORITY': ('main_agent.runtime.content.work.contracts', 'DEFAULT_TASK_PRIORITY'),
 'TASK_PRIORITY_LABELS': ('main_agent.runtime.content.work.contracts', 'TASK_PRIORITY_LABELS'),
 'Task': ('main_agent.runtime.content.work.contracts', 'Task'),
 'TaskState': ('main_agent.runtime.content.work.contracts', 'TaskState'),
 'task_priority_from_label': ('main_agent.runtime.content.work.contracts', 'task_priority_from_label'),
 'task_priority_label': ('main_agent.runtime.content.work.contracts', 'task_priority_label'),
 'BrainOutput': ('main_agent.runtime.execution.control', 'BrainOutput'),
 'ControlOutcome': ('main_agent.runtime.execution.control', 'ControlOutcome'),
 'RuntimeControl': ('main_agent.runtime.execution.control', 'RuntimeControl'),
 'parse_llm_response': ('main_agent.runtime.execution.control', 'parse_llm_response'),
 'DeferredBoard': ('main_agent.runtime.content.perception.deferred', 'DeferredBoard'),
 'DeferredInput': ('main_agent.runtime.content.perception.deferred', 'DeferredInput'),
 'RuntimeIngress': ('main_agent.runtime.input.ingress', 'RuntimeIngress'),
 'ObservationHub': ('main_agent.runtime.content.perception.observations', 'ObservationHub'),
 'ObservationSubscription': ('main_agent.runtime.content.perception.observations', 'ObservationSubscription'),
 'RuntimeObservability': ('main_agent.runtime.observability', 'RuntimeObservability'),
 'RuntimeSignal': ('main_agent.runtime.observability', 'RuntimeSignal'),
 'RuntimeTurn': ('main_agent.runtime.observability', 'RuntimeTurn'),
 'Plan': ('main_agent.runtime.content.work.plans', 'Plan'),
 'PlanBoard': ('main_agent.runtime.content.work.plans', 'PlanBoard'),
 'PlanStep': ('main_agent.runtime.content.work.plans', 'PlanStep'),
 'PlanStateError': ('main_agent.runtime.content.work.plans', 'PlanStateError'),
 'RuntimeReviewScheduler': ('main_agent.runtime.scheduling.review', 'RuntimeReviewScheduler'),
 'TaskScheduler': ('main_agent.runtime.scheduling.task', 'TaskScheduler'),
 'RuntimeSubscription': ('main_agent.runtime.scheduling.events', 'RuntimeSubscription'),
 'AgentRuntime': ('main_agent.runtime.service', 'AgentRuntime'),
 'RuntimeState': ('main_agent.runtime.content.state', 'RuntimeState'),
 'RuntimeStateIssue': ('main_agent.runtime.content.state', 'RuntimeStateIssue'),
 'RuntimeStateSnapshot': ('main_agent.runtime.content.state', 'RuntimeStateSnapshot'),
 'TaskFrameBoard': ('main_agent.runtime.content.work.task_frames', 'TaskFrameBoard'),
 'TaskFrameSnapshot': ('main_agent.runtime.content.work.task_frames', 'TaskFrameSnapshot'),
 'TaskInbox': ('main_agent.runtime.content.work.task_inputs', 'TaskInbox'),
 'TaskSupplement': ('main_agent.runtime.content.work.task_inputs', 'TaskSupplement'),
 'TaskBoard': ('main_agent.runtime.content.work.tasks', 'TaskBoard'),
 'TaskStateError': ('main_agent.runtime.content.work.tasks', 'TaskStateError'),
 'RuntimeEvent': ('main_agent.runtime.content.memory.timeline', 'RuntimeEvent'),
 'RuntimeSegment': ('main_agent.runtime.content.memory.timeline', 'RuntimeSegment'),
 'RuntimeSummary': ('main_agent.runtime.content.memory.timeline', 'RuntimeSummary'),
 'RuntimeTimeline': ('main_agent.runtime.content.memory.timeline', 'RuntimeTimeline'),
 'InteractionRuntimeView': ('main_agent.runtime.content.views.provider', 'InteractionRuntimeView'),
 'RuntimeViewProvider': ('main_agent.runtime.content.views.provider', 'RuntimeViewProvider'),
 'TaskRuntimeView': ('main_agent.runtime.content.views.provider', 'TaskRuntimeView'),
 'ContentRegistry': ('main_agent.runtime.content.registry', 'ContentRegistry'),
 'ContentWriteResult': ('main_agent.runtime.content.registry', 'ContentWriteResult'),
 'ContentStore': ('main_agent.runtime.content.store', 'ContentStore')}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, symbol = _EXPORTS[name]
    value = getattr(import_module(module), symbol)
    globals()[name] = value
    return value
