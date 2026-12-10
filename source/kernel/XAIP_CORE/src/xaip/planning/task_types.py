"""Serializable native task contracts. Scores never replace hard constraints."""
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class WorkspaceState:
    root: str = ''
    files: dict = field(default_factory=dict)
    directories: list = field(default_factory=list)
    project_roots: list = field(default_factory=list)
    root_identity: dict = field(default_factory=dict)
    table_schemas: dict = field(default_factory=dict)
    schema: str = 'projectx-workspace-v1'

    def to_dict(self): return asdict(self)


@dataclass
class TaskIntent:
    request: str
    actions: list = field(default_factory=list)
    constraints: dict = field(default_factory=lambda: {'preserve_backups': True, 'preserve_python_names': True, 'rename_allowed': False, 'exclude': []})
    conditions: list = field(default_factory=list)
    entities: list = field(default_factory=list)
    unsupported: list = field(default_factory=list)
    clarification: str | None = None
    schema: str = 'projectx-intent-v1'

    def to_dict(self): return asdict(self)


@dataclass
class TaskPlan:
    task_id: str
    intent: dict
    actions: list = field(default_factory=list)
    constraints: dict = field(default_factory=dict)
    preconditions: list = field(default_factory=list)
    verification: list = field(default_factory=list)
    schema: str = 'projectx-task-plan-v1'

    def to_dict(self): return asdict(self)


@dataclass
class TaskEpisode:
    task_id: str
    tx_id: str | None
    intent: dict
    outcome: str
    evidence: list = field(default_factory=list)
    resources: dict = field(default_factory=dict)
    actions: list = field(default_factory=list)
    schema: str = 'projectx-task-episode-v1'

    def to_dict(self): return asdict(self)
