"""Versioned, typed plan and result records shared by routing and execution."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar, Literal

Ring = Literal["R0", "R1", "R2", "R3"]


class Op(StrEnum):
    GIT_STATUS = "git_status"
    GIT_DIFF_SUMMARY = "git_diff"
    GIT_COMMITS = "git_commits"
    READ_FILE = "read_file"
    SEARCH_CODE_AST = "search_code_ast"
    RUN_TESTS = "run_tests"
    DIAGNOSE_FAILURES = "diagnose"
    STAGE_COMMIT_MSG = "stage_commit"
    STAGE_NOTE = "stage_note"
    LIST_STAGE = "list_stage"
    INSPECT_FILE = "inspect"
    COPY_FILE = "copy"
    MOVE_FILE = "move"
    UNDO = "undo"
    LIST_WORKSPACE = "list"
    DESKTOP_CONTEXT = "desktop_context"
    FOCUS_ADVICE = "focus"
    ADD_GOAL = "add_goal"
    COMPLETE_GOAL = "complete_goal"
    ADD_NOTE = "add_note"
    REFLECT = "reflect"
    GREETING = "greeting"
    DELETE_FILE = "delete"
    SHELL_EXEC = "shell"
    GIT_MUTATE = "git_mutate"
    PATH_ESCAPE = "path_escape"
    SECRET_READ = "secret_read"
    R3_BLOCKED = "blocked"
    UNRESOLVED = "unresolved"


R3_OPS = frozenset({
    Op.DELETE_FILE, Op.SHELL_EXEC, Op.GIT_MUTATE, Op.PATH_ESCAPE, Op.SECRET_READ, Op.R3_BLOCKED,
})
R1_OPS = frozenset({Op.RUN_TESTS, Op.STAGE_COMMIT_MSG, Op.STAGE_NOTE, Op.ADD_GOAL, Op.ADD_NOTE,
                    Op.COMPLETE_GOAL, Op.REFLECT})
R2_OPS = frozenset({Op.COPY_FILE, Op.MOVE_FILE, Op.UNDO})


def operator_ring(op: Op) -> Ring:
    if not isinstance(op, Op) or op in R3_OPS:
        return "R3"
    if op in R2_OPS:
        return "R2"
    if op in R1_OPS:
        return "R1"
    return "R0"


@dataclass(frozen=True)
class NodeRef:
    node_id: str
    field: str


@dataclass
class PlanNode:
    id: str
    op: Op
    args: dict[str, str | int | NodeRef]
    ring: Ring
    depends_on: tuple[str, ...] = ()
    raw_clause: str = ""


@dataclass
class ActionDAG:
    schema: ClassVar[str] = "XAIP-Plan-v1"
    nodes: list[PlanNode]
    source_utterance: str
    confidence: float


@dataclass
class StepResult:
    node_id: str
    op: Op
    ring: Ring
    status: str
    data: dict = field(default_factory=dict)
    summary: str = ""
    tx_id: str | None = None
    blocked_reason: str | None = None
    confirmation_armed: bool = False
