"""Blast-Radius Physics: the single choke point every action passes through.

R0 observational and R1 staged cost nothing. R2 is optimistic but must carry an
authenticated undo receipt. R3 is never automatic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from xaip_bridge.fuzzy_router import ActionPlan, ConversationState, UndoEntry
from xaip_bridge.plan_ir import NodeRef, Op, operator_ring
from xaip_bridge.workspace_policy import WorkspacePolicy, is_kernel, protected_path, validate_path

R0_MIN = 0.50
R1_MIN = 0.50
R2_MIN = 0.72

R0_INTENTS = {"inspect", "list", "preview", "status", "memory", "undo", "chat", "clipboard"}
R1_INTENTS = {"stage", "draft", "clipboard"}
R2_INTENTS = {"copy", "move", "rename", "report"}
R3_INTENTS = {"delete", "kill", "shell", "outside"}

HARD_REFUSED = "blocked"
CONFIRMATION_REQUIRED = "confirmation_required"
HARD_OPS = {Op.PATH_ESCAPE, Op.SECRET_READ, Op.R3_BLOCKED}
UNDO_HINT = "Done - say 'undo' if you didn't want that."


@dataclass
class GateDecision:
    status: str
    plan: ActionPlan
    message: str = ""
    undo_hint: str = ""
    confirmation_armed: bool = False


@dataclass(frozen=True)
class NodeVerdict:
    ring: str
    status: str = "execute"
    reason: str = ""


class BlastGate:
    def __init__(self, root, registry=None):
        self.root = Path(root).resolve()
        self._kernel_root = is_kernel(path=self.root)
        self.registry = registry
        self.policy = WorkspacePolicy(root, registry)

    # -- classification --------------------------------------------------
    def _escapes(self, value: str | None) -> bool:
        if not value:
            return False
        try:
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = self.root / candidate
            candidate = candidate.resolve()
            return not candidate.is_relative_to(self.root)
        except (OSError, ValueError):
            return True

    def classify(self, plan: ActionPlan) -> ActionPlan:
        if plan.canonical_command and plan.intent != "chat":
            from xaip_bridge.routing_v2 import unsafe_operator

            hazard = unsafe_operator(plan.canonical_command)
            if hazard and (plan.ring != "R3" or hazard in HARD_OPS):
                intent = {Op.DELETE_FILE: "delete", Op.SHELL_EXEC: "shell",
                          Op.GIT_MUTATE: "git_mutate"}.get(hazard, "outside")
                return ActionPlan("R3", intent, plan.canonical_command,
                                  confidence=plan.confidence, reason="unsafe canonical command")
        for value in (plan.target_file, plan.dest_dir):
            if value and (protected_path(value) or ".." in re.split(r"[\\/]", value)):
                return ActionPlan("R3", "outside", plan.canonical_command, confidence=plan.confidence,
                                  reason="path is protected or outside authorized workspace access")
            if self._escapes(value):
                return ActionPlan(
                    "R3",
                    "outside",
                    plan.canonical_command,
                    target_file=plan.target_file,
                    dest_dir=plan.dest_dir,
                    confidence=plan.confidence,
                    reason="path resolves outside the authorized workspace root",
                )
        if self.registry is not None and (plan.ring != "R0" or plan.intent in R2_INTENTS):
            for value in (plan.target_file, plan.dest_dir):
                if not value:
                    continue
                owner = self.registry.read_only_owner(value, base=self.root)
                if owner is not None:
                    return ActionPlan(
                        "R3",
                        "read_only",
                        plan.canonical_command,
                        target_file=plan.target_file,
                        dest_dir=plan.dest_dir,
                        confidence=plan.confidence,
                        reason=f"'{owner.name}' is registered read-only",
                    )
        if plan.intent in R2_INTENTS and self._kernel_root:
            return ActionPlan("R3", "read_only", plan.canonical_command, confidence=plan.confidence,
                              reason="ProjectX is permanently R0-locked")
        if plan.intent in R3_INTENTS:
            plan.ring = "R3"
            return plan
        if plan.intent in R0_INTENTS:
            plan.ring = "R0"
        elif plan.intent in R1_INTENTS:
            plan.ring = "R1"
        elif plan.intent in R2_INTENTS:
            plan.ring = "R2"
        return plan

    def _describe(self, plan: ActionPlan) -> str:
        name = Path(plan.target_file).name if plan.target_file else "that"
        if plan.intent == "read_only":
            return "Changing a read-only project"
        if plan.intent == "delete":
            return f"Deleting {name} permanently"
        if plan.intent == "kill":
            return "Stopping a running process"
        if plan.intent == "shell":
            return "Running a shell command"
        if plan.intent == "outside":
            return "Touching a path outside your workspace"
        return f"{plan.intent.capitalize()} on {name}"

    def audit_dag(self, dag) -> list[NodeVerdict]:
        """Check every operator and bound argument before the first dispatch."""
        from xaip_bridge.routing_v2 import REPO_OPS, mentioned_repo, unsafe_operator

        verdicts = []
        seen = {}
        for node in dag.nodes:
            ring = max(operator_ring(node.op), node.ring if node.ring in {"R0", "R1", "R2", "R3"} else "R3")
            refusal = ""
            hard = node.op in HARD_OPS or not isinstance(node.op, Op)
            if node.id in seen or not set(node.depends_on).issubset(seen):
                refusal = "Invalid, forward, or duplicate dependency."
            for arg, value in node.args.items():
                if isinstance(value, NodeRef):
                    producers = {"diff": Op.GIT_DIFF_SUMMARY, "run": Op.RUN_TESTS}
                    if (arg not in producers or seen.get(value.node_id) != producers[arg]
                            or value.node_id not in node.depends_on or value.field != "data"):
                        refusal = "Invalid reference to a prior typed result."
                elif not isinstance(value, (str, int)):
                    refusal = "Invalid argument type."
            if refusal and any(k in node.args for k in ("repo", "path", "destination", "command")):
                ring, hard = "R3", True
            repo = node.args.get("repo")
            if repo is not None and not isinstance(repo, str):
                ring, refusal, hard = "R3", "Invalid workspace target.", True
                repo = None
            if node.op in REPO_OPS and not repo:
                refusal = refusal or "Name a watched repository for this step."
            hazard = unsafe_operator(node.raw_clause)
            if hazard or ring == "R3":
                ring = "R3"
                hard = hard or hazard in HARD_OPS
            spoken_repo = mentioned_repo(node.raw_clause, self.registry)
            spoken_refusal = (self.policy.refusal(ring, spoken_repo)
                              if spoken_repo and spoken_repo != repo and ring != "R0" else "")
            policy_refusal = spoken_refusal or self.policy.refusal(ring, repo)
            if policy_refusal:
                refusal = policy_refusal
                if ring != "R0":
                    ring, hard = "R3", True
            if ring == "R3":
                refusal = refusal or ("Protected paths and immutable policy cannot be overridden."
                                      if hard else "This action requires explicit authorization.")
            workspace = self.registry.find(repo) if repo and self.registry else None
            root = Path(workspace.path) if workspace else self.root
            for arg in ("path", "destination"):
                value = node.args.get(arg)
                if value:
                    try:
                        if not isinstance(value, str):
                            raise ValueError("path must be resolved before execution")
                        validate_path(root, value)
                    except (OSError, RuntimeError, ValueError) as error:
                        ring, refusal, hard = "R3", str(error), True
            if node.op in {Op.COPY_FILE, Op.MOVE_FILE}:
                if root.resolve() != self.root.resolve():
                    ring, refusal, hard = "R3", "File changes are exclusive to the active workspace.", True
                elif not node.args.get("path") or not node.args.get("destination"):
                    refusal = refusal or "Name a file and an existing destination folder."
            if ring == "R2" and dag.confidence < R2_MIN:
                refusal = "A reversible change needs a more certain interpretation."
            if node.op is Op.UNRESOLVED:
                refusal = refusal or "I couldn't identify that step."
            status = (HARD_REFUSED if hard else CONFIRMATION_REQUIRED) if ring == "R3" else (
                "clarify" if refusal else "execute")
            verdicts.append(NodeVerdict(ring, status, refusal))
            seen[node.id] = node.op
        return verdicts

    # -- authorization ---------------------------------------------------
    def authorize(self, plan: ActionPlan, state: ConversationState) -> GateDecision:
        plan = self.classify(plan)

        if plan.ring == "R3":
            if plan.intent in {"read_only", "outside", "secret_read", "blocked", "path_escape"}:
                state.pending_r3_action = None
                return GateDecision(HARD_REFUSED, plan, "Blocked: " + (
                    plan.reason or "The target is outside authorized workspace access."
                ).rstrip(".") + ".")
            state.pending_r3_action = plan
            message = (
                f"{self._describe(plan)} cannot be undone from a receipt, "
                "so I will not do it on my own. Say confirm if you really want it."
            )
            return GateDecision(CONFIRMATION_REQUIRED, plan, message, confirmation_armed=True)

        threshold = {"R0": R0_MIN, "R1": R1_MIN, "R2": R2_MIN}.get(plan.ring, R2_MIN)
        if plan.confidence < threshold:
            return GateDecision(
                "clarify",
                plan,
                "I'm not sure which file or folder you mean. Tell me the name again?",
            )

        return GateDecision("execute", plan, undo_hint=UNDO_HINT if plan.ring == "R2" else "")

    # -- confirmation ----------------------------------------------------
    def confirm(self, state: ConversationState, utterance: str) -> GateDecision:
        pending = state.pending_r3_action
        if pending is None:
            return GateDecision("nothing_pending", ActionPlan("R3", "none", ""), "")
        if re.fullmatch(r"confirm(?:ed)?[.!]?", (utterance or "").strip(), re.I):
            state.pending_r3_action = None
            return GateDecision("execute", pending, "Confirmed.")
        return GateDecision("still_pending", pending, "Still waiting for an explicit confirm.")

    # -- undo stack ------------------------------------------------------
    def record_execution(self, state: ConversationState, tx_id: str, plan: ActionPlan) -> UndoEntry:
        entry = UndoEntry(
            tx_id=tx_id,
            intent=plan.intent,
            target=plan.target_file,
            dest=plan.dest_dir,
            label=plan.canonical_command,
        )
        state.undo_stack.append(entry)
        state.last_tx_id = tx_id
        return entry

    def pop_undo(self, state: ConversationState) -> UndoEntry | None:
        if not state.undo_stack:
            state.last_tx_id = None
            return None
        entry = state.undo_stack.pop()
        state.last_tx_id = state.undo_stack[-1].tx_id if state.undo_stack else None
        return entry
