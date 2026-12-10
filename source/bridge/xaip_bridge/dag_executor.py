"""Execute a validated plan in dependency order with one safety decision per step."""
from __future__ import annotations

import re

from xaip_bridge.blast_gate import CONFIRMATION_REQUIRED, HARD_REFUSED
from xaip_bridge.code_inspector import format_diff, format_file_view
from xaip_bridge.dev_hands import diagnose_failures
from xaip_bridge.fuzzy_router import ActionPlan
from xaip_bridge.plan_ir import NodeRef, Op, StepResult
from xaip_bridge.xaip_client import XAIPError


class DAGExecutor:
    def __init__(self, gate, hands, *, dispatch=None, native=None):
        self.gate = gate
        self.hands = hands
        self.dispatch = dispatch
        self.native = native

    def execute(self, dag, state) -> list[StepResult]:
        audit = self.gate.audit_dag(dag)
        has_r3 = any(item.ring == "R3" for item in audit)
        results = {}
        for node, verdict in zip(dag.nodes, audit):
            ring, refusal = verdict.ring, verdict.reason
            if verdict.status in {HARD_REFUSED, CONFIRMATION_REQUIRED}:
                arms = verdict.status == CONFIRMATION_REQUIRED
                state.pending_r3_action = ActionPlan("R3", str(node.op), "", reason=refusal) if arms else None
                summary = f"Confirmation required for {node.op}." if arms else f"Blocked: {refusal}"
                results[node.id] = StepResult(
                    node.id, node.op, ring, verdict.status, summary=summary,
                    blocked_reason=refusal, confirmation_armed=arms,
                )
                break
            if refusal or (has_r3 and ring == "R2"):
                message = refusal or "Reversible changes require a plan without an irreversible step."
                results[node.id] = StepResult(node.id, node.op, ring, "clarify", summary=message)
                # An unresolved clause cannot authorize any later mutation.
                if not has_r3:
                    break
                continue
            try:
                for dependency in node.depends_on:
                    if dependency not in results or results[dependency].status != "ok":
                        raise ValueError(f"Step {dependency} did not produce a verified result.")
                args = {}
                for name, value in node.args.items():
                    if isinstance(value, NodeRef):
                        producer = results.get(value.node_id)
                        if producer is None or producer.status != "ok":
                            raise ValueError(f"Step {value.node_id} did not produce a verified result.")
                        value = producer.data if value.field == "data" else producer.data[value.field]
                    args[name] = value
                data, summary = self._operate(node, args, state)
            except (OSError, KeyError, TypeError, ValueError, XAIPError) as error:
                data, summary = {"error": str(error)}, str(error)
            status = data.get("status") or ("error" if data.get("error") else "ok")
            results[node.id] = StepResult(node.id, node.op, ring, status, data, summary,
                                          tx_id=data.get("tx_id"))
        return list(results.values())

    def _operate(self, node, args, state):
        op = node.op
        repo = args.get("repo", "")
        registry = self.hands.registry
        if op is Op.GIT_STATUS:
            data = registry.inspect_project(repo, force=True)
            return data, registry.describe_status(repo, snapshot=data)
        if op is Op.GIT_DIFF_SUMMARY:
            data = registry.repo_diff_summary(repo)
            return data, format_diff(data)
        if op is Op.GIT_COMMITS:
            data = registry.repo_recent_commits(repo)
            lines = [f"{row['hash']} {row['subject']}" for row in data.get("commits", [])
                     if "hash" in row]
            return data, "\n".join(lines) or registry.describe_commits(repo)
        if op is Op.READ_FILE:
            data = registry.read_repo_file(repo, args["path"], args.get("start_line", 1),
                                           args.get("max_lines", 60))
            if not data["ok"]:
                data["error"] = data["reason"]
            return data, format_file_view(data)
        if op is Op.SEARCH_CODE_AST:
            data = self.hands.search_code_ast(repo, args["query"], path=args.get("path", ""))
            return data, data.get("error") or ("\n".join(
                f"{row['path']}:{row['line']} {row['kind']} {row['symbol']}"
                for row in data["matches"]
            ) or "No matching Python symbols found.")
        if op is Op.RUN_TESTS:
            data = self.hands.run_tests(repo, args.get("suite", "core"))
            if not data.get("verified") and not data.get("error"):
                data["error"] = f"Pytest exited {data['returncode']} without verified results."
            return data, data.get("error") or (
                f"Core tests: {data['passed']} passed, {data['failed']} failed, "
                f"{data['skipped']} skipped in {data['duration_s']}s."
            )
        if op is Op.DIAGNOSE_FAILURES:
            run = args.get("run")
            if run is None:
                return {"error": "Run tests in the same plan before diagnosing failures."}, (
                    "Run tests in the same plan before diagnosing failures."
                )
            summary = diagnose_failures(run, args.get("diff"))
            return {
                "passed": run.get("passed", 0),
                "failed": run.get("failed", 0),
                "skipped": run.get("skipped", 0),
                "verified": bool(run.get("verified")),
            }, summary
        if op is Op.STAGE_COMMIT_MSG:
            diff = args.get("diff") or registry.repo_diff_summary(repo)
            data = self.hands.stage_commit(repo, diff, args.get("run"))
            return data, data.get("error") or f"Staged {data['draft']}: {data['message']}"
        if op is Op.STAGE_NOTE:
            data = self.hands.stage_note(repo, args["text"])
            return data, data.get("error") or f"Staged {data['draft']}."
        if op is Op.LIST_STAGE:
            data = self.hands.list_stage(args.get("draft", ""))
            return data, data.get("error") or data.get("message") or (
                "\n".join(data.get("drafts", [])) or "No staged drafts."
            )
        if self.dispatch and op in {Op.INSPECT_FILE, Op.LIST_WORKSPACE, Op.COPY_FILE, Op.MOVE_FILE, Op.UNDO}:
            source = args.get("path")
            destination = args.get("destination")
            command = str(op)
            if op in {Op.COPY_FILE, Op.MOVE_FILE}:
                if not all(re.fullmatch(r"[\w./\\-]+", value or "") for value in (source, destination)):
                    return {"status": "clarify"}, "Use exact unambiguous source and destination paths."
                command = f"{op} {source} {'into' if op is Op.COPY_FILE else 'to'} {destination}"
            plan = ActionPlan(node.ring, str(op), command, source, destination, confidence=.95)
            decision = self.gate.authorize(plan, state)
            if decision.status != "execute":
                return {"status": decision.status}, decision.message
            summary, status, executed, tx, _ = self.dispatch(decision.plan)
            if executed and op in {Op.COPY_FILE, Op.MOVE_FILE} and not tx:
                return {"status": "unverified"}, "The kernel returned no verified undo receipt."
            if executed and plan.target_file:
                state.last_file = plan.target_file
            return {"tx_id": tx, "status": status, "executed": executed, "path": source}, summary
        if self.native:
            return self.native(node, args, state)
        return {"error": "Operator unavailable in this session."}, "Operator unavailable in this session."
