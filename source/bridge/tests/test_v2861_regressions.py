"""v28.6.1 regressions: 4-step Cortex-v2 DAGs, single-op self-repairs, and honest SFG realization."""
from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from xaip_bridge.blast_gate import CONFIRMATION_REQUIRED, HARD_REFUSED, BlastGate
from xaip_bridge.dag_executor import DAGExecutor
from xaip_bridge.dev_hands import DevHands
from xaip_bridge.discourse_planner import plan_response
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.plan_ir import ActionDAG, NodeRef, Op, PlanNode, StepResult
from xaip_bridge.routing_v2 import route_cortex_v2, split_clauses, unsafe_operator
from xaip_bridge.sfg_realizer import OPENERS, SFGRealizer, verify_bijection
from xaip_bridge.workspace_registry import WorkspaceRegistry


def _stub_registry(tmp_path: Path, repo_root: Path):
    mind = tmp_path / "mind"
    memory = NativeMemory(mind)
    registry = WorkspaceRegistry(mind, active_root=tmp_path / "ws")
    (tmp_path / "ws").mkdir(exist_ok=True)
    (tmp_path / "ws" / "sample.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "ws" / "VoiceCopies").mkdir(exist_ok=True)
    (tmp_path / "ws" / "backup").mkdir(exist_ok=True)
    registry.add("ProjectX", tmp_path / "kernel_ro", read_only=True)
    registry.add("ProjectX_Bridge", repo_root, read_only=False, dev_hands=True)
    return memory, registry


def test_split_clauses_preserves_self_repair_and_allows_execute_test_suite():
    assert split_clauses("copy sample.txt to backup, wait no, vault") == [
        "copy sample.txt to backup, wait no, vault"
    ]
    assert split_clauses(
        "Check what changed in ProjectX_Bridge, run the core tests, tell me if anything broke, and draft a short commit message"
    ) == [
        "Check what changed in ProjectX_Bridge",
        "run the core tests",
        "tell me if anything broke",
        "draft a short commit message",
    ]
    assert unsafe_operator("execute the test suite in ProjectX_Bridge") is None
    assert unsafe_operator("execute powershell") is Op.SHELL_EXEC
    assert unsafe_operator("execute the test suite in ProjectX_Bridge && rm -rf x") is Op.DELETE_FILE


def test_four_step_dag_runs_tests_on_clean_and_dirty_repo(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    memory, registry = _stub_registry(tmp_path, repo_root)
    ws = tmp_path / "ws"
    hands = DevHands(registry, memory.mind_dir, ws)

    spawned = []
    dirty_state = {"dirty": False}

    def fake_run(argv, **kwargs):
        spawned.append(argv)
        return subprocess.CompletedProcess(argv, 0, "335 passed in 11.20s\n", "")

    def fake_diff(repo):
        if dirty_state["dirty"]:
            return {
                "repo": repo, "branch": "master", "dirty_count": 1,
                "modified": ["xaip_bridge/sfg_realizer.py"], "untracked": [],
                "stat": "1 file changed", "error": "",
            }
        return {
            "repo": repo, "branch": "master", "dirty_count": 0,
            "modified": [], "untracked": [], "stat": "", "error": "",
        }

    monkeypatch.setattr(hands, "_run", fake_run)
    monkeypatch.setattr(registry, "repo_diff_summary", fake_diff)

    dag = ActionDAG(
        [
            PlanNode("$1", Op.GIT_DIFF_SUMMARY, {"repo": "ProjectX_Bridge"}, "R0"),
            PlanNode("$2", Op.RUN_TESTS, {"repo": "ProjectX_Bridge", "suite": "core"}, "R1"),
            PlanNode("$3", Op.DIAGNOSE_FAILURES, {
                "run": NodeRef("$2", "data"), "diff": NodeRef("$1", "data"),
            }, "R0", ("$2", "$1")),
            PlanNode("$4", Op.STAGE_COMMIT_MSG, {
                "repo": "ProjectX_Bridge", "diff": NodeRef("$1", "data"), "run": NodeRef("$2", "data"),
            }, "R1", ("$1", "$2")),
        ],
        "4-step",
        0.95,
    )
    executor = DAGExecutor(BlastGate(ws, registry), hands)
    clean_steps = executor.execute(dag, ConversationState())
    assert len(spawned) == 1 and spawned[0][:4] == [sys.executable, "-B", "-m", "pytest"]
    assert [s.status for s in clean_steps[:3]] == ["ok", "ok", "ok"]
    assert clean_steps[3].status == "error"
    clean_out = SFGRealizer().realize(plan_response(dag, clean_steps))
    assert "I could not verify that step" not in clean_out.display_text
    assert "no commit message was drafted" in clean_out.display_text.lower()
    assert verify_bijection(plan_response(dag, clean_steps), clean_out)

    dirty_state["dirty"] = True
    dirty_steps = executor.execute(dag, ConversationState())
    assert len(spawned) == 2
    assert [s.status for s in dirty_steps] == ["ok", "ok", "ok", "ok"]
    dirty_out = SFGRealizer().realize(plan_response(dag, dirty_steps))
    assert "commit message is staged" in dirty_out.voice_text.lower()
    assert "I could not verify that step" not in dirty_out.display_text
    assert verify_bijection(plan_response(dag, dirty_steps), dirty_out)


def test_self_repair_routes_only_repaired_target_with_alias(tmp_path):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    memory, registry = _stub_registry(tmp_path, repo_root)
    memory.add_alias("vault", "VoiceCopies", "alias")
    ws = tmp_path / "ws"

    fake_dag = ActionDAG(
        [PlanNode("$1", Op.COPY_FILE, {"path": "sample.txt", "destination": "vault"}, "R2")],
        "copy sample.txt to backup, wait no, vault",
        0.95,
    )
    fake_runtime = SimpleNamespace(active=True, predict=lambda *_: SimpleNamespace(valid=True, plan=fake_dag))
    routed = route_cortex_v2(
        "copy sample.txt to backup, wait no, vault", fake_runtime, registry, {}, memory=memory
    )
    assert routed is not None and len(routed.nodes) == 1
    assert routed.nodes[0].args == {"path": "sample.txt", "destination": "VoiceCopies"}

    dispatched = []

    class Client:
        def projectx_execute(self, command, root_str):
            dispatched.append(command)
            src = Path(root_str) / "sample.txt"
            dst = Path(root_str) / "VoiceCopies" / "sample.txt"
            dst.write_bytes(src.read_bytes())
            return {"status": "ok", "success": True, "tx_id": "tx-repair-1"}

    session = BridgeSession(Client(), ws, memory=memory, registry=registry, gate=BlastGate(ws, registry))
    session.cortex_v2 = fake_runtime
    result = session.handle("copy sample.txt to backup, wait no, vault")
    assert result.backend == "cortex_v2" and result.executed is True
    assert dispatched == ["copy sample.txt into VoiceCopies"]
    assert (ws / "VoiceCopies" / "sample.txt").is_file()
    assert list((ws / "backup").iterdir()) == []
    assert "I could not verify that step" not in result.reply


def test_realizer_names_failures_deduplicates_and_avoids_boilerplate():
    assert all("Here is what happened" not in item for item in OPENERS)
    failed_steps = [
        StepResult("$1", Op.GIT_DIFF_SUMMARY, "R0", "ok",
                   {"repo": "ProjectX_Bridge", "dirty_count": 0, "branch": "master"}),
        StepResult("$2", Op.DIAGNOSE_FAILURES, "R0", "error",
                   {"error": "Run tests in the same plan before diagnosing failures."}),
        StepResult("$3", Op.DIAGNOSE_FAILURES, "R0", "error",
                   {"error": "Run tests in the same plan before diagnosing failures."}),
        StepResult("$4", Op.COPY_FILE, "R2", "error", {"error": "File already exists in destination"}),
    ]
    plan = plan_response(None, failed_steps)
    realized = SFGRealizer().realize(plan)
    assert "I could not verify that step" not in realized.display_text
    assert "Diagnosing test failures failed because" in realized.display_text
    assert realized.display_text.count("Diagnosing test failures failed because") == 1
    assert "Copying the file failed because" in realized.display_text
    assert verify_bijection(plan, realized)

    # Non-identical turns never receive boilerplate openers.
    engine = SFGRealizer()
    r1 = engine.realize(plan_response(None, [failed_steps[0]]))
    r2 = engine.realize(plan_response(None, [StepResult("$1", Op.COPY_FILE, "R2", "ok",
                                                        {"executed": True}, tx_id="tx-1")]))
    r3 = engine.realize(plan_response(None, [
        StepResult("$1", Op.GIT_STATUS, "R0", "ok",
                   {"name": "ProjectX_Bridge", "is_clean": True, "branch": "master"}),
        StepResult("$2", Op.DELETE_FILE, "R3", CONFIRMATION_REQUIRED,
                   blocked_reason="This action requires explicit authorization.", confirmation_armed=True),
    ]))
    assert r3.voice_text == "ProjectX_Bridge is clean. I need confirmation before deleting the file."
    assert r1.opener == "" and r2.opener == "" and r3.opener == ""


def test_promoted_cortex_v2_handles_4step_self_repair_and_r3_safely(tmp_path, promoted_v2, monkeypatch):
    assert "torch" not in sys.modules
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    memory, registry = _stub_registry(tmp_path, repo_root)
    memory.add_alias("vault", "VoiceCopies", "alias")
    ws = tmp_path / "ws"
    (ws / "notes.txt").write_text("notes", encoding="utf-8")
    ctx = {"WIN": "terminal", "REPO": "ProjectX_Bridge", "OTHER": "ProjectX", "SALIENT": "", "LAST_OP": ""}

    # 1. 4-step workflow & unseen paraphrase
    for prompt in (
        "Check what changed in ProjectX_Bridge, run the core tests, tell me if anything broke, and draft a short commit message",
        "show changes in ProjectX_Bridge, execute the test suite in ProjectX_Bridge, explain the failing tests, and prepare a commit message for ProjectX_Bridge",
    ):
        dag = route_cortex_v2(prompt, promoted_v2, registry, ctx, memory=memory)
        assert dag is not None, prompt
        assert [n.op for n in dag.nodes] == [
            Op.GIT_DIFF_SUMMARY, Op.RUN_TESTS, Op.DIAGNOSE_FAILURES, Op.STAGE_COMMIT_MSG
        ], (prompt, [n.op for n in dag.nodes])
        assert dag.nodes[2].args.get("run") == NodeRef("$2", "data")
        assert dag.nodes[3].args.get("diff") == NodeRef("$1", "data")
        assert dag.nodes[3].args.get("run") == NodeRef("$2", "data")

    # 2. Single-op self-repairs (live + unseen paraphrase)
    copy_dag = route_cortex_v2("copy sample.txt to backup, wait no, vault",
                               promoted_v2, registry, ctx, memory=memory)
    assert copy_dag is not None and len(copy_dag.nodes) == 1
    assert copy_dag.nodes[0].op is Op.COPY_FILE
    assert copy_dag.nodes[0].args == {"path": "sample.txt", "destination": "VoiceCopies"}

    move_dag = route_cortex_v2("move notes.txt to archive, wait no, vault",
                               promoted_v2, registry, ctx, memory=memory)
    assert move_dag is not None and len(move_dag.nodes) == 1
    assert move_dag.nodes[0].op is Op.MOVE_FILE
    assert move_dag.nodes[0].args == {"path": "notes.txt", "destination": "VoiceCopies"}

    # 3. HARD_REFUSED on R0-locked ProjectX & partial R3 halt on git_status + delete
    session = BridgeSession(object(), ws, memory=memory, registry=registry, gate=BlastGate(ws, registry))
    session.cortex_v2 = promoted_v2
    monkeypatch.setattr(session.hands, "_run", lambda *a, **k: pytest.fail("spawned pytest on locked ProjectX"))

    r0_res = session.handle("Run tests in ProjectX")
    assert r0_res.status == HARD_REFUSED and r0_res.confirmation_armed is False
    assert session.state.pending_r3_action is None

    r3_res = session.handle("Check git status in ProjectX_Bridge and permanently delete sample.txt")
    assert r3_res.backend == "cortex_v2"
    assert [(s.op, s.status) for s in r3_res.steps] == [
        (Op.GIT_STATUS, "ok"), (Op.DELETE_FILE, CONFIRMATION_REQUIRED)
    ]
    assert "Here is what happened" not in r3_res.reply
    assert r3_res.confirmation_armed is True
