"""Plan-level authorization is independent of a node's declared ring."""
import hashlib
import shutil
import subprocess
import sys

import pytest

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.dag_executor import DAGExecutor
from xaip_bridge.dev_hands import DevHands, parse_test_result
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.plan_ir import ActionDAG, NodeRef, Op, PlanNode
from xaip_bridge.routing_v2 import compile_dag
from xaip_bridge.workspace_registry import WorkspaceRegistry


@pytest.fixture(scope="module")
def git_template(tmp_path_factory):
    root = tmp_path_factory.mktemp("dev-template")
    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
    git("init", "--template=", "-q")
    (root / "sample.py").write_text("def hello():\n    return 42\n\nhello()\n")
    git("add", ".")
    git("-c", "user.email=test@local", "-c", "user.name=Test", "commit", "-qm", "start")
    (root / "sample.py").write_text("def hello():\n    return 43\n\nhello()\n")
    return root


@pytest.fixture
def dev(tmp_path, git_template):
    root = shutil.copytree(git_template, tmp_path / "Bridge")
    mind = tmp_path / "mind"
    registry = WorkspaceRegistry(mind, active_root=root)
    registry.add("Bridge", root, read_only=False, dev_hands=True)
    return root, mind, registry


@pytest.mark.slow  # Exercises real Git subprocesses and disk state.
def test_compound_plan_stages_only_inside_mind_dir(dev, monkeypatch):
    root, mind, registry = dev
    before = hashlib.sha256((root / ".git/index").read_bytes()).digest()
    hands = DevHands(registry, mind)
    def run(args, **kwargs):
        assert args[:4] == [sys.executable, "-B", "-m", "pytest"]
        assert kwargs["cwd"] == root and kwargs["timeout"] == 120
        return subprocess.CompletedProcess(args, 0, "3 passed in 0.12s", "")
    monkeypatch.setattr(hands, "_run", run)
    action = compile_dag(
        "check what changed in Bridge, run the core tests, tell me if anything broke, and draft a short commit message",
        registry,
    )
    assert [node.op for node in action.nodes] == [
        Op.GIT_DIFF_SUMMARY, Op.RUN_TESTS, Op.DIAGNOSE_FAILURES, Op.STAGE_COMMIT_MSG
    ]
    assert action.nodes[2].args["run"] == NodeRef("$2", "data")
    results = DAGExecutor(BlastGate(root, registry), hands).execute(action, ConversationState())
    assert [step.status for step in results] == ["ok"] * 4
    assert "3 tests passed" in results[2].summary
    assert list((mind / "stage").glob("*.json"))
    assert hashlib.sha256((root / ".git/index").read_bytes()).digest() == before


def test_core_timeout_default_120_and_injectable(dev, monkeypatch):
    """Bug 4: default core-run timeout >=120s, injectable for fast unit tests."""
    from xaip_bridge.dev_hands import CORE_TEST_TIMEOUT_S, DevHands

    assert CORE_TEST_TIMEOUT_S >= 120
    _root, mind, registry = dev
    hands = DevHands(registry, mind)
    seen: list[float] = []

    def run(args, **kwargs):
        seen.append(kwargs["timeout"])
        return subprocess.CompletedProcess(args, 0, "1 passed in 0.01s", "")

    monkeypatch.setattr(hands, "_run", run)
    result = hands.run_tests("Bridge")
    assert seen[-1] == 120
    assert result["passed"] == 1
    hands.run_tests("Bridge", timeout_s=7)
    assert seen[-1] == 7.0


def test_partial_execution_ignores_forged_r0_ring(dev):
    root, mind, registry = dev
    action = compile_dag("check git status in Bridge and permanently delete sample.py", registry)
    action.nodes[1].ring = "R0"
    results = DAGExecutor(BlastGate(root, registry), DevHands(registry, mind)).execute(
        action, ConversationState()
    )
    assert [(step.ring, step.status) for step in results] == [
        ("R0", "ok"), ("R3", "confirmation_required")
    ]
    assert (root / "sample.py").is_file()


def test_reserved_kernel_names_and_read_only_repos_refuse_dev_before_spawn(dev, monkeypatch):
    root, mind, registry = dev
    for name in ("ProjectX", "XAIP_CORE", "ReadOnly"):
        registry.add(name, root, read_only=name == "ReadOnly", dev_hands=name != "ReadOnly")
    executor = DAGExecutor(BlastGate(root, registry), DevHands(registry, mind))
    monkeypatch.setattr(executor.hands, "_run", lambda *a, **k: pytest.fail("spawned pytest"))
    for name in ("ProjectX", "XAIP_CORE", "ReadOnly"):
        plan = ActionDAG([PlanNode("$1", Op.RUN_TESTS, {"repo": name}, "R1")], "", 1.0)
        state = ConversationState()
        result = executor.execute(plan, state)[0]
        assert (result.ring, result.status) == ("R3", "blocked")
        assert not result.confirmation_armed and state.pending_r3_action is None


def test_ast_search_only_reads_safe_sources(dev):
    root, mind, registry = dev
    hands = DevHands(registry, mind)
    found = hands.search_code_ast("Bridge", "hello")
    assert {(row["kind"], row["line"]) for row in found["matches"]} == {("function", 1), ("call", 4)}
    for path in ("../sample.py", ".env", ".brain-key", "nested/private_token.py"):
        assert hands.search_code_ast("Bridge", "hello", path=path)["error"]


def test_pytest_result_does_not_mistake_errors_for_passing():
    result = parse_test_result("ERROR tests/test_bad.py\n1 passed, 1 error in 0.25s", 1)
    assert (result["passed"], result["failed"], result["duration_s"]) == (1, 1, 0.25)
