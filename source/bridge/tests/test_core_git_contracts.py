"""Fast equivalents for Git-backed integration boundaries."""
from types import SimpleNamespace

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.dag_executor import DAGExecutor
from xaip_bridge.dev_hands import DevHands
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.routing_v2 import compile_dag
from xaip_bridge.workspace_registry import WorkspaceRegistry


def test_git_status_snapshot_preserves_cache_and_read_only_contract(tmp_path, monkeypatch):
    repo = tmp_path / "Repo"
    (repo / ".git").mkdir(parents=True)
    registry = WorkspaceRegistry(tmp_path / "mind", active_root=tmp_path / "other")
    registry.add("Repo", repo, read_only=True)
    calls = []

    def git(root, argv):
        assert root == repo and argv[0] in {"status", "log"}
        calls.append(argv[0])
        txt = "## main\n M sample.py\n?? draft.md\n" if argv[0] == "status" else "abc|2026-11-01|Existing commit\n"
        return SimpleNamespace(stdout=txt, stderr="", returncode=0)

    monkeypatch.setattr(registry, "_run_git", git)
    first = registry.inspect_project("Repo", force=True)
    assert first["dirty_count"] == 2 and first["untracked_count"] == 1
    assert first["recent_commits"][0]["subject"] == "Existing commit"
    assert first["branch"] == "main" and first["read_only"] is True
    assert registry.inspect_project("Repo")["from_cache"] is True
    assert sorted(calls) == ["log", "status"]
    registry.inspect_project("Repo", force=True)
    assert sorted(calls) == ["log", "log", "status", "status"]


def test_compound_dev_dispatch_keeps_draft_inside_mind_dir(tmp_path, monkeypatch):
    repo = tmp_path / "Bridge"
    repo.mkdir()
    registry = WorkspaceRegistry(tmp_path / "mind", active_root=repo)
    registry.add("Bridge", repo, read_only=False, dev_hands=True)
    monkeypatch.setattr(registry, "repo_diff_summary", lambda _: {
        "repo": "Bridge", "branch": "main", "modified": ["sample.py"], "untracked": [],
        "dirty_count": 1, "stat": "", "preview": ""})
    hands = DevHands(registry, tmp_path / "mind", repo)
    monkeypatch.setattr(hands, "_run", lambda *_, **kw: SimpleNamespace(
        stdout="8 passed in 0.15s", stderr="", returncode=0))
    state = ConversationState()
    plan = compile_dag(
        "check what changed in Bridge, run the core tests, tell me if anything broke, and draft a short commit message",
        registry, active_repo="Bridge")
    steps = DAGExecutor(BlastGate(repo, registry), hands).execute(plan, state)
    assert [step.status for step in steps] == ["ok"] * 4
    assert steps[1].data["passed"] == 8
    assert "8 tests passed" in steps[2].summary
    assert (tmp_path / "mind" / "stage" / steps[3].data["draft"]).is_file()
    assert list(repo.iterdir()) == []
