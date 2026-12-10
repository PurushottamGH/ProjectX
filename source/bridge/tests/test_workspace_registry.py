"""Sprint 5: read-only multi-repo awareness, TTL caching, hard RO enforcement."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

from xaip_bridge import live_chat
from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.fuzzy_router import ActionPlan, ConversationState
from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.local_retriever import LocalRetriever
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.native_mind import NativeMind
from xaip_bridge.workspace_registry import (
    ReadOnlyViolation,
    WorkspaceRegistry,
    parse_watch_spec,
)


def _git(repo: Path, *arguments: str) -> subprocess.CompletedProcess:
    environment = dict(os.environ)
    environment.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": "Sprint Five",
            "GIT_AUTHOR_EMAIL": "sprint5@example.invalid",
            "GIT_COMMITTER_NAME": "Sprint Five",
            "GIT_COMMITTER_EMAIL": "sprint5@example.invalid",
        }
    )
    return subprocess.run(
        ["git", "-C", str(repo), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        env=environment,
        check=True,
    )


def make_repo(path: Path, subject: str = "initial commit") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "--template=", "-q")
    (path / "README.md").write_text("root readme\n", encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", subject)
    return path


def tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(path.stat().st_mtime_ns).encode("ascii"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture(scope="module")
def shared_clean_repo(tmp_path_factory):
    return make_repo(tmp_path_factory.mktemp("shared") / "repo", subject="shared commit")


class NoMutations:
    def __init__(self):
        self.executions = []

    def projectx_execute(self, *args, **kwargs):
        self.executions.append((args, kwargs))
        raise AssertionError("a read-only project reached Ring 0")

    def undo(self, *args, **kwargs):
        raise AssertionError("unexpected undo")

    def status(self):
        return {"version": "24.0.1"}

    def close(self):
        pass


# -- registration and persistence -----------------------------------------
def test_registration_persists_with_digest(tmp_path):
    registry = WorkspaceRegistry(tmp_path / "mind", active_root=tmp_path / "active")
    (tmp_path / "active").mkdir()
    workspace = registry.add("Active", tmp_path / "active", read_only=False)
    assert workspace.read_only is False
    assert workspace.kind == "folder"

    again = WorkspaceRegistry(tmp_path / "mind", active_root=tmp_path / "active")
    assert [(item.name, item.read_only) for item in again.workspaces()] == [("Active", False)]
    assert again.integrity() == {"workspaces": True}
    assert again.stats()["integrity_errors"] == 0


def test_only_active_root_can_be_writable(tmp_path):
    active = tmp_path / "active"
    other = tmp_path / "other"
    active.mkdir()
    other.mkdir()
    registry = WorkspaceRegistry(tmp_path / "mind", active_root=active)
    forced = registry.add("Other", other, read_only=False)
    assert forced.read_only is True
    assert registry.read_only_owner(other) is forced
    with pytest.raises(ReadOnlyViolation):
        registry.assert_mutable(other / "x.txt")


def test_parse_watch_spec_keeps_windows_drive_letters():
    name, path, read_only = parse_watch_spec(
        r"ProjectX=C:\Users\Example\Documents\ProjectX:ro"
    )
    assert name == "ProjectX"
    assert path == r"C:\Users\Example\Documents\ProjectX"
    assert read_only is True

    name, path, read_only = parse_watch_spec(r"Probe=C:\work\probe:rw")
    assert name == "Probe"
    assert path == r"C:\work\probe"
    assert read_only is False

    with pytest.raises(ValueError):
        parse_watch_spec("missing-equals")


# -- bounded R0 git inspection -------------------------------------------
@pytest.mark.slow  # Exercises real Git subprocesses and disk state.
def test_git_snapshot_reports_clean_dirty_and_untracked(tmp_path):
    repo = make_repo(tmp_path / "repo", subject="first real commit")
    registry = WorkspaceRegistry(tmp_path / "mind", active_root=tmp_path / "active")
    (tmp_path / "active").mkdir()
    registry.add("Repo", repo, read_only=True)

    clean = registry.inspect_project("Repo", force=True)
    assert clean["kind"] == "git"
    assert clean["available"] is True
    assert clean["is_clean"] is True
    assert clean["dirty_count"] == 0
    assert clean["untracked_count"] == 0
    assert clean["branch"] in {"main", "master"}
    assert clean["recent_commits"][0]["subject"] == "first real commit"
    assert clean["latest_mtime_file"]

    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    (repo / "notes.txt").write_text("untracked\n", encoding="utf-8")
    dirty = registry.inspect_project("Repo", force=True)
    assert dirty["is_clean"] is False
    assert dirty["dirty_count"] == 2
    assert dirty["untracked_count"] == 1
    assert set(dirty["modified_sample"]) == {"README.md", "notes.txt"}


def test_non_git_and_missing_paths_degrade_without_tracebacks(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "note.txt").write_text("plain\n", encoding="utf-8")
    missing = tmp_path / "gone"
    missing.mkdir()
    registry = WorkspaceRegistry(tmp_path / "mind", active_root=tmp_path / "active")
    (tmp_path / "active").mkdir()
    registry.add("Plain", folder)
    registry.add("Gone", missing)
    missing.rmdir()

    plain = registry.inspect_project("Plain", force=True)
    assert plain["kind"] == "folder"
    assert plain["branch"] == ""
    assert plain["is_clean"] is True
    assert plain["error"] == ""

    gone = registry.inspect_project("Gone", force=True)
    assert gone["available"] is False
    assert "missing" in gone["error"].lower()

    unknown = registry.inspect_project("NeverWatched")
    assert unknown["error"] == "not a watched project"
    assert len(registry.inspect_all(force=True)) == 2


@pytest.mark.slow  # Exercises real Git subprocesses and disk state.
def test_ttl_cache_and_force(tmp_path, shared_clean_repo):
    repo = shared_clean_repo
    clock = [1000.0]
    registry = WorkspaceRegistry(
        tmp_path / "mind", active_root=tmp_path / "active", clock=lambda: clock[0]
    )
    (tmp_path / "active").mkdir()
    registry.add("Repo", repo, read_only=True)

    first = registry.inspect_project("Repo", force=True)
    calls = registry.stats()["git_commands"]
    assert calls == 2  # Branch and status now share one porcelain call.
    cached = registry.inspect_project("Repo")
    assert cached["from_cache"] is True
    assert registry.stats()["git_commands"] == calls
    assert first["from_cache"] is False

    clock[0] += 16.0
    refreshed = registry.inspect_project("Repo")
    assert refreshed["from_cache"] is False
    assert registry.stats()["git_commands"] > calls


# -- read-only enforcement ------------------------------------------------
@pytest.mark.slow  # Exercises real Git subprocesses and disk state.
def test_read_only_project_is_never_mutated_and_index_is_untouched(
    tmp_path, shared_clean_repo
):
    repo = shared_clean_repo
    active = tmp_path / "active"
    active.mkdir()
    registry = WorkspaceRegistry(tmp_path / "mind", active_root=active)
    registry.add("Watch", repo, read_only=True)
    before = tree_hash(repo)

    snapshots = [registry.inspect_project("Watch", force=True) for _ in range(3)]
    assert all(item["dirty_count"] == 0 for item in snapshots)
    assert registry.describe_search("root", limit=3)
    assert tree_hash(repo) == before, "inspection mutated the watched repo"

    # Even if a mistaken launch makes the watched repo the active root, the
    # registry still classifies every mutation as R3 read-only.
    gate = BlastGate(repo, registry=registry)
    plan = ActionPlan(
        "R2",
        "copy",
        "copy README.md into backup",
        target_file="README.md",
        dest_dir="backup",
        confidence=0.97,
    )
    decision = gate.authorize(plan, ConversationState())
    assert decision.plan.ring == "R3"
    assert decision.plan.intent == "read_only"
    assert decision.status == "blocked" and not decision.confirmation_armed
    assert tree_hash(repo) == before

    client = NoMutations()
    session = BridgeSession(client=client, root=repo, registry=registry)
    spoken, status, executed, tx, _hint = session._dispatch(plan)
    assert "read-only" in spoken.lower()
    assert status == "refused"
    assert executed is False and tx is None
    assert client.executions == []
    assert tree_hash(repo) == before


# -- natural cross-repo queries ------------------------------------------
@pytest.mark.slow  # Exercises real Git subprocesses and disk state.
def test_cross_repo_status_commit_and_search_queries(tmp_path):
    clean_repo = make_repo(tmp_path / "cleanrepo", subject="clean milestone")
    (clean_repo / "notes.txt").write_text(
        "Sprint five needle lives here.\n", encoding="utf-8"
    )
    _git(clean_repo, "add", "-A")
    _git(clean_repo, "commit", "-q", "-m", "add note")
    dirty_repo = make_repo(tmp_path / "dirtyrepo")
    (dirty_repo / "README.md").write_text("dirty now\n", encoding="utf-8")

    memory = NativeMemory(mind_dir=tmp_path / "mind")
    retriever = LocalRetriever(memory, tmp_path / "active")
    (tmp_path / "active").mkdir()
    retriever.refresh()
    registry = WorkspaceRegistry(memory.mind_dir, active_root=tmp_path / "active")
    registry.add("CleanRepo", clean_repo, read_only=True)
    registry.add("DirtyRepo", dirty_repo, read_only=True)
    mind = NativeMind(
        memory,
        retriever,
        tmp_path / "active",
        gate=BlastGate(tmp_path / "active", registry=registry),
        dispatch=lambda plan: ("did it", "ok", True, "tx-1", ""),
        registry=registry,
    )

    status = mind.respond("what's dirty across my projects?", ConversationState())
    assert "DirtyRepo" in status.reply
    assert "CleanRepo" in status.reply
    assert "uncommitted" in status.reply.lower()

    single = mind.respond("check CleanRepo status", ConversationState())
    assert "CleanRepo" in single.reply
    assert "clean" in single.reply.lower()

    commits = mind.respond(
        "What did I commit recently in CleanRepo?", ConversationState()
    )
    assert "add note" in commits.reply
    assert "cleanrepo" in commits.reply.lower()

    found = mind.respond(
        "Search across my projects for needle", ConversationState()
    )
    assert "CleanRepo/notes.txt" in found.reply
    assert "Sprint five needle" in found.reply

    watching = mind.respond("What repos are you watching?", ConversationState())
    assert "CleanRepo" in watching.reply
    assert "DirtyRepo" in watching.reply


def test_watch_commands_and_plain_english(tmp_path):
    active = tmp_path / "active"
    first = tmp_path / "first"
    second = tmp_path / "second"
    for path in (active, first, second):
        path.mkdir()
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    retriever = LocalRetriever(memory, active)
    retriever.refresh()
    registry = WorkspaceRegistry(memory.mind_dir, active_root=active)
    mind = NativeMind(
        memory,
        retriever,
        active,
        gate=BlastGate(active, registry=registry),
        dispatch=lambda plan: ("did it", "ok", True, "tx-1", ""),
        registry=registry,
    )

    reply = mind.respond(
        f"watch First read-only at {first}", ConversationState()
    )
    assert "First" in reply.reply
    assert registry.find("First") is not None
    assert registry.find("First").read_only is True

    session = BridgeSession(
        client=NoMutations(), root=active, memory=memory, registry=registry
    )
    assert live_chat._handle_command(
        f"/watch add Second {second} ro", session, session.client, None, None, None
    )
    assert registry.find("Second") is not None
    assert live_chat._handle_command("/watch list", session, session.client, None, None, None)
    assert live_chat._handle_command(
        "/watch remove First", session, session.client, None, None, None
    )
    assert registry.find("First") is None
    assert registry.stats()["workspaces"] == 1
