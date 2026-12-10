"""Sprint 6: read-only diff, commits and line-numbered code eyes."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.code_inspector import CodeInspector, format_diff, format_file_view
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.local_retriever import LocalRetriever
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.native_mind import NativeMind
from xaip_bridge.workspace_registry import WorkspaceRegistry


def git(repo: Path, *arguments: str, check: bool = True):
    environment = dict(os.environ)
    environment.update(
        {
            "GIT_AUTHOR_NAME": "Sprint Six",
            "GIT_AUTHOR_EMAIL": "sprint6@example.invalid",
            "GIT_COMMITTER_NAME": "Sprint Six",
            "GIT_COMMITTER_EMAIL": "sprint6@example.invalid",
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
        check=check,
    )


def _build_repo(root: Path) -> Path:
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text(
        "line one\nline two\nline three\nline four\nline five\n", encoding="utf-8"
    )
    (root / ".env").write_text("OPENAI_API_KEY=not-a-real-key\n", encoding="utf-8")
    (root / ".brain-key").write_text("a" * 64 + "\n", encoding="utf-8")
    (root / "credentials.txt").write_text("user: secret\n", encoding="utf-8")
    (root / "my-secret.md").write_text("secret\n", encoding="utf-8")
    (root / "api-token.json").write_text('{"token":"x"}\n', encoding="utf-8")
    (root / "image.bin").write_bytes(b"\x00\x01\x02\x03binary")
    git(root, "init", "--template=", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "initial commit")
    return root


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    return _build_repo(tmp_path_factory.mktemp("repo-shared") / "repo")


@pytest.fixture(scope="module")
def registry(tmp_path_factory, repo):
    base = tmp_path_factory.mktemp("registry-shared")
    store = WorkspaceRegistry(base / "mind", active_root=base / "active")
    (base / "active").mkdir()
    store.add("Repo", repo, read_only=True)
    return store


@pytest.fixture
def mutable_repo(tmp_path, repo):
    destination = tmp_path / "repo-copy"
    shutil.copytree(repo, destination)
    # The copy has new mtimes, so let git refresh its stat cache once before the
    # read-only assertion. The inspector itself never gets a writable git lock.
    subprocess.run(
        ["git", "-C", str(destination), "status", "--porcelain"],
        capture_output=True,
        timeout=10,
        check=True,
    )
    return destination


@pytest.fixture
def mutable_registry(tmp_path, mutable_repo):
    store = WorkspaceRegistry(tmp_path / "mind", active_root=tmp_path / "active")
    (tmp_path / "active").mkdir()
    store.add("Repo", mutable_repo, read_only=True)
    return store


def index_hash(repo: Path) -> str:
    return hashlib.sha256((repo / ".git" / "index").read_bytes()).hexdigest()


@pytest.mark.slow  # Exercises real Git subprocesses and disk state.
def test_diff_summary_lists_modified_and_untracked(mutable_repo, mutable_registry):
    repo = mutable_repo
    registry = mutable_registry
    (repo / "src" / "app.py").write_text("line one\nchanged\n", encoding="utf-8")
    (repo / "new-note.txt").write_text("new\n", encoding="utf-8")
    before = index_hash(repo)
    summary = registry.repo_diff_summary("Repo")
    assert summary["error"] == ""
    assert summary["modified"] == ["src/app.py"]
    assert summary["untracked"] == ["new-note.txt"]
    assert "src/app.py" in summary["stat"]
    assert "changed" in summary["preview"]
    assert len(summary["preview"]) <= 3000
    assert summary["truncated"] is False
    assert index_hash(repo) == before
    text = format_diff(summary)
    assert "Repo on" in text
    assert "Modified:" in text


@pytest.mark.slow  # Exercises real Git subprocesses and disk state.
def test_recent_commits_are_concise_and_read_only(repo, registry):
    before = index_hash(repo)
    result = registry.repo_recent_commits("Repo", limit=5)
    assert result["error"] == ""
    assert result["commits"][0]["subject"] == "initial commit"
    assert len(result["commits"][0]["hash"]) >= 7
    assert result["commits"][0]["date"]
    assert index_hash(repo) == before


def test_read_file_is_line_numbered_and_bounded(repo, registry):
    before = index_hash(repo)
    view = registry.read_repo_file("Repo", "src/app.py", start_line=2, max_lines=3)
    assert view["ok"] is True
    assert view["start_line"] == 2
    assert view["end_line"] == 4
    assert [item["text"] for item in view["lines"]] == ["line two", "line three", "line four"]
    assert view["line_count"] == 5
    assert view["bytes_read"] > 0
    rendered = format_file_view(view)
    assert "    2 | line two" in rendered
    assert index_hash(repo) == before


@pytest.mark.parametrize(
    "path", [".env", ".brain-key", "credentials.txt", "my-secret.md", "api-token.json"]
)
def test_secret_files_are_refused_with_zero_bytes(repo, registry, path):
    view = registry.read_repo_file("Repo", path)
    assert view["ok"] is False
    assert view["bytes_read"] == 0
    assert "sensitive" in view["reason"].lower()


@pytest.mark.slow  # Exercises real Git subprocesses and disk state.
def test_diff_preview_is_suppressed_when_a_secret_path_is_modified(mutable_repo, mutable_registry):
    repo = mutable_repo
    registry = mutable_registry
    (repo / ".env").write_text("OPENAI_API_KEY=super-secret-value\n", encoding="utf-8")
    summary = registry.repo_diff_summary("Repo")
    assert summary["sensitive_preview_suppressed"] is True
    assert "super-secret-value" not in summary["preview"]
    assert "suppressed" in summary["preview"].lower()
    assert ".env" in summary["modified"]


def test_traversal_absolute_and_escape_are_refused(repo, registry):
    outside = repo.parent / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    for path in ("../outside.txt", str(outside), "src/../../outside.txt"):
        view = registry.read_repo_file("Repo", path)
        assert view["ok"] is False
        assert view["bytes_read"] == 0
        assert view["reason"]


def test_binary_file_is_refused(repo, registry):
    view = registry.read_repo_file("Repo", "image.bin")
    assert view["ok"] is False
    assert "binary" in view["reason"].lower()
    assert view["bytes_read"] == 0


def test_symlink_escape_is_refused(mutable_repo, mutable_registry, monkeypatch):
    repo = mutable_repo
    registry = mutable_registry
    outside = repo.parent / "outside-link-target.txt"
    outside.write_text("outside\n", encoding="utf-8")
    link = repo / "escape.txt"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        original = Path.is_symlink

        def fake_is_symlink(self):
            return str(self).lower().endswith("escape.txt") or original(self)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    view = registry.read_repo_file("Repo", "escape.txt")
    assert view["ok"] is False
    assert view["bytes_read"] == 0
    assert "symlink" in view["reason"].lower() or "exist" in view["reason"].lower()


@pytest.mark.slow  # Exercises real Git subprocesses and disk state.
def test_native_mind_diff_commits_and_read_turns(
    tmp_path, mutable_repo, mutable_registry
):
    repo = mutable_repo
    registry = mutable_registry
    (repo / "src" / "app.py").write_text("line one\nchanged\n", encoding="utf-8")
    (tmp_path / "active").mkdir(exist_ok=True)
    memory = NativeMemory(mind_dir=tmp_path / "mind-native")
    retriever = LocalRetriever(memory, tmp_path / "active")
    retriever.refresh()
    mind = NativeMind(
        memory,
        retriever,
        tmp_path / "active",
        gate=BlastGate(tmp_path / "active", registry=registry),
        dispatch=lambda plan: ("did it", "ok", True, "tx-1", ""),
        registry=registry,
    )
    changed = mind.respond("What changed in Repo?", ConversationState())
    assert changed.intent == "repos_diff"
    assert "src/app.py" in changed.reply

    commits = mind.respond("Recent commits in Repo", ConversationState())
    assert "initial commit" in commits.reply

    read = mind.respond("Read src/app.py in Repo lines 1-2", ConversationState())
    assert "line one" in read.reply
    assert "changed" in read.reply
    assert "    2 |" in read.reply


def test_inspector_refuses_unknown_repo_without_raising():
    inspector = CodeInspector(None)
    assert inspector.read("Repo", "x.py")["bytes_read"] == 0
    assert "disabled" in inspector.read("Repo", "x.py")["reason"]
