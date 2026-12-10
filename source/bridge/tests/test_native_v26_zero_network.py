"""Sprint 5 native mode: reflection and multi-repo turns stay air-gapped."""

from __future__ import annotations

import socket
import urllib.request
from pathlib import Path

from xaip_bridge import live_chat
from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.local_retriever import LocalRetriever
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.native_mind import NativeMind
from xaip_bridge.wake_sleep import WakeSleep
from xaip_bridge.win32_context import DesktopContext
from xaip_bridge.workspace_registry import WorkspaceRegistry


class ExplodingClient:
    def projectx_execute(self, *args, **kwargs):
        raise AssertionError("unexpected Ring 0 mutation")

    def projectx_plan(self, *args, **kwargs):
        raise AssertionError("unexpected Ring 0 plan")

    def undo(self, *args, **kwargs):
        raise AssertionError("unexpected Ring 0 undo")

    def status(self):
        return {"version": "24.0.1"}

    def close(self):
        pass


def build_session(workspace: Path, tmp_path: Path):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_goal("push ProjectX v26.0 to GitHub", priority="high")
    memory.add_alias(
        "send sample to vault", "copy sample.txt into VoiceCopies", kind="phrase"
    )
    retriever = LocalRetriever(memory, workspace)
    retriever.refresh()
    watched = tmp_path / "watched"
    watched.mkdir(parents=True, exist_ok=True)
    (watched / "notes.txt").write_text("needle in a watched folder\n", encoding="utf-8")
    registry = WorkspaceRegistry(memory.mind_dir, active_root=workspace)
    registry.add("Watched", watched, read_only=True)
    wake = WakeSleep(memory, registry=registry, root=workspace, retriever=retriever)
    desktop = DesktopContext(workspace)
    session = BridgeSession(
        client=ExplodingClient(),
        root=workspace,
        memory=memory,
        registry=registry,
        wake=wake,
        desktop=desktop,
    )
    session.mind = NativeMind(
        memory,
        retriever,
        workspace,
        gate=BlastGate(workspace, registry=registry),
        dispatch=session._dispatch,
        desktop=desktop,
        registry=registry,
        wake=wake,
    )
    return session, memory, registry, wake


def test_new_v26_turns_never_open_a_socket(workspace, tmp_path, monkeypatch):
    attempts: list[object] = []

    def refuse_connect(self, address):
        attempts.append(("connect", address))
        raise AssertionError(f"outbound socket blocked: {address!r}")

    def refuse_connection(address, *args, **kwargs):
        attempts.append(("create_connection", address))
        raise AssertionError(f"outbound connection blocked: {address!r}")

    def refuse_lookup(*args, **kwargs):
        attempts.append(("getaddrinfo", args))
        raise AssertionError("DNS lookup blocked")

    def refuse_urlopen(*args, **kwargs):
        attempts.append(("urlopen", args))
        raise AssertionError("urlopen blocked")

    monkeypatch.setattr(socket.socket, "connect", refuse_connect)
    monkeypatch.setattr(socket, "create_connection", refuse_connection)
    monkeypatch.setattr(socket, "getaddrinfo", refuse_lookup)
    monkeypatch.setattr(urllib.request, "urlopen", refuse_urlopen)

    session, memory, registry, wake = build_session(workspace, tmp_path)

    turns = [
        "What's the git status across my projects?",
        "Are my repos clean?",
        "What did I commit recently in Watched?",
        "Search across my projects for needle",
        "What did I accomplish recently?",
        "Reflect on my work",
        "What should I focus on today?",
        "What repos are you watching?",
        "approve alias",
        "Snooze reminders",
    ]
    results = [session.handle(text) for text in turns]
    for text, result in zip(turns, results):
        assert result.reply, f"empty reply for {text!r}"
        assert "Traceback" not in result.reply

    # Slash commands are part of the same air-gapped surface.
    assert live_chat._handle_command("/reflect", session, session.client, None, None, session.desktop)
    assert live_chat._handle_command("/repos", session, session.client, None, None, session.desktop)
    assert live_chat._handle_command("/brief", session, session.client, None, None, session.desktop)
    assert live_chat._handle_command("/watch list", session, session.client, None, None, session.desktop)

    assert attempts == [], f"native v26 turn touched the network: {attempts}"
    assert memory.stats()["reflections"] >= 1
    assert wake.reflection_items()
    assert registry.workspaces()
