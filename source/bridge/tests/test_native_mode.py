"""Default native mode: zero external network, zero apologies, tiered routing."""

from __future__ import annotations

import time
import urllib.request

import pytest

from xaip_bridge import live_chat
from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.live_chat import BridgeSession, TurnResult
from xaip_bridge.local_retriever import LocalRetriever
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.native_mind import NativeMind
from xaip_bridge.win32_context import DesktopContext


class ExplodingClient:
    """Any Ring 0 contact during a read-only turn is a bug."""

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


def build_native(workspace, tmp_path):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    retriever = LocalRetriever(memory, workspace)
    retriever.refresh()
    mind = NativeMind(
        memory,
        retriever,
        workspace,
        gate=BlastGate(workspace),
        dispatch=lambda plan: ("did it", "ok", True, "tx-1", ""),
        desktop=DesktopContext(workspace),
    )
    session = BridgeSession(
        client=ExplodingClient(),
        root=workspace,
        desktop=DesktopContext(workspace),
        memory=memory,
        mind=mind,
    )
    return session, memory


def test_native_is_the_default_mode():
    assert live_chat.DEFAULT_MODE == "native"
    assert live_chat.MODE_MAP["native"] == live_chat.NATIVE_SELF_BUILT


TURNS = [
    "Hello",
    "How are you?",
    "What can you do?",
    "Add a goal: push ProjectX v24.0.1 to GitHub",
    "What are my goals?",
    "Remember that I want 100% local Python",
    "What do you remember about local Python?",
    "What did I work on today?",
    "What should I focus on first today?",
    "yeet sample to vault",
]


def test_native_mode_never_touches_the_network(workspace, tmp_path, monkeypatch):
    calls: list[str] = []

    class Refuse:
        def __init__(self, *args, **kwargs):
            calls.append(str(args[0] if args else kwargs.get("url")))

    real_urlopen = urllib.request.urlopen
    monkeypatch.setattr(urllib.request, "urlopen", Refuse)

    session, memory = build_native(workspace, tmp_path)
    results = [session.handle(text) for text in TURNS]

    assert calls == [], f"native mode opened a socket: {calls}"
    assert real_urlopen is not urllib.request.urlopen

    for text, result in zip(TURNS, results):
        assert result.reply, f"empty reply for {text!r}"
        lowered = result.reply.lower()
        assert "couldn't reach" not in lowered, (text, result.reply)
        assert "offline right now" not in lowered, (text, result.reply)
        assert "api key" not in lowered, (text, result.reply)

    assert memory.stats()["goals"] >= 1
    assert memory.stats()["notes"] >= 1
    assert memory.stats()["episodes"] >= 1


def test_native_greeting_is_grounded_not_canned(workspace, tmp_path):
    session, memory = build_native(workspace, tmp_path)
    memory.add_goal("push v24.0.1 to GitHub", priority="high")
    result = session.handle("Hello")
    assert result.ring == "R0"
    assert "goal" in result.reply.lower()


def test_native_goal_turn_persists(workspace, tmp_path):
    session, memory = build_native(workspace, tmp_path)
    session.handle("Add a goal: push v24.0.1 to GitHub")
    assert any("24.0.1" in goal.title for goal in memory.goals())


def test_tier_one_reflex_beats_the_mind(workspace, tmp_path):
    session, memory = build_native(workspace, tmp_path)
    started = time.perf_counter()
    result = session.handle("peek at sample.txt")
    elapsed = (time.perf_counter() - started) * 1000
    assert "sample.txt" in result.reply.lower()
    assert elapsed < 50.0
    assert memory.stats()["episodes"] >= 1


def test_tier_two_desktop_query_is_local(workspace, tmp_path):
    session, _ = build_native(workspace, tmp_path)
    started = time.perf_counter()
    result = session.handle("What window am I in right now?")
    elapsed = (time.perf_counter() - started) * 1000
    assert result.ring == "R0"
    assert elapsed < 50.0
    assert result.reply


def test_alias_taught_in_native_mode_scopes_to_router(workspace, tmp_path):
    from xaip_bridge.fuzzy_router import FuzzyRouter

    session, memory = build_native(workspace, tmp_path)
    memory.add_alias("vault", "VoiceCopies")
    router = FuzzyRouter(workspace, memory=memory)
    plan = router.route("copy sample into vault", ConversationState())[0]
    assert plan.dest_dir == "VoiceCopies"


def test_r3_still_blocked_in_native_mode(workspace, tmp_path):
    session, _ = build_native(workspace, tmp_path)
    result = session.handle("permanently delete sample.txt")
    assert result.ring == "R3"
    assert result.status == "confirmation_required"
    assert result.executed is False


def test_native_reply_is_short_enough_to_speak(workspace, tmp_path):
    session, _ = build_native(workspace, tmp_path)
    for text in ("Hello", "What should I focus on?", "What can you do?"):
        result = session.handle(text)
        assert len(result.reply) <= 600, (text, len(result.reply))
